"""
SASRec Baseline with mixed negative sampling support.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, T, D = x.shape
        H, d = self.num_heads, self.head_dim
        q = self.q_proj(x).view(B, T, H, d).transpose(1, 2)
        k = self.k_proj(x).view(B, T, H, d).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, d).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        causal = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), float('-inf'))
        if mask is not None:
            pad_mask = (mask == 0).unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(pad_mask, float('-inf'))
        all_masked = (scores == float('-inf')).all(dim=-1, keepdim=True)
        scores = scores.masked_fill(all_masked, 0.0)

        attn = self.dropout(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out)


class SASRecModel(nn.Module):
    def __init__(self, num_users, num_items, d_model=64, num_heads=4, d_ff=128,
                 num_layers=2, max_seq_len=20, dropout=0.1):
        super().__init__()
        self.item_emb = nn.Embedding(num_items, d_model, padding_idx=0)
        self.user_emb = nn.Embedding(num_users, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.ModuleDict({
                'norm1': nn.LayerNorm(d_model),
                'attn': CausalSelfAttention(d_model, num_heads, dropout),
                'norm2': nn.LayerNorm(d_model),
                'ff': nn.Sequential(
                    nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                    nn.Linear(d_ff, d_model), nn.Dropout(dropout),
                ),
            }))
        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, user_ids, item_seq, mask=None):
        B, T = item_seq.shape
        x = self.item_emb(item_seq)
        x = x + self.user_emb(user_ids).unsqueeze(1)
        positions = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        x = x + self.pos_emb(positions)
        for layer in self.layers:
            x = layer['norm1'](x + layer['attn'](x, mask))
            x = layer['norm2'](x + layer['ff'](x))
        x = self.output_norm(x)
        if mask is not None:
            last_idx = mask.long().sum(dim=1) - 1
            last_idx = last_idx.clamp(min=0)
            return x[torch.arange(B, device=x.device), last_idx]
        return x[:, -1, :]


class TwoTowerSASRec(nn.Module):
    """SASRec with mixed negative sampling."""

    def __init__(self, num_users, num_items, d_model=64, num_heads=4, d_ff=128,
                 num_layers=2, max_seq_len=20, dropout=0.1, temperature=0.07,
                 num_negatives=256, neg_sampling='mixed'):
        super().__init__()
        self.temperature = temperature
        self.num_negatives = num_negatives
        self.neg_sampling = neg_sampling
        self.num_items = num_items

        self.user_tower = SASRecModel(num_users, num_items, d_model, num_heads, d_ff,
                                      num_layers, max_seq_len, dropout)
        from src.models.minionerec import ItemEncoder
        self.item_tower = ItemEncoder(num_items, 0, d_model, d_ff, dropout)

    def _encode_user(self, user_ids, item_seq, mask=None):
        return F.normalize(self.user_tower(user_ids, item_seq, mask), dim=-1)

    def _encode_item(self, item_ids):
        return F.normalize(self.item_tower(item_ids), dim=-1)

    def forward(self, user_ids, item_seq, pos_item_ids, mask=None, item_categories=None):
        B = user_ids.shape[0]
        device = user_ids.device

        user_repr = self._encode_user(user_ids, item_seq, mask)
        pos_repr = self._encode_item(pos_item_ids)

        if self.neg_sampling == 'inbatch':
            logits = user_repr @ pos_repr.T / self.temperature
            labels = torch.arange(B, device=device)
            loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2

        elif self.neg_sampling == 'mixed':
            inbatch_logits = user_repr @ pos_repr.T / self.temperature
            neg_ids = torch.randint(1, self.num_items, (B, self.num_negatives), device=device)
            neg_repr = self._encode_item(neg_ids)

            pos_logits = (user_repr * pos_repr).sum(dim=-1, keepdim=True) / self.temperature
            neg_logits = torch.bmm(neg_repr, user_repr.unsqueeze(-1)).squeeze(-1) / self.temperature
            sampled_logits = torch.cat([pos_logits, neg_logits], dim=-1)

            labels_ib = torch.arange(B, device=device)
            labels_sm = torch.zeros(B, dtype=torch.long, device=device)
            loss_ib = (F.cross_entropy(inbatch_logits, labels_ib) +
                       F.cross_entropy(inbatch_logits.T, labels_ib)) / 2
            loss_sm = F.cross_entropy(sampled_logits, labels_sm)
            loss = 0.5 * loss_ib + 0.5 * loss_sm

        else:
            neg_ids = torch.randint(1, self.num_items, (B, self.num_negatives), device=device)
            neg_repr = self._encode_item(neg_ids)
            pos_logits = (user_repr * pos_repr).sum(dim=-1, keepdim=True) / self.temperature
            neg_logits = torch.bmm(neg_repr, user_repr.unsqueeze(-1)).squeeze(-1) / self.temperature
            logits = torch.cat([pos_logits, neg_logits], dim=-1)
            loss = F.cross_entropy(logits, torch.zeros(B, dtype=torch.long, device=device))

        return {'loss': loss, 'user_repr': user_repr.detach(), 'item_repr': pos_repr.detach()}

    @torch.no_grad()
    def encode_users(self, user_ids, item_seq, mask=None):
        self.eval()
        return self._encode_user(user_ids, item_seq, mask)

    @torch.no_grad()
    def encode_items(self, item_ids, item_categories=None):
        self.eval()
        return self._encode_item(item_ids)
