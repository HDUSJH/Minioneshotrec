"""
MinioneRec Model: Mini One-Shot Sequential Recommendation

Key components:
1. Lightweight User Sequence Encoder: user_emb + recent-N item_embs + position encoding
2. ProtoNet-style embedding alignment: map cold-start users/items to shared space
3. Temperature-scaled cosine similarity + mixed negatives (in-batch + random sampled)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LightweightSequenceEncoder(nn.Module):
    """
    轻量用户序列编码器
    融合 user embedding + 最近 N 次交互 item embedding + 位置编码
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        d_model: int = 64,
        max_seq_len: int = 20,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.user_emb = nn.Embedding(num_users, d_model)
        self.item_emb = nn.Embedding(num_items, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.fuse = nn.Linear(d_model * 3, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(input_size=d_model, hidden_size=d_model, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, user_ids, item_seq, mask=None):
        B, T = item_seq.shape
        u_emb = self.user_emb(user_ids)
        i_emb = self.item_emb(item_seq)
        positions = torch.arange(T, device=item_seq.device).unsqueeze(0).expand(B, T)
        p_emb = self.pos_emb(positions)

        u_expanded = u_emb.unsqueeze(1).expand(-1, T, -1)
        fused = self.fuse(torch.cat([u_expanded, i_emb, p_emb], dim=-1))
        fused = self.norm(fused)
        fused = self.dropout(fused)

        if mask is not None:
            fused = fused * mask.unsqueeze(-1)

        gru_out, _ = self.gru(fused)

        if mask is not None:
            last_idx = mask.long().sum(dim=1) - 1
            last_idx = last_idx.clamp(min=0)
            user_repr = gru_out[torch.arange(B, device=gru_out.device), last_idx]
        else:
            user_repr = gru_out[:, -1, :]

        return self.output_norm(user_repr)


class ItemEncoder(nn.Module):
    """简单物品编码器"""

    def __init__(self, num_items, num_categories=0, d_model=64, d_hidden=128, dropout=0.1):
        super().__init__()
        self.item_emb = nn.Embedding(num_items, d_model, padding_idx=0)
        self.use_category = num_categories > 0
        if self.use_category:
            self.category_emb = nn.Embedding(num_categories, d_model)
            self.fuse = nn.Linear(d_model * 2, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, item_ids, category_ids=None):
        x = self.item_emb(item_ids)
        if self.use_category and category_ids is not None:
            cat = self.category_emb(category_ids)
            x = self.fuse(torch.cat([x, cat], dim=-1))
        return self.mlp(x)


class ProtoNetProjector(nn.Module):
    """ProtoNet 风格嵌入对齐模块"""

    def __init__(self, d_model, num_prototypes=32):
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, d_model))
        self.project = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.LayerNorm(d_model),
        )

    def forward(self, x):
        sim = F.cosine_similarity(
            x.unsqueeze(1), self.prototypes.unsqueeze(0), dim=-1,
        )
        weights = F.softmax(sim, dim=-1)
        proto_repr = weights @ self.prototypes
        combined = torch.cat([x, proto_repr], dim=-1)
        return self.project(combined)


class MinioneRec(nn.Module):
    """
    MinioneRec: Mini One-Shot Sequential Recommendation Model

    支持三种负采样策略:
    - 'inbatch': 纯 in-batch negatives (原始)
    - 'sampled': 纯随机采样 negatives
    - 'mixed': 混合 (in-batch + 随机采样) ← 推荐
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_categories: int = 0,
        d_model: int = 64,
        d_hidden: int = 128,
        max_seq_len: int = 20,
        dropout: float = 0.1,
        temperature: float = 0.07,
        num_prototypes: int = 32,
        use_protonet: bool = True,
        num_negatives: int = 256,
        neg_sampling: str = 'mixed',
    ):
        super().__init__()
        self.temperature = temperature
        self.use_protonet = use_protonet
        self.num_negatives = num_negatives
        self.neg_sampling = neg_sampling
        self.num_items = num_items

        self.user_encoder = LightweightSequenceEncoder(
            num_users=num_users, num_items=num_items,
            d_model=d_model, max_seq_len=max_seq_len, dropout=dropout,
        )
        self.item_encoder = ItemEncoder(
            num_items=num_items, num_categories=num_categories,
            d_model=d_model, d_hidden=d_hidden, dropout=dropout,
        )
        if use_protonet:
            self.proto_projector = ProtoNetProjector(d_model=d_model, num_prototypes=num_prototypes)

    def _encode_user(self, user_ids, item_seq, mask):
        user_repr = self.user_encoder(user_ids, item_seq, mask)
        if self.use_protonet:
            user_repr = self.proto_projector(user_repr)
        return F.normalize(user_repr, dim=-1)

    def _encode_item(self, item_ids, item_categories=None):
        item_repr = self.item_encoder(item_ids, item_categories)
        return F.normalize(item_repr, dim=-1)

    def forward(
        self,
        user_ids,           # (B,)
        item_seq,           # (B, T)
        pos_item_ids,       # (B,)
        mask=None,          # (B, T)
        item_categories=None,
    ):
        B = user_ids.shape[0]
        device = user_ids.device

        user_repr = self._encode_user(user_ids, item_seq, mask)   # (B, d)
        pos_repr = self._encode_item(pos_item_ids, item_categories)  # (B, d)

        if self.neg_sampling == 'inbatch':
            # 原始 in-batch negatives
            logits = user_repr @ pos_repr.T / self.temperature
            labels = torch.arange(B, device=device)
            loss_u2i = F.cross_entropy(logits, labels)
            loss_i2u = F.cross_entropy(logits.T, labels)
            loss = (loss_u2i + loss_i2u) / 2

        elif self.neg_sampling == 'sampled':
            # 纯随机采样 negatives
            neg_ids = torch.randint(1, self.num_items, (B, self.num_negatives), device=device)
            neg_repr = self._encode_item(neg_ids)  # (B, K, d)

            # pos logits: (B, 1)
            pos_logits = (user_repr * pos_repr).sum(dim=-1, keepdim=True) / self.temperature
            # neg logits: (B, K)
            neg_logits = torch.bmm(neg_repr, user_repr.unsqueeze(-1)).squeeze(-1) / self.temperature

            logits = torch.cat([pos_logits, neg_logits], dim=-1)  # (B, 1+K)
            labels = torch.zeros(B, dtype=torch.long, device=device)
            loss = F.cross_entropy(logits, labels)

        elif self.neg_sampling == 'mixed':
            # 混合: in-batch + 随机采样
            # --- In-batch negatives ---
            inbatch_logits = user_repr @ pos_repr.T / self.temperature  # (B, B)

            # --- Random sampled negatives ---
            neg_ids = torch.randint(1, self.num_items, (B, self.num_negatives), device=device)
            neg_repr = self._encode_item(neg_ids)  # (B, K, d)

            # pos logits: (B, 1)
            pos_logits = (user_repr * pos_repr).sum(dim=-1, keepdim=True) / self.temperature
            # neg logits: (B, K)
            neg_logits = torch.bmm(neg_repr, user_repr.unsqueeze(-1)).squeeze(-1) / self.temperature
            sampled_logits = torch.cat([pos_logits, neg_logits], dim=-1)  # (B, 1+K)

            # Combined loss
            labels_inbatch = torch.arange(B, device=device)
            labels_sampled = torch.zeros(B, dtype=torch.long, device=device)

            loss_inbatch = (F.cross_entropy(inbatch_logits, labels_inbatch) +
                           F.cross_entropy(inbatch_logits.T, labels_inbatch)) / 2
            loss_sampled = F.cross_entropy(sampled_logits, labels_sampled)
            loss = 0.5 * loss_inbatch + 0.5 * loss_sampled

        else:
            raise ValueError(f"Unknown neg_sampling: {self.neg_sampling}")

        return {
            'loss': loss,
            'user_repr': user_repr.detach(),
            'item_repr': pos_repr.detach(),
        }

    @torch.no_grad()
    def encode_users(self, user_ids, item_seq, mask=None):
        self.eval()
        return self._encode_user(user_ids, item_seq, mask)

    @torch.no_grad()
    def encode_items(self, item_ids, item_categories=None):
        self.eval()
        return self._encode_item(item_ids, item_categories)
