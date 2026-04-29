"""
MinioneRec Dataset: Sequential recommendation dataset with few-shot support.

Supports:
- Standard sequential splits (sliding window)
- Few-shot user subsampling for cold-start evaluation
- MovieLens-100K and ML-1M
"""

import torch
from torch.utils.data import Dataset
from typing import List, Dict, Optional
import random


class SequentialDataset(Dataset):
    """Standard sequential recommendation dataset."""

    def __init__(self, samples: List[Dict], max_seq_len: int = 20):
        self.samples = samples
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        history = sample['history'][-self.max_seq_len:]
        seq_len = len(history)
        padded = [0] * (self.max_seq_len - seq_len) + history
        mask = [0.0] * (self.max_seq_len - seq_len) + [1.0] * seq_len

        return {
            'user_ids': torch.tensor(sample['user_idx'], dtype=torch.long),
            'item_seq': torch.tensor(padded, dtype=torch.long),
            'mask': torch.tensor(mask, dtype=torch.float),
            'pos_item_ids': torch.tensor(sample['target'], dtype=torch.long),
        }


class FewShotDataset(Dataset):
    """
    Few-shot dataset for cold-start evaluation.
    
    Each "episode" groups samples by user. For K-shot evaluation,
    each user has exactly K training interactions to form the support set,
    and 1 interaction as the query (target).
    """

    def __init__(
        self,
        user_sequences: Dict[int, list],
        max_seq_len: int = 20,
        k_shot: int = 1,
        num_episodes: int = 1000,
        seed: int = 42,
    ):
        self.max_seq_len = max_seq_len
        self.k_shot = k_shot
        self.num_episodes = num_episodes
        self.rng = random.Random(seed)

        # Filter users with enough interactions
        self.valid_users = [
            uid for uid, seq in user_sequences.items()
            if len(seq) >= k_shot + 1
        ]

        if len(self.valid_users) == 0:
            raise ValueError(f"No users with >= {k_shot + 1} interactions")

        self.user_sequences = {
            uid: user_sequences[uid] for uid in self.valid_users
        }

    def __len__(self):
        return self.num_episodes

    def __getitem__(self, idx):
        # Sample a random user
        user_idx = self.rng.choice(self.valid_users)
        items = self.user_sequences[user_idx]

        # K-shot: use first K items as history, (K+1)-th as target
        history = items[:self.k_shot]
        target = items[self.k_shot]

        # Pad
        padded = [0] * (self.max_seq_len - len(history)) + history
        mask = [0.0] * (self.max_seq_len - len(history)) + [1.0] * len(history)

        return {
            'user_ids': torch.tensor(user_idx, dtype=torch.long),
            'item_seq': torch.tensor(padded, dtype=torch.long),
            'mask': torch.tensor(mask, dtype=torch.float),
            'pos_item_ids': torch.tensor(target, dtype=torch.long),
        }
