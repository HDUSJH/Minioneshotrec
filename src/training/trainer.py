"""
Trainer for MinioneRec models.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional, Dict
import logging
import time
from pathlib import Path

logger = logging.getLogger(__name__)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        device: str = 'cpu',
        max_epochs: int = 30,
        patience: int = 5,
        grad_clip: float = 1.0,
        log_every: int = 50,
        save_dir: str = '.',
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.max_epochs = max_epochs
        self.patience = patience
        self.grad_clip = grad_clip
        self.log_every = log_every
        self.save_dir = Path(save_dir)

        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max_epochs
        )
        self.history = {'train_loss': [], 'val_loss': [], 'lr': []}

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0
        num_batches = 0

        for batch_idx, batch in enumerate(self.train_loader):
            batch = {k: v.to(self.device) for k, v in batch.items()}
            output = self.model(
                user_ids=batch['user_ids'],
                item_seq=batch['item_seq'],
                pos_item_ids=batch['pos_item_ids'],
                mask=batch['mask'],
            )
            loss = output['loss']

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

            if batch_idx % self.log_every == 0:
                avg = total_loss / num_batches
                logger.info(
                    f"  Epoch {epoch} | Batch {batch_idx}/{len(self.train_loader)} | "
                    f"Loss: {loss.item():.4f} | Avg: {avg:.4f}"
                )

        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def validate(self) -> float:
        if self.val_loader is None:
            return float('inf')
        self.model.eval()
        total_loss = 0
        num_batches = 0

        for batch in self.val_loader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            output = self.model(
                user_ids=batch['user_ids'],
                item_seq=batch['item_seq'],
                pos_item_ids=batch['pos_item_ids'],
                mask=batch['mask'],
            )
            total_loss += output['loss'].item()
            num_batches += 1

        return total_loss / max(num_batches, 1)

    def fit(self) -> Dict:
        best_val_loss = float('inf')
        patience_counter = 0
        best_epoch = -1

        logger.info(f"Starting training for {self.max_epochs} epochs")
        logger.info(f"  Device: {self.device}")
        logger.info(f"  Train batches: {len(self.train_loader)}")
        if self.val_loader:
            logger.info(f"  Val batches: {len(self.val_loader)}")

        for epoch in range(self.max_epochs):
            start = time.time()

            train_loss = self.train_epoch(epoch)
            val_loss = self.validate()
            self.scheduler.step()

            lr = self.optimizer.param_groups[0]['lr']
            elapsed = time.time() - start

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['lr'].append(lr)

            logger.info(
                f"Epoch {epoch:3d} | Train: {train_loss:.4f} | "
                f"Val: {val_loss:.4f} | LR: {lr:.6f} | Time: {elapsed:.1f}s"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_epoch = epoch
                save_path = self.save_dir / "best_model.pt"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': val_loss,
                }, save_path)
                logger.info(f"  >>> Saved best model (val_loss={val_loss:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    logger.info(f"Early stopping at epoch {epoch} (best was {best_epoch})")
                    break

        logger.info(f"Training complete. Best val_loss: {best_val_loss:.4f} at epoch {best_epoch}")
        return {
            'best_epoch': best_epoch,
            'best_val_loss': best_val_loss,
            'history': self.history,
        }
