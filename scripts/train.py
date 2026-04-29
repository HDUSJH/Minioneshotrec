"""
Train MinioneRec or baseline models.

Usage:
    python scripts/train.py --config configs/ml100k.yaml
    python scripts/train.py --config configs/ml1m.yaml
"""

import sys
import argparse
import logging
import yaml
import pickle
import torch
from torch.utils.data import DataLoader
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.minionerec import MinioneRec
from src.models.baselines import TwoTowerSASRec
from src.data.dataset import SequentialDataset
from src.training.trainer import Trainer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger(__name__)


def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/ml100k.yaml')
    parser.add_argument('--device', default=None)
    parser.add_argument('--epochs', type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    project_root = Path(__file__).parent.parent
    device = args.device or config['training']['device']
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
    if args.epochs:
        config['training']['max_epochs'] = args.epochs

    # Load data
    data_path = project_root / config['data']['path']
    logger.info(f"Loading data from {data_path}")
    with open(data_path, 'rb') as f:
        data = pickle.load(f)

    num_users = data['num_users']
    num_items = data['num_items']
    logger.info(f"  Users: {num_users}, Items: {num_items}")
    logger.info(f"  Train: {len(data['train'])}, Val: {len(data['val'])}, Test: {len(data['test'])}")

    max_seq_len = config['data']['max_seq_len']
    train_dataset = SequentialDataset(data['train'], max_seq_len=max_seq_len)
    val_dataset = SequentialDataset(data['val'], max_seq_len=max_seq_len)

    train_loader = DataLoader(
        train_dataset, batch_size=config['training']['batch_size'],
        shuffle=True, drop_last=True, num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config['training']['batch_size'],
        shuffle=False, num_workers=0,
    )

    # Create model
    model_type = config['model']['type']
    mc = config['model']

    if model_type == 'minionerec':
        model = MinioneRec(
            num_users=num_users,
            num_items=num_items,
            d_model=mc['d_model'],
            d_hidden=mc.get('d_hidden', 128),
            max_seq_len=max_seq_len,
            dropout=mc['dropout'],
            temperature=mc['temperature'],
            num_prototypes=mc.get('num_prototypes', 32),
            use_protonet=mc.get('use_protonet', True),
        )
    elif model_type == 'sasrec':
        model = TwoTowerSASRec(
            num_users=num_users,
            num_items=num_items,
            d_model=mc['d_model'],
            num_heads=mc.get('num_heads', 4),
            d_ff=mc.get('d_ff', 128),
            num_layers=mc.get('num_layers', 2),
            max_seq_len=max_seq_len,
            dropout=mc['dropout'],
            temperature=mc['temperature'],
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model: {model_type}, Parameters: {total_params:,}")

    # Train
    tc = config['training']
    save_dir = project_root / "outputs" / config['experiment_name']
    save_dir.mkdir(parents=True, exist_ok=True)

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=float(tc['lr']),
        weight_decay=float(tc.get('weight_decay', 1e-5)),
        device=device,
        max_epochs=tc['max_epochs'],
        patience=tc['patience'],
        grad_clip=float(tc['grad_clip']),
        log_every=tc.get('log_every', 50),
        save_dir=str(save_dir),
    )

    results = trainer.fit()

    logger.info(f"\n{'='*60}")
    logger.info(f"Training complete!")
    logger.info(f"  Model: {model_type}")
    logger.info(f"  Best epoch: {results['best_epoch']}")
    logger.info(f"  Best val loss: {results['best_val_loss']:.4f}")
    logger.info(f"  Saved to: {save_dir / 'best_model.pt'}")
    logger.info(f"{'='*60}")


if __name__ == '__main__':
    main()
