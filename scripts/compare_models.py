"""
Head-to-head comparison: MinioneRec vs SASRec vs Popularity Baseline
With mixed negative sampling support.

Usage:
    python scripts/compare_models.py --dataset ml-1m --device cpu
"""

import sys
import argparse
import logging
import pickle
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.minionerec import MinioneRec
from src.models.baselines import TwoTowerSASRec
from src.data.dataset import SequentialDataset
from src.training.trainer import Trainer
from src.training.metrics import evaluate_predictions

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger(__name__)

COMMON = dict(
    d_model=64,
    max_seq_len=20,
    dropout=0.1,
    temperature=0.07,
    batch_size=256,
    lr=0.001,
    weight_decay=1e-5,
    max_epochs=30,
    patience=5,
    grad_clip=1.0,
    log_every=200,
    k_list=[5, 10, 20],
    num_negatives=256,
    neg_sampling='mixed',
)


def evaluate_full(model, data, device, max_seq_len, k_list):
    model.eval()
    num_items = data['num_items']
    all_item_ids = torch.arange(num_items, device=device)
    item_reprs = model.encode_items(all_item_ids).cpu().numpy()

    test_samples = data['test']
    user_reprs, ground_truth = [], []

    for sample in test_samples:
        history = sample['history'][-max_seq_len:]
        seq_len = len(history)
        padded = [0] * (max_seq_len - seq_len) + history
        mask = [0.0] * (max_seq_len - seq_len) + [1.0] * seq_len

        user_id = torch.tensor([sample['user_idx']], dtype=torch.long, device=device)
        item_seq = torch.tensor([padded], dtype=torch.long, device=device)
        mask_t = torch.tensor([mask], dtype=torch.float, device=device)

        repr_ = model.encode_users(user_id, item_seq, mask_t)
        user_reprs.append(repr_.cpu().numpy())
        ground_truth.append(sample['target'])

    user_reprs = np.vstack(user_reprs)
    ground_truth = np.array(ground_truth)
    scores = user_reprs @ item_reprs.T
    max_k = max(k_list)
    top_indices = np.argsort(-scores, axis=1)[:, :max_k]
    return evaluate_predictions(top_indices, ground_truth, k_list)


def train_and_evaluate(model_class, model_name, data, device, **model_kwargs):
    logger.info(f"\n{'='*60}")
    logger.info(f"Training: {model_name}")
    logger.info(f"{'='*60}")

    c = COMMON
    max_seq_len = c['max_seq_len']

    train_dataset = SequentialDataset(data['train'], max_seq_len=max_seq_len)
    val_dataset = SequentialDataset(data['val'], max_seq_len=max_seq_len)
    train_loader = DataLoader(train_dataset, batch_size=c['batch_size'], shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=c['batch_size'], shuffle=False)

    model = model_class(**model_kwargs)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"  Parameters: {total_params:,}")

    save_dir = Path(__file__).parent.parent / "outputs" / "comparison"
    save_dir.mkdir(parents=True, exist_ok=True)

    trainer = Trainer(
        model=model, train_loader=train_loader, val_loader=val_loader,
        lr=c['lr'], weight_decay=c['weight_decay'], device=device,
        max_epochs=c['max_epochs'], patience=c['patience'],
        grad_clip=c['grad_clip'], log_every=c['log_every'],
        save_dir=str(save_dir),
    )
    trainer.fit()

    ckpt = torch.load(save_dir / 'best_model.pt', map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device)
    return evaluate_full(model, data, device, max_seq_len, c['k_list'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['ml-100k', 'ml-1m'], default='ml-1m')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'

    project_root = Path(__file__).parent.parent
    data_path = project_root / 'data' / 'processed' / f'{args.dataset.replace("-", "")}.pkl'
    logger.info(f"Loading {args.dataset} from {data_path}")

    with open(data_path, 'rb') as f:
        data = pickle.load(f)

    num_users = data['num_users']
    num_items = data['num_items']
    c = COMMON

    logger.info(f"  Users: {num_users}, Items: {num_items}")
    logger.info(f"  Train: {len(data['train'])}, Val: {len(data['val'])}, Test: {len(data['test'])}")
    logger.info(f"  Neg sampling: {c['neg_sampling']}, num_negatives: {c['num_negatives']}")

    results = {}

    # 1. Popularity baseline
    logger.info(f"\n{'='*60}")
    logger.info("Baseline: Popularity")
    logger.info(f"{'='*60}")
    item_counts = np.zeros(num_items)
    for sample in data['train']:
        item_counts[sample['target']] += 1
    pop_ranking = np.argsort(-item_counts)[:max(c['k_list'])]
    test_gt = np.array([s['target'] for s in data['test']])
    pop_preds = np.tile(pop_ranking, (len(test_gt), 1))
    results['Popularity'] = evaluate_predictions(pop_preds, test_gt, c['k_list'])
    for m, v in sorted(results['Popularity'].items()):
        logger.info(f"  {m}: {v:.6f}")

    # 2. SASRec (mixed negatives)
    sasrec_kwargs = dict(
        num_users=num_users, num_items=num_items,
        d_model=c['d_model'], num_heads=4, d_ff=128, num_layers=2,
        max_seq_len=c['max_seq_len'], dropout=c['dropout'],
        temperature=c['temperature'],
        num_negatives=c['num_negatives'], neg_sampling=c['neg_sampling'],
    )
    results['SASRec'] = train_and_evaluate(TwoTowerSASRec, 'SASRec (mixed neg)', data, device, **sasrec_kwargs)

    # 3. MinioneRec (mixed negatives)
    minionerec_kwargs = dict(
        num_users=num_users, num_items=num_items,
        d_model=c['d_model'], d_hidden=128,
        max_seq_len=c['max_seq_len'], dropout=c['dropout'],
        temperature=c['temperature'], num_prototypes=32, use_protonet=True,
        num_negatives=c['num_negatives'], neg_sampling=c['neg_sampling'],
    )
    results['MinioneRec'] = train_and_evaluate(MinioneRec, 'MinioneRec (mixed neg)', data, device, **minionerec_kwargs)

    # Print comparison
    logger.info(f"\n{'='*70}")
    logger.info(f"{'FINAL COMPARISON (' + args.dataset.upper() + ')':^70}")
    logger.info(f"{'='*70}")

    metrics_to_show = sorted(results['Popularity'].keys())
    header = f"{'Model':<20}"
    for m in metrics_to_show:
        header += f"{m:>14}"
    logger.info(header)
    logger.info("-" * 70)

    for model_name in ['Popularity', 'SASRec', 'MinioneRec']:
        row = f"{model_name:<20}"
        for m in metrics_to_show:
            val = results[model_name].get(m, 0)
            row += f"{val:>14.6f}"
        logger.info(row)

    logger.info("=" * 70)

    # Relative improvements
    logger.info("\nRelative to SASRec:")
    for m in metrics_to_show:
        sasrec_val = results['SASRec'][m]
        minionerec_val = results['MinioneRec'][m]
        if sasrec_val > 0:
            diff = (minionerec_val - sasrec_val) / sasrec_val * 100
            logger.info(f"  {m}: MinioneRec {'+' if diff > 0 else ''}{diff:.1f}%")

    logger.info("\nRelative to Popularity:")
    for m in metrics_to_show:
        pop_val = results['Popularity'][m]
        for mn in ['SASRec', 'MinioneRec']:
            mn_val = results[mn][m]
            if pop_val > 0:
                diff = (mn_val - pop_val) / pop_val * 100
                logger.info(f"  {m}: {mn} {'+' if diff > 0 else ''}{diff:.1f}% vs Popularity")

    # Save
    output_path = project_root / 'outputs' / 'comparison' / f'{args.dataset}_comparison_results.json'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nResults saved to {output_path}")


if __name__ == '__main__':
    main()
