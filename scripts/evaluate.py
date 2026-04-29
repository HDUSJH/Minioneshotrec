"""
Evaluate trained model on test set with standard and few-shot metrics.

Usage:
    python scripts/evaluate.py --config configs/ml100k.yaml --checkpoint outputs/ml100k_minionerec/best_model.pt
"""

import sys
import argparse
import logging
import yaml
import pickle
import json
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.minionerec import MinioneRec
from src.models.baselines import TwoTowerSASRec
from src.data.dataset import FewShotDataset
from src.training.metrics import evaluate_predictions

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger(__name__)


def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def evaluate_standard(model, data, device, max_seq_len, k_list, model_type):
    """Standard evaluation: encode all users/items, compute metrics."""
    model.eval()
    num_items = data['num_items']

    # Encode all items
    all_item_ids = torch.arange(num_items, device=device)
    all_item_reprs = model.encode_items(all_item_ids).cpu().numpy()

    # Encode test users
    test_samples = data['test']
    user_reprs = []
    ground_truth = []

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

    scores = user_reprs @ all_item_reprs.T
    max_k = max(k_list)
    top_indices = np.argsort(-scores, axis=1)[:, :max_k]

    return evaluate_predictions(top_indices, ground_truth, k_list)


def evaluate_fewshot(model, user_sequences, device, max_seq_len, k_list, k_shots=[1, 3, 5]):
    """Few-shot evaluation: evaluate with K-shot user history."""
    model.eval()
    num_items = max(max(seq) for seq in user_sequences.values()) + 1

    all_item_ids = torch.arange(num_items, device=device)
    all_item_reprs = model.encode_items(all_item_ids).cpu().numpy()

    results = {}
    for k_shot in k_shots:
        logger.info(f"  Evaluating {k_shot}-shot...")
        fs_dataset = FewShotDataset(
            user_sequences, max_seq_len=max_seq_len,
            k_shot=k_shot, num_episodes=500, seed=42,
        )

        user_reprs = []
        ground_truth = []

        for i in range(len(fs_dataset)):
            sample = fs_dataset[i]
            user_id = sample['user_ids'].unsqueeze(0).to(device)
            item_seq = sample['item_seq'].unsqueeze(0).to(device)
            mask_t = sample['mask'].unsqueeze(0).to(device)

            repr_ = model.encode_users(user_id, item_seq, mask_t)
            user_reprs.append(repr_.cpu().numpy())
            ground_truth.append(sample['pos_item_ids'].item())

        user_reprs = np.vstack(user_reprs)
        ground_truth = np.array(ground_truth)

        scores = user_reprs @ all_item_reprs.T
        max_k = max(k_list)
        top_indices = np.argsort(-scores, axis=1)[:, :max_k]

        fs_results = evaluate_predictions(top_indices, ground_truth, k_list)
        results[f'{k_shot}-shot'] = fs_results

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/ml100k.yaml')
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--device', default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    project_root = Path(__file__).parent.parent
    device = args.device or config['training']['device']
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'

    # Find checkpoint
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    else:
        ckpt_path = project_root / "outputs" / config['experiment_name'] / "best_model.pt"

    # Load data
    data_path = project_root / config['data']['path']
    with open(data_path, 'rb') as f:
        data = pickle.load(f)

    num_users = data['num_users']
    num_items = data['num_items']
    max_seq_len = config['data']['max_seq_len']
    k_list = config['eval']['k_list']

    # Load model
    mc = config['model']
    model_type = mc['type']

    if model_type == 'minionerec':
        model = MinioneRec(
            num_users=num_users, num_items=num_items,
            d_model=mc['d_model'], d_hidden=mc.get('d_hidden', 128),
            max_seq_len=max_seq_len, dropout=0.0,
            temperature=mc['temperature'],
            num_prototypes=mc.get('num_prototypes', 32),
            use_protonet=mc.get('use_protonet', True),
        )
    elif model_type == 'sasrec':
        model = TwoTowerSASRec(
            num_users=num_users, num_items=num_items,
            d_model=mc['d_model'], num_heads=mc.get('num_heads', 4),
            d_ff=mc.get('d_ff', 128), num_layers=mc.get('num_layers', 2),
            max_seq_len=max_seq_len, dropout=0.0,
            temperature=mc['temperature'],
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    logger.info(f"Loaded checkpoint from epoch {checkpoint['epoch']}, val_loss={checkpoint['val_loss']:.4f}")

    # Standard evaluation
    logger.info(f"\n{'='*60}")
    logger.info(f"Standard Evaluation - {model_type}")
    logger.info(f"{'='*60}")

    results = evaluate_standard(model, data, device, max_seq_len, k_list, model_type)
    for metric, value in sorted(results.items()):
        logger.info(f"  {metric:20s}: {value:.6f}")

    # Few-shot evaluation (only for MinioneRec)
    fewshot_results = {}
    if model_type == 'minionerec' and 'user_sequences' in data:
        logger.info(f"\n{'='*60}")
        logger.info(f"Few-Shot Evaluation")
        logger.info(f"{'='*60}")
        fewshot_results = evaluate_fewshot(
            model, data['user_sequences'], device, max_seq_len, k_list,
            k_shots=[1, 3, 5],
        )
        for shot_name, shot_results in fewshot_results.items():
            logger.info(f"\n  [{shot_name}]")
            for metric, value in sorted(shot_results.items()):
                logger.info(f"    {metric:20s}: {value:.6f}")

    # Popularity baseline
    logger.info(f"\n{'='*60}")
    logger.info(f"Popularity Baseline")
    logger.info(f"{'='*60}")
    item_counts = np.zeros(num_items)
    for sample in data['train']:
        item_counts[sample['target']] += 1
    pop_ranking = np.argsort(-item_counts)[:max(k_list)]
    test_gt = np.array([s['target'] for s in data['test']])
    pop_preds = np.tile(pop_ranking, (len(test_gt), 1))
    pop_results = evaluate_predictions(pop_preds, test_gt, k_list)
    for metric, value in sorted(pop_results.items()):
        logger.info(f"  {metric:20s}: {value:.6f}")

    # Save all results
    all_results = {
        'model': model_type,
        'standard': {k: float(v) for k, v in results.items()},
        'few_shot': {
            shot: {k: float(v) for k, v in sr.items()}
            for shot, sr in fewshot_results.items()
        },
        'popularity_baseline': {k: float(v) for k, v in pop_results.items()},
    }
    out_path = project_root / "outputs" / config['experiment_name'] / "eval_results.json"
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nResults saved to {out_path}")


if __name__ == '__main__':
    main()
