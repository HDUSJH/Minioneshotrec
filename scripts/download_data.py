"""
Download and preprocess MovieLens datasets (100K and 1M).

Usage:
    python scripts/download_data.py --dataset ml-100k
    python scripts/download_data.py --dataset ml-1m
"""

import sys
import os
import argparse
import logging
import zipfile
import pickle
import json
import numpy as np
import pandas as pd
import requests
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

ML100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def download_and_extract(url: str, dest_dir: Path):
    """Download and extract a zip file."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / "archive.zip"

    if not zip_path.exists():
        logger.info(f"Downloading from {url}...")
        resp = requests.get(url, stream=True)
        resp.raise_for_status()
        with open(zip_path, 'wb') as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        logger.info(f"  Saved to {zip_path}")

    logger.info("Extracting...")
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(dest_dir)
    logger.info("  Done.")


def preprocess_ml100k(min_interactions=5):
    """Preprocess MovieLens-100K for sequential recommendation."""
    data_path = RAW_DIR / "ml-100k" / "ml-100k" / "u.data"
    logger.info(f"Loading ML-100K from {data_path}")

    ratings = pd.read_csv(
        data_path, sep='\t', header=None,
        names=['user_id', 'item_id', 'rating', 'timestamp'],
    )
    logger.info(f"  Raw: {len(ratings)} ratings, {ratings['user_id'].nunique()} users, {ratings['item_id'].nunique()} items")

    # Filter by rating >= 4 (implicit positive)
    ratings = ratings[ratings['rating'] >= 4]
    logger.info(f"  After rating >= 4: {len(ratings)} ratings")

    # Filter by min interactions
    user_counts = ratings['user_id'].value_counts()
    item_counts = ratings['item_id'].value_counts()
    valid_users = user_counts[user_counts >= min_interactions].index
    valid_items = item_counts[item_counts >= min_interactions].index
    ratings = ratings[ratings['user_id'].isin(valid_users) & ratings['item_id'].isin(valid_items)]
    logger.info(f"  After filtering (min {min_interactions}): {len(ratings)} ratings, {ratings['user_id'].nunique()} users, {ratings['item_id'].nunique()} items")

    # Remap IDs (1-indexed, 0=padding)
    user2idx = {uid: i + 1 for i, uid in enumerate(sorted(ratings['user_id'].unique()))}
    item2idx = {iid: i + 1 for i, iid in enumerate(sorted(ratings['item_id'].unique()))}
    ratings['user_idx'] = ratings['user_id'].map(user2idx)
    ratings['item_idx'] = ratings['item_id'].map(item2idx)

    num_users = len(user2idx) + 1
    num_items = len(item2idx) + 1

    # Sort by timestamp per user
    ratings = ratings.sort_values(['user_idx', 'timestamp'])
    user_sequences = ratings.groupby('user_idx')['item_idx'].apply(list).to_dict()

    # Build splits
    max_seq_len = 20
    train_samples, val_samples, test_samples = [], [], []
    for user_idx, items in user_sequences.items():
        if len(items) < min_interactions:
            continue
        test_samples.append({'user_idx': int(user_idx), 'history': items[:-1], 'target': items[-1]})
        if len(items) >= 3:
            val_samples.append({'user_idx': int(user_idx), 'history': items[:-2], 'target': items[-2]})
        for i in range(1, len(items) - 2):
            history = items[max(0, i - max_seq_len):i]
            train_samples.append({'user_idx': int(user_idx), 'history': history, 'target': items[i]})

    logger.info(f"  Train: {len(train_samples)}, Val: {len(val_samples)}, Test: {len(test_samples)}")

    # Save
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    data = {
        'train': train_samples, 'val': val_samples, 'test': test_samples,
        'num_users': num_users, 'num_items': num_items,
        'user2idx': user2idx, 'item2idx': item2idx,
        'user_sequences': user_sequences,
        'dataset_name': 'ml-100k',
    }
    out_path = PROCESSED_DIR / "ml100k.pkl"
    with open(out_path, 'wb') as f:
        pickle.dump(data, f)

    stats = {
        'dataset': 'MovieLens-100K', 'num_interactions': len(ratings),
        'num_users': num_users - 1, 'num_items': num_items - 1,
        'num_train': len(train_samples), 'num_val': len(val_samples), 'num_test': len(test_samples),
    }
    with open(PROCESSED_DIR / "ml100k_stats.json", 'w') as f:
        json.dump(stats, f, indent=2)

    logger.info(f"[OK] Saved to {out_path}")
    return out_path


def preprocess_ml1m(min_interactions=5):
    """Preprocess MovieLens-1M for sequential recommendation."""
    data_path = RAW_DIR / "ml-1m" / "ml-1m" / "ratings.dat"
    logger.info(f"Loading ML-1M from {data_path}")

    ratings = pd.read_csv(
        data_path, sep='::', engine='python', header=None,
        names=['user_id', 'item_id', 'rating', 'timestamp'],
    )
    logger.info(f"  Raw: {len(ratings)} ratings, {ratings['user_id'].nunique()} users, {ratings['item_id'].nunique()} items")

    ratings = ratings[ratings['rating'] >= 4]
    logger.info(f"  After rating >= 4: {len(ratings)} ratings")

    user_counts = ratings['user_id'].value_counts()
    item_counts = ratings['item_id'].value_counts()
    valid_users = user_counts[user_counts >= min_interactions].index
    valid_items = item_counts[item_counts >= min_interactions].index
    ratings = ratings[ratings['user_id'].isin(valid_users) & ratings['item_id'].isin(valid_items)]
    logger.info(f"  After filtering: {len(ratings)} ratings, {ratings['user_id'].nunique()} users, {ratings['item_id'].nunique()} items")

    user2idx = {uid: i + 1 for i, uid in enumerate(sorted(ratings['user_id'].unique()))}
    item2idx = {iid: i + 1 for i, iid in enumerate(sorted(ratings['item_id'].unique()))}
    ratings['user_idx'] = ratings['user_id'].map(user2idx)
    ratings['item_idx'] = ratings['item_id'].map(item2idx)

    num_users = len(user2idx) + 1
    num_items = len(item2idx) + 1

    ratings = ratings.sort_values(['user_idx', 'timestamp'])
    user_sequences = ratings.groupby('user_idx')['item_idx'].apply(list).to_dict()

    max_seq_len = 20
    train_samples, val_samples, test_samples = [], [], []
    for user_idx, items in user_sequences.items():
        if len(items) < min_interactions:
            continue
        test_samples.append({'user_idx': int(user_idx), 'history': items[:-1], 'target': items[-1]})
        if len(items) >= 3:
            val_samples.append({'user_idx': int(user_idx), 'history': items[:-2], 'target': items[-2]})
        for i in range(1, len(items) - 2):
            history = items[max(0, i - max_seq_len):i]
            train_samples.append({'user_idx': int(user_idx), 'history': history, 'target': items[i]})

    logger.info(f"  Train: {len(train_samples)}, Val: {len(val_samples)}, Test: {len(test_samples)}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    data = {
        'train': train_samples, 'val': val_samples, 'test': test_samples,
        'num_users': num_users, 'num_items': num_items,
        'user2idx': user2idx, 'item2idx': item2idx,
        'user_sequences': user_sequences,
        'dataset_name': 'ml-1m',
    }
    out_path = PROCESSED_DIR / "ml1m.pkl"
    with open(out_path, 'wb') as f:
        pickle.dump(data, f)

    stats = {
        'dataset': 'MovieLens-1M', 'num_interactions': len(ratings),
        'num_users': num_users - 1, 'num_items': num_items - 1,
        'num_train': len(train_samples), 'num_val': len(val_samples), 'num_test': len(test_samples),
    }
    with open(PROCESSED_DIR / "ml1m_stats.json", 'w') as f:
        json.dump(stats, f, indent=2)

    logger.info(f"[OK] Saved to {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['ml-100k', 'ml-1m', 'both'], default='both')
    args = parser.parse_args()

    if args.dataset in ('ml-100k', 'both'):
        logger.info("=" * 60)
        logger.info("Processing MovieLens-100K")
        logger.info("=" * 60)
        download_and_extract(ML100K_URL, RAW_DIR / "ml-100k")
        preprocess_ml100k()

    if args.dataset in ('ml-1m', 'both'):
        logger.info("=" * 60)
        logger.info("Processing MovieLens-1M")
        logger.info("=" * 60)
        download_and_extract(ML1M_URL, RAW_DIR / "ml-1m")
        preprocess_ml1m()

    logger.info("\nAll done!")


if __name__ == '__main__':
    main()
