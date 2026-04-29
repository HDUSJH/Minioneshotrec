"""
Evaluation metrics for sequential recommendation.
"""

import numpy as np
from typing import List, Dict


def recall_at_k(predictions: np.ndarray, ground_truth: np.ndarray, k: int) -> float:
    top_k = predictions[:, :k]
    hits = np.any(top_k == ground_truth[:, None], axis=1)
    return float(hits.mean())


def ndcg_at_k(predictions: np.ndarray, ground_truth: np.ndarray, k: int) -> float:
    top_k = predictions[:, :k]
    hits = (top_k == ground_truth[:, None]).astype(float)
    positions = np.arange(1, k + 1)
    dcg = (hits / np.log2(positions + 1)).sum(axis=1)
    idcg = 1.0 / np.log2(2)
    return float((dcg / idcg).mean())


def mrr(predictions: np.ndarray, ground_truth: np.ndarray) -> float:
    B = predictions.shape[0]
    rr_sum = 0.0
    for i in range(B):
        matches = np.where(predictions[i] == ground_truth[i])[0]
        if len(matches) > 0:
            rr_sum += 1.0 / (matches[0] + 1)
    return float(rr_sum / B)


def hit_rate_at_k(predictions: np.ndarray, ground_truth: np.ndarray, k: int) -> float:
    return recall_at_k(predictions, ground_truth, k)


def evaluate_predictions(
    predictions: np.ndarray,
    ground_truth: np.ndarray,
    k_list: List[int] = [5, 10, 20],
) -> Dict[str, float]:
    results = {}
    max_k = max(k_list)
    if predictions.shape[1] < max_k:
        raise ValueError(f"Need at least {max_k} predictions, got {predictions.shape[1]}")

    for k in k_list:
        results[f'Recall@{k}'] = recall_at_k(predictions, ground_truth, k)
        results[f'NDCG@{k}'] = ndcg_at_k(predictions, ground_truth, k)
        results[f'HitRate@{k}'] = hit_rate_at_k(predictions, ground_truth, k)

    results['MRR'] = mrr(predictions, ground_truth)
    return results
