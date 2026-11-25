from __future__ import annotations

import math


def dcg_at_k(relevances: list[float], k: int) -> float:
    total = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        total += (2.0**rel - 1.0) / math.log2(idx + 1)
    return total


def ndcg_at_k(relevances: list[float], k: int) -> float:
    ideal = sorted(relevances, reverse=True)
    idcg = dcg_at_k(ideal, k)
    if idcg <= 0.0:
        return 0.0
    return round(dcg_at_k(relevances, k) / idcg, 4)


def mean_reciprocal_rank(relevances: list[float], threshold: float = 2.0) -> float:
    for idx, rel in enumerate(relevances, start=1):
        if rel >= threshold:
            return round(1.0 / idx, 4)
    return 0.0


def precision_at_k(relevances: list[float], k: int, threshold: float = 2.0) -> float:
    top_k = relevances[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for r in top_k if r >= threshold)
    return round(hits / len(top_k), 4)


def spearman_rho(predicted_scores: list[float], gold_relevances: list[float]) -> float:
    n = len(predicted_scores)
    if n < 2:
        return 0.0

    def _rank(vals: list[float]) -> list[float]:
        indexed = sorted(enumerate(vals), key=lambda x: x[1], reverse=True)
        ranks = [0.0] * n
        for r, (idx, _) in enumerate(indexed, start=1):
            ranks[idx] = float(r)
        return ranks

    r_pred = _rank(predicted_scores)
    r_gold = _rank(gold_relevances)
    d_sq = sum((a - b) ** 2 for a, b in zip(r_pred, r_gold, strict=False))
    denom = n * (n**2 - 1)
    return round(1.0 - (6.0 * d_sq / denom), 4) if denom else 0.0
