from __future__ import annotations
from typing import Dict, List, Tuple
import math

def precision_at_k(rels: List[int], k: int) -> float:
    rels_k = rels[:k]
    return sum(rels_k) / max(1, len(rels_k))

def recall_at_k(rels: List[int], total_relevant: int, k: int) -> float:
    return sum(rels[:k]) / max(1, total_relevant)

def hit_at_k(rels: List[int], k: int) -> float:
    return 1.0 if any(rels[:k]) else 0.0

def mrr(rels: List[int]) -> float:
    for i, r in enumerate(rels, start=1):
        if r:
            return 1.0 / i
    return 0.0

def dcg(rels: List[int], k: int) -> float:
    s = 0.0
    for i, rel in enumerate(rels[:k], start=1):
        if rel:
            s += 1.0 / math.log2(i + 1)
    return s

def ndcg(rels: List[int], k: int) -> float:
    ideal = sorted(rels, reverse=True)
    idcg = dcg(ideal, k)
    return 0.0 if idcg == 0 else dcg(rels, k) / idcg
