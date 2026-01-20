from __future__ import annotations
from typing import List, Tuple
import math

from .base import Reranker
from ..utils import Chunk, Query

class SimpleOverlapReranker(Reranker):
    """Lightweight baseline reranker.
    Scores candidates by token overlap with query + initial score.
    """
    def __init__(self, alpha: float = 0.7):
        self.alpha = alpha

    def rerank(self, query: Query, candidates: List[Tuple[Chunk, float]], top_k: int = 10) -> List[Tuple[Chunk, float]]:
        q = set(query.text.lower().split())
        scored = []
        for c, s in candidates:
            toks = set(c.text.lower().split())
            overlap = len(q & toks) / max(1, len(q))
            new_s = self.alpha * float(s) + (1 - self.alpha) * overlap
            scored.append((c, new_s))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
