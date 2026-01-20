from __future__ import annotations
from typing import List, Tuple, Dict
from dataclasses import dataclass

from ..utils import Chunk, Query

@dataclass
class HybridResult:
    chunk: Chunk
    score: float
    details: Dict[str, float]

def reciprocal_rank_fusion(
    bm25_results: List[Tuple[Chunk, float]],
    vector_results: List[Tuple[Chunk, float]],
    k: int = 60,
    top_k: int = 10,
) -> List[HybridResult]:
    """RRF: score = sum(1 / (k + rank)) across systems.
    Ignores absolute scores and relies on ranks.
    """
    ranks: Dict[str, Dict[str, float]] = {}
    for sys_name, results in [("bm25", bm25_results), ("vector", vector_results)]:
        for r, (c, _s) in enumerate(results, start=1):
            ranks.setdefault(c.chunk_id, {}).update({sys_name: 1.0 / (k + r)})

    merged = []
    for cid, det in ranks.items():
        score = sum(det.values())
        # pick representative chunk
        chunk = next(c for c, _ in bm25_results + vector_results if c.chunk_id == cid)
        merged.append(HybridResult(chunk=chunk, score=score, details=det))
    merged.sort(key=lambda x: x.score, reverse=True)
    return merged[:top_k]
