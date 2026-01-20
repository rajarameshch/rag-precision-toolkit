from __future__ import annotations
from typing import List, Tuple, Dict
from rank_bm25 import BM25Okapi

from ..utils import Chunk, Query

def tokenize(text: str) -> List[str]:
    return [t for t in text.lower().split() if t]

class BM25Index:
    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        self.corpus = [tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(self.corpus)

    def search(self, query: Query, top_k: int = 10) -> List[Tuple[Chunk, float]]:
        scores = self.bm25.get_scores(tokenize(query.text))
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        return [(self.chunks[i], float(s)) for i, s in ranked]
