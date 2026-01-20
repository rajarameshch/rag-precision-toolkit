from __future__ import annotations
from typing import List, Tuple
import numpy as np

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None

from ..utils import Chunk, Query
from ..embeddings.base import Embedder

class VectorIndex:
    def __init__(self, chunks: List[Chunk], embedder: Embedder):
        self.chunks = chunks
        self.embedder = embedder
        self._index = None
        self._vectors = None

    def build(self) -> None:
        vecs = self.embedder.embed([c.text for c in self.chunks]).astype(np.float32)
        self._vectors = vecs
        if faiss is None:
            self._index = None
            return
        d = vecs.shape[1]
        index = faiss.IndexFlatIP(d)
        faiss.normalize_L2(vecs)
        index.add(vecs)
        self._index = index

    def search(self, query: Query, top_k: int = 10) -> List[Tuple[Chunk, float]]:
        qv = self.embedder.embed([query.text]).astype(np.float32)
        if faiss is not None and self._index is not None:
            faiss.normalize_L2(qv)
            D, I = self._index.search(qv, top_k)
            out = []
            for rank, (i, s) in enumerate(zip(I[0].tolist(), D[0].tolist()), start=1):
                if i < 0:
                    continue
                out.append((self.chunks[i], float(s)))
            return out

        # Fallback: brute-force cosine-ish via dot on normalized vectors
        v = self._vectors
        if v is None:
            self.build()
            v = self._vectors
        v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
        qn = qv / (np.linalg.norm(qv, axis=1, keepdims=True) + 1e-9)
        sims = (v @ qn[0])
        idx = np.argsort(-sims)[:top_k]
        return [(self.chunks[int(i)], float(sims[int(i)])) for i in idx]
