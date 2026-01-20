from __future__ import annotations
from typing import Dict, List, Tuple
import json
import os

from .utils import Document, Query
from .chunking.strategies import FixedCharChunker, SentenceWindowChunker, HeadingAwareChunker
from .embeddings.tfidf_embedder import TfidfEmbedder
from .retrieval.bm25 import BM25Index
from .retrieval.vector import VectorIndex
from .retrieval.hybrid import reciprocal_rank_fusion
from .rerank.simple import SimpleOverlapReranker

CHUNKERS = {
    "fixed_char": FixedCharChunker,
    "sentence_window": SentenceWindowChunker,
    "heading_aware": HeadingAwareChunker,
}

def build_indices(docs: List[Document], chunker_name: str, chunker_args: Dict, embedder_args: Dict):
    chunker = CHUNKERS[chunker_name](**chunker_args)
    chunks = []
    for d in docs:
        chunks.extend(chunker.chunk(d))

    embedder = TfidfEmbedder(**embedder_args)
    embedder.fit([c.text for c in chunks])

    bm25 = BM25Index(chunks)
    vec = VectorIndex(chunks, embedder=embedder)
    vec.build()
    return chunks, bm25, vec

def retrieve(
    bm25: BM25Index,
    vec: VectorIndex,
    query: Query,
    top_k: int,
    hybrid: bool = True,
):
    bm = bm25.search(query, top_k=top_k)
    vv = vec.search(query, top_k=top_k)
    if not hybrid:
        # default to vector
        return [c for c, _s in vv], {"bm25": bm, "vector": vv}

    hy = reciprocal_rank_fusion(bm, vv, top_k=top_k)
    return [h.chunk for h in hy], {"bm25": bm, "vector": vv, "hybrid": hy}

def rerank(query: Query, candidates: List[Tuple], top_k: int = 10):
    rr = SimpleOverlapReranker(alpha=0.7)
    # candidates can be (Chunk, score) or chunks without score
    if candidates and isinstance(candidates[0], tuple):
        cand = candidates
    else:
        cand = [(c, 0.0) for c in candidates]
    out = rr.rerank(query, cand, top_k=top_k)
    return out
