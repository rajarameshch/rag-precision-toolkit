from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List, Tuple
from ..utils import Chunk, Query

class Reranker(ABC):
    @abstractmethod
    def rerank(self, query: Query, candidates: List[Tuple[Chunk, float]], top_k: int = 10) -> List[Tuple[Chunk, float]]:
        raise NotImplementedError
