from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List, Dict, Any
from ..utils import Document, Chunk, stable_id

class Chunker(ABC):
    @abstractmethod
    def chunk(self, doc: Document) -> List[Chunk]:
        raise NotImplementedError

def make_chunk(doc: Document, text: str, meta: Dict[str, Any]) -> Chunk:
    cid = stable_id(f"{doc.doc_id}:{text[:200]}")
    merged = dict(doc.metadata)
    merged.update(meta or {})
    return Chunk(chunk_id=cid, doc_id=doc.doc_id, text=text, metadata=merged)
