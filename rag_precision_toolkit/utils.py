from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence
import hashlib
import json

def stable_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

@dataclass
class Document:
    doc_id: str
    text: str
    metadata: Dict[str, Any]

@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    metadata: Dict[str, Any]

@dataclass
class Query:
    qid: str
    text: str
    metadata: Dict[str, Any]

@dataclass
class Retrieved:
    qid: str
    doc_id: str
    score: float
    rank: int
    source: str  # "bm25" | "vector" | "hybrid" | "rerank"

def to_jsonl(path: str, rows: Sequence[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
