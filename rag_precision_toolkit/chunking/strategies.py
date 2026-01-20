from __future__ import annotations
from typing import List
import re

from .base import Chunker, make_chunk
from ..utils import Document, Chunk

class FixedCharChunker(Chunker):
    def __init__(self, chunk_size: int = 800, overlap: int = 120):
        assert chunk_size > 0 and overlap >= 0 and overlap < chunk_size
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, doc: Document) -> List[Chunk]:
        text = doc.text
        chunks: List[Chunk] = []
        step = self.chunk_size - self.overlap
        for i in range(0, max(1, len(text)), step):
            part = text[i:i+self.chunk_size].strip()
            if not part:
                continue
            chunks.append(make_chunk(doc, part, {"offset": i, "strategy": "fixed_char"}))
            if i + self.chunk_size >= len(text):
                break
        return chunks

class SentenceWindowChunker(Chunker):
    """Simple sentence-based chunker using regex sentence split.
    Good baseline when tokenizers aren't available.
    """
    def __init__(self, sentences_per_chunk: int = 5, overlap_sentences: int = 1):
        assert sentences_per_chunk > 0
        self.sentences_per_chunk = sentences_per_chunk
        self.overlap_sentences = max(0, overlap_sentences)

    def chunk(self, doc: Document) -> List[Chunk]:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", doc.text) if s.strip()]
        chunks: List[Chunk] = []
        step = max(1, self.sentences_per_chunk - self.overlap_sentences)
        for i in range(0, len(sents), step):
            window = sents[i:i+self.sentences_per_chunk]
            if not window:
                continue
            text = " ".join(window)
            chunks.append(make_chunk(doc, text, {"sent_start": i, "strategy": "sentence_window"}))
            if i + self.sentences_per_chunk >= len(sents):
                break
        return chunks

class HeadingAwareChunker(Chunker):
    """Heuristic chunker that tries to split on markdown-style headings."""
    def __init__(self, max_chars: int = 1200, overlap: int = 150):
        self.max_chars = max_chars
        self.overlap = overlap
        self.fallback = FixedCharChunker(chunk_size=max_chars, overlap=overlap)

    def chunk(self, doc: Document) -> List[Chunk]:
        parts = re.split(r"(?m)^(#{1,6}\s+.*)$", doc.text)
        # parts alternates: [pre, heading, body, heading, body, ...]
        sections = []
        if len(parts) <= 1:
            return self.fallback.chunk(doc)
        cur = ""
        for p in parts:
            if p.startswith("#"):
                if cur.strip():
                    sections.append(cur.strip())
                cur = p + "\n"
            else:
                cur += p
        if cur.strip():
            sections.append(cur.strip())

        chunks: List[Chunk] = []
        for si, sec in enumerate(sections):
            if len(sec) <= self.max_chars:
                chunks.append(make_chunk(doc, sec, {"section": si, "strategy": "heading_aware"}))
            else:
                # fallback chunk inside section
                tmp_doc = Document(doc_id=doc.doc_id, text=sec, metadata={**doc.metadata, "section": si})
                chunks.extend(self.fallback.chunk(tmp_doc))
        return chunks
