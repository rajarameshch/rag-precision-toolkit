from __future__ import annotations
from typing import List, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .base import Embedder

class TfidfEmbedder(Embedder):
    """Local baseline embedder. Not SOTA, but dependency-light and deterministic."""
    def __init__(self, max_features: int = 5000):
        self.vectorizer = TfidfVectorizer(max_features=max_features)
        self._fitted = False

    def fit(self, corpus_texts: List[str]) -> None:
        self.vectorizer.fit(corpus_texts)
        self._fitted = True

    def embed(self, texts: List[str]) -> np.ndarray:
        if not self._fitted:
            # Fit on provided texts as a fallback (demo-friendly)
            self.fit(texts)
        X = self.vectorizer.transform(texts)
        return X.astype(np.float32).toarray()
