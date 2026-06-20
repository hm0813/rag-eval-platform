"""Pluggable embedding providers.

`local` uses sentence-transformers (a real production choice). `hash` is a
deterministic, dependency-free fallback so the platform runs end-to-end on a
laptop without downloading model weights — useful for CI and quick demos.
Both implement the same `embed()` contract, selected by EMBEDDING_PROVIDER.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Protocol

from ..config import settings


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class LocalEmbedder:
    """sentence-transformers embeddings (loaded lazily on first use)."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(texts, normalize_embeddings=True)
        return [v.tolist() for v in vecs]


class HashEmbedder:
    """Deterministic bag-of-hashed-tokens embedding. No external dependencies.

    Not semantically strong, but stable and L2-normalized, so the whole
    retrieve→generate→evaluate loop works offline for demos and tests.
    """

    def __init__(self, dim: int) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            for token in text.lower().split():
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                vec[h % self.dim] += 1.0
            norm = sum(x * x for x in vec) ** 0.5 or 1.0
            out.append([x / norm for x in vec])
        return out


@lru_cache
def get_embedder() -> Embedder:
    if settings.embedding_provider == "hash":
        return HashEmbedder(settings.embedding_dim)
    return LocalEmbedder(settings.embedding_model)
