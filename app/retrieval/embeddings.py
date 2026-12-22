from __future__ import annotations

import re
from collections.abc import Sequence
from hashlib import blake2b
from typing import Protocol


class EmbeddingProvider(Protocol):
    """Converts text to vectors; implementations must return one fixed-size vector per input."""

    @property
    def model_id(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class HashingEmbeddings:
    """Deterministic, dependency-free vectors for tests and wiring checks, not semantic search."""

    def __init__(self, dimensions: int = 128):
        if dimensions < 8:
            raise ValueError("dimensions must be at least 8")
        self._dimensions = dimensions

    @property
    def model_id(self) -> str:
        return f"local-hash-v1-{self._dimensions}"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for token in re.findall(r"\w+", text.lower()):
                digest = blake2b(token.encode("utf-8"), digest_size=8).digest()
                number = int.from_bytes(digest, "big")
                index = number % self.dimensions
                vector[index] += -1.0 if (number >> 8) & 1 else 1.0
            norm = sum(value * value for value in vector) ** 0.5
            vectors.append([value / norm for value in vector] if norm else vector)
        return vectors


class SentenceTransformerEmbeddings:
    """Local semantic embeddings. Install the optional `phase1` dependencies to use."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("install ContextFlow with `pip install -e '.[phase1]'` to use this model") from exc
        self._model_name = model_name
        self._model = SentenceTransformer(model_name)
        self._dimensions = int(self._model.get_embedding_dimension())

    @property
    def model_id(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        encoded = self._model.encode(list(texts), normalize_embeddings=True)
        return encoded.tolist()
