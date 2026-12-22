from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from app.ingestion.models import Chunk

from .hybrid import HybridHit


@dataclass(frozen=True, slots=True)
class RankedChunk:
    chunk: Chunk
    score: float
    dense_rank: int | None = None
    lexical_rank: int | None = None


class Reranker(Protocol):
    def rerank(self, query: str, hits: Sequence[HybridHit], *, limit: int) -> list[RankedChunk]: ...


class CrossEncoderReranker:
    """Optional semantic pair scorer; initialize the model once and reuse it."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        model=None,
    ):
        self.model_name = model_name
        if model is not None:
            self._model = model
            return
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                'install ContextFlow with `pip install -e ".[embeddings]"` to use reranking'
            ) from exc
        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, hits: Sequence[HybridHit], *, limit: int = 5) -> list[RankedChunk]:
        if limit < 1:
            raise ValueError("limit must be positive")
        if not hits:
            return []
        scores = self._model.predict([(query, hit.chunk.text) for hit in hits])
        ranked = [
            RankedChunk(hit.chunk, float(score), hit.dense_rank, hit.lexical_rank)
            for hit, score in zip(hits, scores, strict=True)
        ]
        return sorted(ranked, key=lambda hit: (-hit.score, hit.chunk.chunk_id))[:limit]


class FusionReranker:
    """No-model option that preserves the hybrid rank order for fast local runs."""

    def rerank(self, query: str, hits: Sequence[HybridHit], *, limit: int = 5) -> list[RankedChunk]:
        if limit < 1:
            raise ValueError("limit must be positive")
        return [RankedChunk(hit.chunk, hit.score, hit.dense_rank, hit.lexical_rank) for hit in hits[:limit]]
