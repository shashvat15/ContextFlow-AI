from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from app.ingestion.models import Chunk
from .lexical import BM25Retriever
from .vector_index import SearchHit, VectorIndex


@dataclass(frozen=True, slots=True)
class HybridHit:
    chunk: Chunk
    score: float
    dense_rank: int | None
    lexical_rank: int | None


class HybridRetriever:
    """Combine dense and BM25 ranks using reciprocal-rank fusion (RRF)."""

    def __init__(self, vector_index: VectorIndex, lexical: BM25Retriever, *, rrf_k: int = 60):
        if rrf_k < 1:
            raise ValueError("rrf_k must be positive")
        self.vector_index = vector_index
        self.lexical = lexical
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        query_vector: Sequence[float],
        *,
        tenant_id: str,
        limit: int = 5,
        candidate_limit: int | None = None,
    ) -> list[HybridHit]:
        if limit < 1:
            raise ValueError("limit must be positive")
        candidates = candidate_limit or max(limit * 4, 20)
        dense = self.vector_index.search(query_vector, tenant_id=tenant_id, limit=candidates)
        lexical = self.lexical.search(query, tenant_id=tenant_id, limit=candidates)
        dense_ranks = {hit.chunk.chunk_id: rank for rank, hit in enumerate(dense, start=1)}
        lexical_ranks = {hit.chunk.chunk_id: rank for rank, hit in enumerate(lexical, start=1)}
        chunks = {hit.chunk.chunk_id: hit.chunk for hit in [*dense, *lexical]}
        fused = []
        for chunk_id, chunk in chunks.items():
            d_rank = dense_ranks.get(chunk_id)
            l_rank = lexical_ranks.get(chunk_id)
            score = (1 / (self.rrf_k + d_rank) if d_rank else 0.0) + (
                1 / (self.rrf_k + l_rank) if l_rank else 0.0
            )
            fused.append(HybridHit(chunk, score, d_rank, l_rank))
        return sorted(fused, key=lambda hit: (-hit.score, hit.chunk.chunk_id))[:limit]
