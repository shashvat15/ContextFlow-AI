from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import sqrt
from typing import Protocol

from app.ingestion.models import Chunk

from .embeddings import EmbeddingProvider


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk: Chunk
    score: float


class VectorIndex(Protocol):
    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None: ...
    def search(self, vector: Sequence[float], *, tenant_id: str, limit: int = 5) -> list[SearchHit]: ...
    def delete_document(self, document_id: str, *, tenant_id: str, keep_version: str | None = None) -> None: ...
    def all_chunks(self) -> list[Chunk]: ...


class InMemoryVectorIndex:
    """Small cosine index for unit tests and local wiring; use Qdrant for real corpora."""

    def __init__(self):
        self._items: dict[str, tuple[Chunk, list[float]]] = {}

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("provide exactly one vector for each chunk")
        for chunk, vector in zip(chunks, vectors, strict=True):
            if not vector:
                raise ValueError("vectors cannot be empty")
            self._items[chunk.chunk_id] = (chunk, list(vector))

    def all_chunks(self) -> list[Chunk]:
        return [chunk for chunk, _ in self._items.values()]

    def delete_document(self, document_id: str, *, tenant_id: str, keep_version: str | None = None) -> None:
        self._items = {
            chunk_id: item for chunk_id, item in self._items.items()
            if not (
                item[0].document_id == document_id
                and item[0].tenant_id == tenant_id
                and (keep_version is None or item[0].document_version != keep_version)
            )
        }

    def search(self, vector: Sequence[float], *, tenant_id: str, limit: int = 5) -> list[SearchHit]:
        if limit < 1:
            raise ValueError("limit must be positive")
        hits = []
        for chunk, candidate in self._items.values():
            if chunk.tenant_id != tenant_id:
                continue
            if len(candidate) != len(vector):
                raise ValueError("query vector dimension does not match indexed vectors")
            denominator = sqrt(sum(x * x for x in candidate) * sum(x * x for x in vector))
            score = sum(x * y for x, y in zip(candidate, vector, strict=True)) / denominator if denominator else 0.0
            hits.append(SearchHit(chunk, score))
        return sorted(hits, key=lambda hit: (-hit.score, hit.chunk.chunk_id))[:limit]


class QdrantVectorIndex:
    """Qdrant adapter. Inject a QdrantClient to support local or remote deployments."""

    def __init__(self, client, collection_name: str, embeddings: EmbeddingProvider):
        self.client = client
        self.collection_name = collection_name
        self.embeddings = embeddings
        try:
            from qdrant_client.http import models
        except ImportError as exc:
            raise RuntimeError("install ContextFlow with `pip install -e '.[phase1]'` to use Qdrant") from exc
        self._models = models
        if not self.client.collection_exists(collection_name):
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(size=embeddings.dimensions, distance=models.Distance.COSINE),
            )

    @staticmethod
    def _to_chunk(point) -> Chunk:
        payload = point.payload or {}
        return Chunk(
            chunk_id=str(point.id), document_id=payload["document_id"],
            document_version=payload["document_version"], ordinal=int(payload["ordinal"]),
            text=payload["text"], start_char=int(payload["start_char"]),
            end_char=int(payload["end_char"]), section=payload.get("section"),
            source_name=payload["source_name"], tenant_id=payload["tenant_id"],
        )

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("provide exactly one vector for each chunk")
        points = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            if len(vector) != self.embeddings.dimensions:
                raise ValueError("vector dimension does not match configured embedding model")
            points.append(self._models.PointStruct(
                id=chunk.chunk_id,
                vector=list(vector),
                payload={
                    "document_id": chunk.document_id,
                    "document_version": chunk.document_version,
                    "ordinal": chunk.ordinal,
                    "text": chunk.text,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                    "section": chunk.section,
                    "source_name": chunk.source_name,
                    "tenant_id": chunk.tenant_id,
                    "embedding_model": self.embeddings.model_id,
                },
            ))
        if points:
            self.client.upsert(collection_name=self.collection_name, points=points, wait=True)

    def all_chunks(self) -> list[Chunk]:
        chunks: list[Chunk] = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name, limit=256, offset=offset,
                with_payload=True, with_vectors=False,
            )
            chunks.extend(self._to_chunk(point) for point in points)
            if offset is None:
                break
        return chunks

    def delete_document(self, document_id: str, *, tenant_id: str, keep_version: str | None = None) -> None:
        models = self._models
        selector = models.FilterSelector(filter=models.Filter(
            must=[
                models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
                models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
            ],
            must_not=([
                models.FieldCondition(key="document_version", match=models.MatchValue(value=keep_version))
            ] if keep_version else []),
        ))
        self.client.delete(collection_name=self.collection_name, points_selector=selector, wait=True)

    def search(self, vector: Sequence[float], *, tenant_id: str, limit: int = 5) -> list[SearchHit]:
        if len(vector) != self.embeddings.dimensions:
            raise ValueError("query vector dimension does not match configured embedding model")
        if limit < 1:
            raise ValueError("limit must be positive")
        models = self._models
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=list(vector),
            query_filter=models.Filter(must=[
                models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
                models.FieldCondition(key="embedding_model", match=models.MatchValue(value=self.embeddings.model_id)),
            ]),
            limit=limit,
            with_payload=True,
        )
        return [SearchHit(self._to_chunk(point), float(point.score)) for point in response.points]
