from __future__ import annotations

from hashlib import sha256

from app.ingestion.chunking import Chunker
from app.ingestion.models import Chunk, Document
from app.retrieval.embeddings import EmbeddingProvider
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.lexical import BM25Retriever
from app.retrieval.reranking import FusionReranker, RankedChunk, Reranker
from app.retrieval.vector_index import VectorIndex


class KnowledgeService:
    """Coordinates document versions, chunking, indexing, retrieval, and context selection."""

    def __init__(
        self,
        embeddings: EmbeddingProvider,
        vector_index: VectorIndex,
        *,
        chunker: Chunker | None = None,
        reranker: Reranker | None = None,
    ):
        self.embeddings = embeddings
        self.vector_index = vector_index
        self.chunker = chunker or Chunker()
        self.reranker = reranker or FusionReranker()
        # Rebuild the lexical snapshot from persisted vector payloads on service startup.
        self._chunks: list[Chunk] = vector_index.all_chunks()
        self._lexical = BM25Retriever(self._chunks)

    def ingest_text(
        self, *, content: str, source_name: str, tenant_id: str, document_id: str
    ) -> dict:
        if not content.strip():
            raise ValueError("document is empty")
        content_type = "text/markdown" if source_name.lower().endswith(".md") else "text/plain"
        version = sha256(content.encode("utf-8")).hexdigest()
        title = next((line.lstrip("# ").strip() for line in content.splitlines() if line.strip()), source_name)
        document = Document(document_id, version, title, source_name, content, content_type, tenant_id)
        chunks = self.chunker.split(document)
        if not chunks:
            raise ValueError("document contains no indexable text")
        self.vector_index.upsert(chunks, self.embeddings.embed([chunk.text for chunk in chunks]))
        self.vector_index.delete_document(document_id, tenant_id=tenant_id, keep_version=version)
        self._chunks = [
            chunk for chunk in self._chunks
            if not (chunk.tenant_id == tenant_id and chunk.document_id == document_id)
        ]
        self._chunks.extend(chunks)
        self._lexical = BM25Retriever(self._chunks)
        return {"document_id": document_id, "version": version, "chunk_count": len(chunks), "tenant_id": tenant_id}

    def retrieve(
        self, *, query: str, tenant_id: str, limit: int = 5, context_tokens: int = 1800
    ) -> tuple[list[RankedChunk], str, int]:
        from app.retrieval.context import ContextBuilder

        query_vector = self.embeddings.embed([query])[0]
        hybrid = HybridRetriever(self.vector_index, self._lexical)
        candidates = hybrid.search(query, query_vector, tenant_id=tenant_id, limit=max(limit, limit * 3))
        ranked = self.reranker.rerank(query, candidates, limit=max(limit, limit * 3))
        context = ContextBuilder(max_tokens=context_tokens).build(ranked)
        return [item for item in ranked if item.chunk in context.chunks][:limit], context.text, context.estimated_tokens

