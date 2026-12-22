from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.retrieval import HashingEmbeddings, InMemoryVectorIndex, KnowledgeService


class IngestRequest(BaseModel):
    document_id: str = Field(min_length=1, max_length=128)
    tenant_id: str = Field(min_length=1, max_length=128)
    source_name: str = Field(min_length=1, max_length=256)
    content: str = Field(min_length=1, max_length=2_000_000)


class RetrieveRequest(BaseModel):
    tenant_id: str = Field(min_length=1, max_length=128)
    query: str = Field(min_length=1, max_length=10_000)
    limit: int = Field(default=5, ge=1, le=50)
    context_tokens: int = Field(default=1800, ge=1, le=20_000)


def create_app(knowledge: KnowledgeService | None = None) -> FastAPI:
    application = FastAPI(title="ContextFlow AI", version="0.1.0")
    application.state.knowledge = knowledge or KnowledgeService(HashingEmbeddings(), InMemoryVectorIndex())
    backend_name = type(application.state.knowledge.vector_index).__name__

    @application.get("/health")
    def health() -> dict:
        return {"status": "ok", "retrieval_backend": backend_name}

    @application.post("/documents")
    def ingest(request: IngestRequest) -> dict:
        try:
            return application.state.knowledge.ingest_text(
                content=request.content,
                source_name=request.source_name,
                tenant_id=request.tenant_id,
                document_id=request.document_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @application.post("/retrieve")
    def retrieve(request: RetrieveRequest) -> dict:
        try:
            results, context, estimated_tokens = application.state.knowledge.retrieve(
                query=request.query,
                tenant_id=request.tenant_id,
                limit=request.limit,
                context_tokens=request.context_tokens,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "results": [
                {
                    "chunk_id": item.chunk.chunk_id,
                    "document_id": item.chunk.document_id,
                    "document_version": item.chunk.document_version,
                    "source_name": item.chunk.source_name,
                    "section": item.chunk.section,
                    "start_char": item.chunk.start_char,
                    "end_char": item.chunk.end_char,
                    "text": item.chunk.text,
                    "score": item.score,
                    "dense_rank": item.dense_rank,
                    "lexical_rank": item.lexical_rank,
                }
                for item in results
            ],
            "context": context,
            "estimated_context_tokens": estimated_tokens,
        }

    return application


app = create_app()


