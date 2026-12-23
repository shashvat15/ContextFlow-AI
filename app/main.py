from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.core import create_knowledge_service
from app.gateway import GatewayClient, GatewayUnavailable, create_gateway_client
from app.generation import GroundedAnswerService, UngroundedAnswer
from app.observability import HttpMetrics
from app.retrieval import KnowledgeService
from app.telemetry import configure_tracing

try:
    from app.agents.supervisor import ConversationOwnershipError
except ImportError:
    class ConversationOwnershipError(PermissionError):
        pass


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


class AgentChatRequest(BaseModel):
    tenant_id: str = Field(min_length=1, max_length=128)
    thread_id: str = Field(min_length=1, max_length=128)
    question: str = Field(min_length=1, max_length=10_000)


class AgentApprovalRequest(BaseModel):
    tenant_id: str = Field(min_length=1, max_length=128)
    thread_id: str = Field(min_length=1, max_length=128)
    approved: bool


class AskRequest(BaseModel):
    tenant_id: str = Field(min_length=1, max_length=128)
    question: str = Field(min_length=1, max_length=10_000)
    limit: int = Field(default=5, ge=1, le=20)
    context_tokens: int = Field(default=1800, ge=1, le=20_000)


def create_app(
    knowledge: KnowledgeService | None = None,
    gateway: GatewayClient | None = None,
    agent_runtime: object | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        yield
        runtime = getattr(application.state, "agent_runtime", None)
        if runtime is not None and hasattr(runtime, "close"):
            runtime.close()
        application.state.telemetry.shutdown()

    application = FastAPI(title="ContextFlow AI", version="0.1.0", lifespan=lifespan)
    origins = [
        value.strip()
        for value in os.getenv(
            "FRONTEND_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",")
        if value.strip()
    ]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "x-contextflow-user-id"],
    )
    application.state.http_metrics = HttpMetrics()
    application.state.telemetry = configure_tracing(os.getenv("OTEL_SERVICE_NAME", "contextflow-api"))

    @application.middleware("http")
    async def observe_http(request: Request, call_next):
        started = time.perf_counter()
        try:
            route = request.url.path if request.url.path in {"/health", "/documents", "/retrieve", "/ask", "/agent/chat", "/agent/approval", "/metrics"} else "other"
            with application.state.telemetry.span(
                "http.server.request",
                {"http.request.method": request.method, "http.route": route},
                application.state.telemetry.extract(request.headers),
            ) as span:
                response = await call_next(request)
                if span is not None:
                    span.set_attribute("http.response.status_code", response.status_code)
        except Exception:
            application.state.http_metrics.observe(
                request.method, request.url.path, 500, (time.perf_counter() - started) * 1000
            )
            raise
        if request.url.path != "/metrics":
            application.state.http_metrics.observe(
                request.method,
                request.url.path,
                response.status_code,
                (time.perf_counter() - started) * 1000,
            )
        return response
    application.state.knowledge = knowledge if knowledge is not None else create_knowledge_service()
    application.state.gateway = gateway if gateway is not None else create_gateway_client(application.state.telemetry)
    application.state.answers = GroundedAnswerService(
        application.state.knowledge,
        application.state.gateway,
        model=os.getenv("GATEWAY_MODEL", "auto"),
        telemetry=application.state.telemetry,
    )
    if agent_runtime is not None:
        application.state.agent_runtime = agent_runtime
    else:
        try:
            from app.agents.runtime import PersistentAgentRuntime

            application.state.agent_runtime = PersistentAgentRuntime.with_sqlite(
                application.state.answers, os.getenv("AGENT_CHECKPOINT_DB", ".data/agent_checkpoints.sqlite3")
            )
        except (ImportError, RuntimeError):
            application.state.agent_runtime = None
    backend_name = type(application.state.knowledge.vector_index).__name__

    @application.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "retrieval_backend": backend_name,
            "tracing_enabled": application.state.telemetry.enabled,
        }

    @application.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> Response:
        return Response(
            application.state.http_metrics.render(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @application.get("/evaluation-summary")
    def evaluation_summary() -> dict:
        report_path = Path(__file__).resolve().parents[1] / "data" / "evals" / "dashboard_summary.json"
        return json.loads(report_path.read_text(encoding="utf-8"))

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
            with application.state.telemetry.span(
                "rag.retrieve", {"retrieval.limit": request.limit}
            ) as span:
                results, context, estimated_tokens = application.state.knowledge.retrieve(
                    query=request.query,
                    tenant_id=request.tenant_id,
                    limit=request.limit,
                    context_tokens=request.context_tokens,
                )
                if span is not None:
                    span.set_attribute("retrieval.result_count", len(results))
                    span.set_attribute("retrieval.context_tokens", estimated_tokens)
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

    @application.post("/ask")
    def ask(
        request: AskRequest,
        user_id: str | None = Header(default=None, alias="x-contextflow-user-id"),
    ) -> dict:
        try:
            answer = application.state.answers.answer(
                question=request.question,
                team_id=request.tenant_id,
                user_id=user_id,
                limit=request.limit,
                context_tokens=request.context_tokens,
            )
        except (GatewayUnavailable, UngroundedAnswer) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "answer": answer.answer,
            "sources": [
                {
                    "chunk_id": source.chunk_id,
                    "document_id": source.document_id,
                    "document_version": source.document_version,
                    "source_name": source.source_name,
                    "section": source.section,
                    "start_char": source.start_char,
                    "end_char": source.end_char,
                    "text": source.text,
                }
                for source in answer.sources
            ],
            "provider": answer.provider,
            "model": answer.model,
            "usage": {
                "input_tokens": answer.input_tokens,
                "output_tokens": answer.output_tokens,
                "cost_usd": answer.cost_usd,
                "latency_ms": answer.latency_ms,
            },
            "abstained": answer.abstained,
        }

    @application.post("/agent/chat")
    def agent_chat(
        request: AgentChatRequest,
        user_id: str | None = Header(default=None, alias="x-contextflow-user-id"),
    ) -> dict:
        runtime = application.state.agent_runtime
        if runtime is None:
            raise HTTPException(
                status_code=503,
                detail="install the agents extra to enable persistent agent conversations",
            )
        try:
            with application.state.telemetry.span("agent.invoke") as span:
                state = runtime.invoke(
                    question=request.question,
                    team_id=request.tenant_id,
                    thread_id=request.thread_id,
                    user_id=user_id,
                )
                if span is not None:
                    span.set_attribute("agent.route", str(state.get("route", "unknown")))
        except ConversationOwnershipError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        application.state.http_metrics.observe_agent_route(str(state.get("route", "unknown")))
        return {
            "thread_id": request.thread_id,
            "route": state.get("route"),
            "answer": state.get("answer"),
            "sources": state.get("sources", []),
            "tool_result": state.get("tool_result"),
            "requires_approval": state.get("requires_approval", False),
            "approval_action": state.get("approval_action"),
            "pending_approval": [item.value for item in state.get("__interrupt__", ())],
            "history": state.get("history", []),
            "audit_events": state.get("audit_events", []),
        }

    @application.post("/agent/approval")
    def agent_approval(
        request: AgentApprovalRequest,
        user_id: str | None = Header(default=None, alias="x-contextflow-user-id"),
    ) -> dict:
        runtime = application.state.agent_runtime
        if runtime is None:
            raise HTTPException(
                status_code=503,
                detail="install the agents extra to enable persistent agent conversations",
            )
        try:
            state = runtime.approve(
                approved=request.approved,
                team_id=request.tenant_id,
                thread_id=request.thread_id,
                user_id=user_id,
            )
        except ConversationOwnershipError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {
            "thread_id": request.thread_id,
            "approval_status": state.get("approval_status"),
            "answer": state.get("answer"),
            "requires_approval": state.get("requires_approval", False),
            "history": state.get("history", []),
            "audit_events": state.get("audit_events", []),
        }

    return application


app = create_app()
