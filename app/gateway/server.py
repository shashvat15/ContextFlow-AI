from __future__ import annotations

import os
import secrets
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field

from app.gateway.orchestrator import (
    GatewayBudgetExceeded,
    GatewayCostUnavailable,
    GatewayOrchestrator,
    GatewayProvidersUnavailable,
    GatewayRateLimited,
    GatewayRateLimiterUnavailable,
)
from app.gateway.policies import (
    LocalTokenBucketLimiter,
    ModelRouter,
    RedisTokenBucketLimiter,
    SqliteSpendLedger,
)
from app.gateway.prometheus import render_prometheus_metrics
from app.gateway.providers import configured_providers
from app.telemetry import configure_tracing


class CompletionRequest(BaseModel):
    model: str = Field(default="auto", min_length=1, max_length=256)
    complexity: Literal["simple", "complex"] | None = None
    messages: list[dict[str, str]] = Field(min_length=1, max_length=64)
    max_tokens: int = Field(default=700, ge=1, le=16_000)


def create_gateway_app(
    orchestrator: GatewayOrchestrator | None = None,
    model_router: ModelRouter | None = None,
) -> FastAPI:
    gateway = orchestrator
    router = model_router
    if gateway is None:
        providers = configured_providers()
        capacity = int(os.getenv("GATEWAY_TOKEN_BUCKET_CAPACITY", "30000"))
        refill = float(os.getenv("GATEWAY_TOKEN_REFILL_PER_SECOND", "500"))
        redis_url = os.getenv("REDIS_URL", "").strip()
        if redis_url:
            try:
                import redis
            except ImportError as exc:
                raise RuntimeError("install the gateway extra to use Redis rate limits") from exc
            rate_limiter = RedisTokenBucketLimiter(
                redis.Redis.from_url(redis_url), capacity=capacity, refill_per_second=refill
            )
        else:
            rate_limiter = LocalTokenBucketLimiter(capacity=capacity, refill_per_second=refill)
        gateway = (
            GatewayOrchestrator(
                providers,
                team_budget_usd=float(os.getenv("TEAM_BUDGET_USD", "1.0")),
                user_budget_usd=float(os.getenv("USER_BUDGET_USD", "0.25")),
                bucket_capacity=capacity,
                refill_per_second=refill,
                token_limiter=rate_limiter,
                spend_ledger=SqliteSpendLedger(
                    os.getenv("GATEWAY_SPEND_DB", ".data/gateway_spend.sqlite3")
                ),
            )
            if providers
            else None
        )
    if router is None:
        router = ModelRouter(simple_model="simple", complex_model="complex")
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        yield
        active_gateway = getattr(application.state, "gateway", None)
        redis_client = getattr(getattr(active_gateway, "token_limiter", None), "redis", None)
        if redis_client is not None and hasattr(redis_client, "close"):
            redis_client.close()
        application.state.telemetry.shutdown()

    application = FastAPI(
        title="ContextFlow LLM Gateway", version="0.3.0", lifespan=lifespan
    )
    application.state.gateway = gateway
    application.state.telemetry = configure_tracing(os.getenv("OTEL_SERVICE_NAME", "contextflow-gateway"))

    @application.middleware("http")
    async def trace_gateway_request(request, call_next):
        route = "/v1/chat/completions" if request.url.path == "/v1/chat/completions" else "other"
        with application.state.telemetry.span(
            "http.server.request",
            {"http.request.method": request.method, "http.route": route},
            application.state.telemetry.extract(request.headers),
        ) as span:
            response = await call_next(request)
            if span is not None:
                span.set_attribute("http.response.status_code", response.status_code)
        return response

    @application.get("/health")
    def health() -> dict:
        limiter_mode = (
            "redis"
            if gateway is not None and isinstance(gateway.token_limiter, RedisTokenBucketLimiter)
            else "local"
        )
        return {
            "status": "ok",
            "configured": gateway is not None,
            "rate_limiter": limiter_mode,
            "spend_ledger": type(gateway.spend_ledger).__name__ if gateway is not None else None,
            "tracing_enabled": application.state.telemetry.enabled,
        }

    @application.post("/v1/chat/completions")
    def complete(
        request: CompletionRequest,
        team_id: str | None = Header(default=None, alias="x-contextflow-team-id"),
        user_id: str | None = Header(default=None, alias="x-contextflow-user-id"),
        authorization: str | None = Header(default=None),
    ) -> dict:
        expected_key = os.getenv("GATEWAY_SERVER_API_KEY", "")
        if expected_key:
            supplied_key = authorization.removeprefix("Bearer ") if authorization else ""
            if not secrets.compare_digest(supplied_key, expected_key):
                raise HTTPException(status_code=401, detail="invalid gateway credentials")
        if gateway is None:
            raise HTTPException(status_code=503, detail="no gateway providers are configured")
        if not team_id:
            raise HTTPException(status_code=400, detail="x-contextflow-team-id header is required")
        try:
            route = router.route(
                messages=request.messages,
                max_tokens=request.max_tokens,
                requested=request.model,
                complexity=request.complexity,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            result = gateway.complete(
                team_id=team_id,
                user_id=user_id,
                model=route.model,
                messages=request.messages,
                max_tokens=request.max_tokens,
            )
        except GatewayRateLimited as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except GatewayRateLimiterUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except GatewayBudgetExceeded as exc:
            raise HTTPException(status_code=402, detail=str(exc)) from exc
        except GatewayProvidersUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except GatewayCostUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "id": "contextflow-completion",
            "object": "chat.completion",
            "model": result.model,
            "routing": {"complexity": route.complexity, "model": result.model},
            "provider": result.provider,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": result.text}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": result.input_tokens,
                "completion_tokens": result.output_tokens,
                "total_tokens": result.input_tokens + result.output_tokens,
            },
            "cost": result.cost_usd,
        }

    @application.get("/metrics")
    def metrics() -> dict:
        return gateway.snapshot() if gateway is not None else {"configured": False}

    @application.get("/metrics/prometheus", include_in_schema=False)
    def prometheus_metrics() -> Response:
        snapshot = gateway.snapshot() if gateway is not None else {}
        return Response(
            render_prometheus_metrics(snapshot),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @application.get("/routing")
    def routing_policy() -> dict:
        return {
            "simple_model_route": router.simple_model,
            "complex_model_route": router.complex_model,
            "policy": "explicit complexity or markers, input length, and output budget",
        }

    return application


app = create_gateway_app()
