from __future__ import annotations

import os

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from app.gateway.orchestrator import (
    GatewayBudgetExceeded,
    GatewayOrchestrator,
    GatewayProvidersUnavailable,
    GatewayRateLimited,
)
from app.gateway.providers import configured_compatible_providers


class CompletionRequest(BaseModel):
    model: str = Field(min_length=1, max_length=256)
    messages: list[dict[str, str]] = Field(min_length=1, max_length=64)
    max_tokens: int = Field(default=700, ge=1, le=16_000)


def create_gateway_app(orchestrator: GatewayOrchestrator | None = None) -> FastAPI:
    gateway = orchestrator
    if gateway is None:
        providers = configured_compatible_providers()
        gateway = (
            GatewayOrchestrator(
                providers,
                team_budget_usd=float(os.getenv("TEAM_BUDGET_USD", "1.0")),
                bucket_capacity=float(os.getenv("TEAM_BUCKET_CAPACITY", "10")),
                refill_per_second=float(os.getenv("TEAM_RATE_PER_SECOND", "1")),
            )
            if providers
            else None
        )
    application = FastAPI(title="ContextFlow LLM Gateway", version="0.2.0")

    @application.get("/health")
    def health() -> dict:
        return {"status": "ok", "configured": gateway is not None}

    @application.post("/v1/chat/completions")
    def complete(
        request: CompletionRequest,
        team_id: str | None = Header(default=None, alias="x-contextflow-team-id"),
    ) -> dict:
        if gateway is None:
            raise HTTPException(status_code=503, detail="no gateway providers are configured")
        if not team_id:
            raise HTTPException(status_code=400, detail="x-contextflow-team-id header is required")
        try:
            result = gateway.complete(
                team_id=team_id,
                model=request.model,
                messages=request.messages,
                max_tokens=request.max_tokens,
            )
        except GatewayRateLimited as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except GatewayBudgetExceeded as exc:
            raise HTTPException(status_code=402, detail=str(exc)) from exc
        except GatewayProvidersUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "id": "contextflow-completion",
            "object": "chat.completion",
            "model": result.model,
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

    return application


app = create_gateway_app()
