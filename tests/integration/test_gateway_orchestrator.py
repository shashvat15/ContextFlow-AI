from __future__ import annotations

from collections import deque

import pytest
from fastapi.testclient import TestClient

from app.gateway.client import GatewayResponse
from app.gateway.orchestrator import (
    GatewayBudgetExceeded,
    GatewayOrchestrator,
    GatewayProvidersUnavailable,
    GatewayRateLimited,
    ProviderError,
)
from app.gateway.providers import OpenAICompatibleProvider
from app.gateway.server import create_gateway_app


class FakeProvider:
    def __init__(self, name: str, outcomes: list[GatewayResponse | Exception]):
        self.name = name
        self.outcomes = deque(outcomes)
        self.calls = 0

    def complete(self, *, model, messages, max_tokens):
        self.calls += 1
        outcome = self.outcomes.popleft()
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def reply(provider: str, cost: float = 0.01) -> GatewayResponse:
    return GatewayResponse("ok", provider, "test-model", 10, 5, cost, 1.0)


def test_gateway_retries_primary_then_falls_back_and_tracks_metrics() -> None:
    primary = FakeProvider("primary", [ProviderError("temporary"), ProviderError("offline")])
    secondary = FakeProvider("secondary", [reply("secondary")])
    gateway = GatewayOrchestrator(
        [primary, secondary], max_retries=1, breaker_threshold=3, team_budget_usd=0.1
    )
    result = gateway.complete(
        team_id="team-a", model="test-model", messages=[{"role": "user", "content": "hello"}], max_tokens=20
    )
    metrics = gateway.snapshot()
    assert result.provider == "secondary"
    assert primary.calls == 2
    assert secondary.calls == 1
    assert metrics["fallbacks"] == 1
    assert metrics["provider_failures"] == {"primary": 2}
    assert metrics["spend_usd_by_team"]["team-a"] == 0.01


def test_gateway_enforces_team_rate_and_budget() -> None:
    provider = FakeProvider("primary", [reply("primary"), reply("primary")])
    rate_limited_gateway = GatewayOrchestrator([provider], bucket_capacity=1, refill_per_second=0.001)
    rate_limited_gateway.complete(team_id="team-a", model="m", messages=[], max_tokens=1)
    with pytest.raises(GatewayRateLimited):
        rate_limited_gateway.complete(team_id="team-a", model="m", messages=[], max_tokens=1)

    budget_provider = FakeProvider("budget-provider", [reply("budget-provider"), reply("budget-provider")])
    budget_limited_gateway = GatewayOrchestrator(
        [budget_provider], team_budget_usd=0.015, bucket_capacity=3
    )
    budget_limited_gateway.complete(team_id="team-a", model="m", messages=[], max_tokens=1)
    with pytest.raises(GatewayBudgetExceeded):
        budget_limited_gateway.complete(team_id="team-a", model="m", messages=[], max_tokens=1)


def test_gateway_endpoint_requires_team_and_returns_openai_shape() -> None:
    provider = FakeProvider("primary", [reply("primary")])
    client = TestClient(create_gateway_app(GatewayOrchestrator([provider])))
    payload = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 20,
    }
    assert client.post("/v1/chat/completions", json=payload).status_code == 400
    response = client.post(
        "/v1/chat/completions", json=payload, headers={"x-contextflow-team-id": "team-a"}
    )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "ok"
    assert response.json()["provider"] == "primary"
    assert client.get("/metrics").json()["requests"] == 1


def test_gateway_reports_unavailable_when_all_providers_fail() -> None:
    provider = FakeProvider("primary", [ProviderError("offline")])
    gateway = GatewayOrchestrator([provider], max_retries=0)
    with pytest.raises(GatewayProvidersUnavailable):
        gateway.complete(team_id="team-a", model="m", messages=[], max_tokens=1)
    assert gateway.snapshot()["errors"] == 1


def test_gateway_open_circuit_skips_provider_until_cooldown() -> None:
    provider = FakeProvider("primary", [ProviderError("one"), ProviderError("two")])
    gateway = GatewayOrchestrator([provider], max_retries=1, breaker_threshold=2)
    for _ in range(2):
        with pytest.raises(GatewayProvidersUnavailable):
            gateway.complete(team_id="team-a", model="m", messages=[], max_tokens=1)
    assert provider.calls == 2
    assert gateway.snapshot()["provider_failures"] == {"primary": 2}


def test_openai_compatible_adapter_parses_usage_and_accepts_v1_base(monkeypatch) -> None:
    calls = {}

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "model": "actual-model",
                "choices": [{"message": {"content": "answer"}}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 3},
            }

    def fake_post(url, **kwargs):
        calls["url"] = url
        calls.update(kwargs)
        return Response()

    monkeypatch.setattr("app.gateway.providers.httpx.post", fake_post)
    provider = OpenAICompatibleProvider(
        name="ollama", base_url="http://localhost:11434/v1", api_key="test-key"
    )
    result = provider.complete(model="qwen", messages=[{"role": "user", "content": "hi"}], max_tokens=10)
    assert calls["url"] == "http://localhost:11434/v1/chat/completions"
    assert calls["headers"] == {"Authorization": "Bearer test-key"}
    assert result.text == "answer"
    assert result.provider == "ollama"
    assert result.input_tokens == 8
    assert result.output_tokens == 3
