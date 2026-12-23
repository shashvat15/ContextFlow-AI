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
from app.gateway.policies import (
    ModelRouter,
    RateLimiterUnavailable,
    RedisTokenBucketLimiter,
    SpendLimitExceeded,
    SqliteSpendLedger,
)
from app.gateway.providers import (
    AnthropicNativeProvider,
    OpenAICompatibleProvider,
    configured_providers,
)
from app.gateway.server import create_gateway_app


class FakeProvider:
    def __init__(self, name: str, outcomes: list[GatewayResponse | Exception]):
        self.name = name
        self.outcomes = deque(outcomes)
        self.calls = 0
        self.models: list[str] = []

    def complete(self, *, model, messages, max_tokens):
        self.calls += 1
        self.models.append(model)
        outcome = self.outcomes.popleft()
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def reply(provider: str, cost: float = 0.01) -> GatewayResponse:
    return GatewayResponse("ok", provider, "test-model", 10, 5, cost, 1.0)


def test_gateway_retries_primary_then_falls_back_and_tracks_metrics(monkeypatch) -> None:
    delays = []
    monkeypatch.setattr("app.gateway.orchestrator.time.sleep", delays.append)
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
    assert delays == [0.1]


def test_gateway_enforces_team_rate_and_budget() -> None:
    provider = FakeProvider("primary", [reply("primary"), reply("primary")])
    rate_limited_gateway = GatewayOrchestrator([provider], bucket_capacity=2, refill_per_second=0.001)
    rate_limited_gateway.complete(team_id="team-a", model="m", messages=[], max_tokens=1)
    with pytest.raises(GatewayRateLimited):
        rate_limited_gateway.complete(team_id="team-a", model="m", messages=[], max_tokens=1)

    budget_provider = FakeProvider("budget-provider", [reply("budget-provider"), reply("budget-provider")])
    budget_limited_gateway = GatewayOrchestrator(
        [budget_provider], team_budget_usd=0.015, bucket_capacity=4
    )
    budget_limited_gateway.complete(team_id="team-a", model="m", messages=[], max_tokens=1)
    with pytest.raises(GatewayBudgetExceeded):
        budget_limited_gateway.complete(team_id="team-a", model="m", messages=[], max_tokens=1)


def test_gateway_endpoint_requires_team_and_returns_openai_shape() -> None:
    provider = FakeProvider("primary", [reply("primary")])
    client = TestClient(create_gateway_app(GatewayOrchestrator([provider])))
    payload = {
        "model": "simple",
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
    prometheus = client.get("/metrics/prometheus")
    assert prometheus.status_code == 200
    assert 'contextflow_gateway_requests_total 1' in prometheus.text
    assert 'contextflow_gateway_tokens_total{direction="input"} 10' in prometheus.text
    assert 'contextflow_gateway_model_requests_total{provider="primary",model="test-model"} 1' in prometheus.text
    assert 'contextflow_gateway_team_spend_usd_total{team="team-a"} 0.01' in prometheus.text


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
    assert gateway.snapshot()["circuit_state_by_provider"]["primary"] == "open"


def test_gateway_retry_delays_grow_exponentially(monkeypatch) -> None:
    delays = []
    monkeypatch.setattr("app.gateway.orchestrator.time.sleep", delays.append)
    provider = FakeProvider(
        "primary", [ProviderError("one"), ProviderError("two"), ProviderError("three")]
    )
    gateway = GatewayOrchestrator([provider], max_retries=2, breaker_threshold=5)
    with pytest.raises(GatewayProvidersUnavailable):
        gateway.complete(team_id="team-a", model="m", messages=[], max_tokens=1)
    assert delays == [0.1, 0.2]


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


def test_anthropic_native_adapter_maps_messages_and_calculates_cost(monkeypatch) -> None:
    calls = {}

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "model": "claude-fast-v2",
                "content": [{"type": "text", "text": "answer"}],
                "usage": {"input_tokens": 10, "output_tokens": 4},
            }

    def fake_post(url, **kwargs):
        calls["url"] = url
        calls.update(kwargs)
        return Response()

    monkeypatch.setattr("app.gateway.providers.httpx.post", fake_post)
    provider = AnthropicNativeProvider(
        name="claude",
        api_key="secret",
        model_map={"simple": "claude-fast-v2"},
        input_cost_per_million=2,
        output_cost_per_million=8,
    )
    result = provider.complete(
        model="simple",
        messages=[
            {"role": "system", "content": "follow policy"},
            {"role": "user", "content": "hello"},
        ],
        max_tokens=20,
    )
    assert calls["url"] == "https://api.anthropic.com/v1/messages"
    assert calls["headers"]["x-api-key"] == "secret"
    assert calls["headers"]["anthropic-version"] == "2023-06-01"
    assert calls["json"]["system"] == "follow policy"
    assert calls["json"]["model"] == "claude-fast-v2"
    assert result.cost_usd == pytest.approx(0.000052)


def test_provider_factory_supports_mixed_provider_fallbacks(monkeypatch) -> None:
    values = {
        "GATEWAY_PRIMARY_PROVIDER": "openai_compatible",
        "GATEWAY_PRIMARY_URL": "http://openai.test/v1",
        "GATEWAY_PRIMARY_NAME": "openai",
        "GATEWAY_PRIMARY_SIMPLE_MODEL": "gpt-small",
        "GATEWAY_PRIMARY_COMPLEX_MODEL": "gpt-large",
        "GATEWAY_PRIMARY_SIMPLE_INPUT_COST_PER_MILLION": "1",
        "GATEWAY_PRIMARY_SIMPLE_OUTPUT_COST_PER_MILLION": "2",
        "GATEWAY_PRIMARY_COMPLEX_INPUT_COST_PER_MILLION": "3",
        "GATEWAY_PRIMARY_COMPLEX_OUTPUT_COST_PER_MILLION": "4",
        "GATEWAY_SECONDARY_PROVIDER": "anthropic",
        "GATEWAY_SECONDARY_API_KEY": "test-secret",
        "GATEWAY_SECONDARY_NAME": "claude",
        "GATEWAY_SECONDARY_SIMPLE_MODEL": "claude-small",
        "GATEWAY_SECONDARY_COMPLEX_MODEL": "claude-large",
        "GATEWAY_SECONDARY_SIMPLE_INPUT_COST_PER_MILLION": "5",
        "GATEWAY_SECONDARY_SIMPLE_OUTPUT_COST_PER_MILLION": "6",
        "GATEWAY_SECONDARY_COMPLEX_INPUT_COST_PER_MILLION": "7",
        "GATEWAY_SECONDARY_COMPLEX_OUTPUT_COST_PER_MILLION": "8",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    providers = configured_providers()
    assert isinstance(providers[0], OpenAICompatibleProvider)
    assert isinstance(providers[1], AnthropicNativeProvider)
    assert providers[0].model_map == {"simple": "gpt-small", "complex": "gpt-large"}
    assert providers[1].model_costs["complex"] == (7, 8)


def test_model_router_uses_simple_complex_hints_and_markers() -> None:
    router = ModelRouter(simple_model="simple", complex_model="complex")
    short = router.route(messages=[{"role": "user", "content": "hello"}], max_tokens=100)
    marker = router.route(messages=[{"role": "user", "content": "Analyze this plan"}], max_tokens=100)
    explicit = router.route(
        messages=[{"role": "user", "content": "hello"}], max_tokens=100, complexity="complex"
    )
    assert short.model == "simple"
    assert marker.model == "complex"
    assert explicit.complexity == "complex"


def test_redis_limiter_uses_one_atomic_team_and_user_script() -> None:
    class FakeRedis:
        def __init__(self):
            self.call = None

        def eval(self, script, keys, *args):
            self.call = (script, keys, args)
            return 1

    client = FakeRedis()
    limiter = RedisTokenBucketLimiter(client, capacity=100, refill_per_second=10)
    assert limiter.consume(team_id="team-a", user_id="user-9", tokens=35)
    script, key_count, args = client.call
    assert "redis.call('HMGET'" in script
    assert key_count == 2
    assert args[0:2] == ("contextflow:rate:team:team-a", "contextflow:rate:user:team-a:user-9")
    assert args[3] == 35


def test_redis_limiter_fails_closed_if_redis_is_unavailable() -> None:
    class BrokenRedis:
        def eval(self, *args):
            raise ConnectionError("offline")

    limiter = RedisTokenBucketLimiter(BrokenRedis(), capacity=100, refill_per_second=10)
    with pytest.raises(RateLimiterUnavailable, match="Redis token limiter could not be reached"):
        limiter.consume(team_id="team-a", user_id="user-a", tokens=20)


def test_sqlite_spend_ledger_persists_and_checks_user_and_team_caps(tmp_path) -> None:
    database = tmp_path / "spend.sqlite"
    ledger = SqliteSpendLedger(database)
    reservation_id = ledger.reserve(
        team_id="team-a", user_id="user-a", estimated_cost_usd=0.45,
        team_limit=1.0, user_limit=0.5,
    )
    ledger.charge(
        team_id="team-a", user_id="user-a", cost_usd=0.4,
        team_limit=1.0, user_limit=0.5, provider="p", model="m", reservation_id=reservation_id,
    )
    reopened = SqliteSpendLedger(database)
    assert reopened.snapshot()["spend_usd_by_team"]["team-a"] == pytest.approx(0.4)
    with pytest.raises(SpendLimitExceeded):
        reopened.reserve(
            team_id="team-a", user_id="user-a", team_limit=1.0,
            user_limit=0.5, estimated_cost_usd=0.2,
        )
    user_reservation = reopened.reserve(
        team_id="team-a", user_id="user-b", team_limit=1.0,
        user_limit=0.5, estimated_cost_usd=0.5,
    )
    reopened.release(user_reservation)
    pending = reopened.reserve(
        team_id="team-b", user_id="user-a", team_limit=1.0,
        user_limit=1.0, estimated_cost_usd=0.6,
    )
    with pytest.raises(SpendLimitExceeded, match="team spend budget"):
        reopened.reserve(
            team_id="team-b", user_id="user-b", team_limit=1.0,
            user_limit=1.0, estimated_cost_usd=0.6,
        )
    reopened.release(pending)


def test_gateway_preflights_maximum_estimated_cost() -> None:
    class PricedProvider(FakeProvider):
        def estimate_cost(self, *, model, messages, max_tokens):
            return 0.02

    provider = PricedProvider("priced", [reply("priced")])
    gateway = GatewayOrchestrator([provider], team_budget_usd=0.01, bucket_capacity=100)
    with pytest.raises(GatewayBudgetExceeded):
        gateway.complete(team_id="team-a", model="m", messages=[], max_tokens=1)
    assert provider.calls == 0


def test_server_routes_automatic_models_by_request_complexity() -> None:
    provider = FakeProvider("primary", [reply("primary"), reply("primary")])
    gateway = GatewayOrchestrator([provider], bucket_capacity=1000)
    client = TestClient(
        create_gateway_app(gateway, ModelRouter(simple_model="simple", complex_model="complex"))
    )
    simple_response = client.post(
        "/v1/chat/completions",
        headers={"x-contextflow-team-id": "team-a", "x-contextflow-user-id": "user-a"},
        json={"messages": [{"role": "user", "content": "hello"}], "max_tokens": 10},
    )
    complex_response = client.post(
        "/v1/chat/completions",
        headers={"x-contextflow-team-id": "team-a", "x-contextflow-user-id": "user-a"},
        json={"messages": [{"role": "user", "content": "Analyze the trade-offs"}], "max_tokens": 10},
    )
    assert simple_response.json()["routing"]["complexity"] == "simple"
    assert complex_response.json()["routing"]["complexity"] == "complex"
    assert provider.models == ["simple", "complex"]


def test_server_requires_configured_gateway_key(monkeypatch) -> None:
    monkeypatch.setenv("GATEWAY_SERVER_API_KEY", "only-for-this-test")
    provider = FakeProvider("primary", [reply("primary")])
    client = TestClient(create_gateway_app(GatewayOrchestrator([provider])))
    headers = {"x-contextflow-team-id": "team-a", "x-contextflow-user-id": "user-a"}
    payload = {"model": "simple", "messages": [{"role": "user", "content": "hi"}]}
    assert client.post("/v1/chat/completions", headers=headers, json=payload).status_code == 401
    headers["Authorization"] = "Bearer only-for-this-test"
    assert client.post("/v1/chat/completions", headers=headers, json=payload).status_code == 200
