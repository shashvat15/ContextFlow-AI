from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from threading import Lock
from typing import Protocol

from app.gateway.client import GatewayResponse


class Provider(Protocol):
    name: str

    def complete(
        self, *, model: str, messages: Sequence[dict[str, str]], max_tokens: int
    ) -> GatewayResponse: ...


class GatewayRateLimited(RuntimeError):
    pass


class GatewayBudgetExceeded(RuntimeError):
    pass


class GatewayProvidersUnavailable(RuntimeError):
    pass


class ProviderError(RuntimeError):
    pass


@dataclass(slots=True)
class _Bucket:
    tokens: float
    updated_at: float


@dataclass(slots=True)
class _Circuit:
    failures: int = 0
    opened_at: float | None = None


class GatewayOrchestrator:
    """Single-process gateway policies with explicit provider fallback and accounting."""

    def __init__(
        self,
        providers: Sequence[Provider],
        *,
        team_budget_usd: float = 1.0,
        bucket_capacity: float = 10,
        refill_per_second: float = 1,
        max_retries: int = 1,
        breaker_threshold: int = 3,
        breaker_cooldown_seconds: float = 30,
    ):
        if not providers:
            raise ValueError("at least one gateway provider is required")
        if len({provider.name for provider in providers}) != len(providers):
            raise ValueError("gateway provider names must be unique")
        if team_budget_usd <= 0 or bucket_capacity < 1 or refill_per_second <= 0:
            raise ValueError("gateway budgets and rate limits must be positive")
        if max_retries < 0 or breaker_threshold < 1 or breaker_cooldown_seconds <= 0:
            raise ValueError("retry and circuit breaker settings are invalid")
        self.providers = tuple(providers)
        self.team_budget_usd = team_budget_usd
        self.bucket_capacity = bucket_capacity
        self.refill_per_second = refill_per_second
        self.max_retries = max_retries
        self.breaker_threshold = breaker_threshold
        self.breaker_cooldown_seconds = breaker_cooldown_seconds
        self._buckets: dict[str, _Bucket] = {}
        self._spent: defaultdict[str, float] = defaultdict(float)
        self._circuits = {provider.name: _Circuit() for provider in self.providers}
        self._lock = Lock()
        self._metrics = {
            "requests": 0,
            "errors": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "latency_ms": [],
            "provider_success": defaultdict(int),
            "provider_failures": defaultdict(int),
            "fallbacks": 0,
        }

    def _consume_request(self, team_id: str) -> None:
        now = time.monotonic()
        with self._lock:
            bucket = self._buckets.setdefault(team_id, _Bucket(self.bucket_capacity, now))
            bucket.tokens = min(
                self.bucket_capacity,
                bucket.tokens + max(0.0, now - bucket.updated_at) * self.refill_per_second,
            )
            bucket.updated_at = now
            if bucket.tokens < 1:
                raise GatewayRateLimited("team request rate limit exceeded")
            bucket.tokens -= 1
            if self._spent[team_id] >= self.team_budget_usd:
                raise GatewayBudgetExceeded("team spend budget has been exhausted")

    def _breaker_allows(self, provider: Provider, now: float) -> bool:
        with self._lock:
            circuit = self._circuits[provider.name]
            if circuit.opened_at is None:
                return True
            if now - circuit.opened_at >= self.breaker_cooldown_seconds:
                circuit.opened_at = None
                circuit.failures = 0
                return True
            return False

    def complete(
        self,
        *,
        team_id: str,
        model: str,
        messages: Sequence[dict[str, str]],
        max_tokens: int,
    ) -> GatewayResponse:
        if not team_id or len(team_id) > 128:
            raise ValueError("team_id must be between 1 and 128 characters")
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self._consume_request(team_id)
        started = time.perf_counter()
        with self._lock:
            self._metrics["requests"] += 1
        failed_provider = False
        for provider in self.providers:
            if not self._breaker_allows(provider, time.monotonic()):
                failed_provider = True
                continue
            for _ in range(self.max_retries + 1):
                try:
                    result = provider.complete(model=model, messages=messages, max_tokens=max_tokens)
                    if (
                        not result.text.strip()
                        or result.input_tokens < 0
                        or result.output_tokens < 0
                        or (result.cost_usd is not None and (not math.isfinite(result.cost_usd) or result.cost_usd < 0))
                    ):
                        raise ProviderError("provider returned invalid completion metadata")
                except ProviderError:
                    failed_provider = True
                    with self._lock:
                        circuit = self._circuits[provider.name]
                        circuit.failures += 1
                        self._metrics["provider_failures"][provider.name] += 1
                        if circuit.failures >= self.breaker_threshold:
                            circuit.opened_at = time.monotonic()
                    continue
                with self._lock:
                    circuit = self._circuits[provider.name]
                    circuit.failures = 0
                    circuit.opened_at = None
                cost = result.cost_usd or 0.0
                with self._lock:
                    projected = self._spent[team_id] + cost
                    if projected > self.team_budget_usd:
                        raise GatewayBudgetExceeded("completion would exceed the team spend budget")
                    self._spent[team_id] = projected
                    self._metrics["provider_success"][provider.name] += 1
                    self._metrics["input_tokens"] += result.input_tokens
                    self._metrics["output_tokens"] += result.output_tokens
                    self._metrics["latency_ms"].append((time.perf_counter() - started) * 1000)
                    if failed_provider:
                        self._metrics["fallbacks"] += 1
                return result
        with self._lock:
            self._metrics["errors"] += 1
        raise GatewayProvidersUnavailable("all configured providers failed")

    def snapshot(self) -> dict:
        with self._lock:
            latencies = sorted(self._metrics["latency_ms"])

            def percentile(value: float) -> float | None:
                if not latencies:
                    return None
                index = max(0, math.ceil(value * len(latencies)) - 1)
                return round(latencies[index], 2)

            return {
                "requests": self._metrics["requests"],
                "errors": self._metrics["errors"],
                "error_rate": self._metrics["errors"] / max(1, self._metrics["requests"]),
                "input_tokens": self._metrics["input_tokens"],
                "output_tokens": self._metrics["output_tokens"],
                "latency_ms": {
                    "p50": percentile(0.50),
                    "p90": percentile(0.90),
                    "p95": percentile(0.95),
                },
                "provider_success": dict(self._metrics["provider_success"]),
                "provider_failures": dict(self._metrics["provider_failures"]),
                "fallbacks": self._metrics["fallbacks"],
                "spend_usd_by_team": dict(self._spent),
                "team_budget_usd": self.team_budget_usd,
            }
