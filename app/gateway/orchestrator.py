from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from threading import Lock
from typing import Protocol

from app.gateway.client import GatewayResponse
from app.gateway.policies import (
    GatewayTokenLimiter,
    InMemorySpendLedger,
    LocalTokenBucketLimiter,
    RateLimiterUnavailable,
    SpendLedger,
    SpendLimitExceeded,
)


class Provider(Protocol):
    name: str

    def complete(
        self, *, model: str, messages: Sequence[dict[str, str]], max_tokens: int
    ) -> GatewayResponse: ...


class GatewayRateLimited(RuntimeError):
    pass


class GatewayRateLimiterUnavailable(RuntimeError):
    pass


class GatewayBudgetExceeded(RuntimeError):
    pass


class GatewayProvidersUnavailable(RuntimeError):
    pass


class GatewayCostUnavailable(RuntimeError):
    pass


class ProviderError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


@dataclass(slots=True)
class _Circuit:
    failures: int = 0
    opened_at: float | None = None
    probe_in_flight: bool = False


class GatewayOrchestrator:
    """Single-process gateway policies with explicit provider fallback and accounting."""

    def __init__(
        self,
        providers: Sequence[Provider],
        *,
        team_budget_usd: float = 1.0,
        user_budget_usd: float | None = None,
        bucket_capacity: float = 30_000,
        refill_per_second: float = 500,
        max_retries: int = 1,
        retry_backoff_base_seconds: float = 0.1,
        retry_backoff_max_seconds: float = 2,
        breaker_threshold: int = 3,
        breaker_cooldown_seconds: float = 30,
        token_limiter: GatewayTokenLimiter | None = None,
        spend_ledger: SpendLedger | None = None,
    ):
        if not providers:
            raise ValueError("at least one gateway provider is required")
        if len({provider.name for provider in providers}) != len(providers):
            raise ValueError("gateway provider names must be unique")
        if (
            not math.isfinite(team_budget_usd)
            or team_budget_usd <= 0
            or (user_budget_usd is not None and (not math.isfinite(user_budget_usd) or user_budget_usd <= 0))
            or not math.isfinite(bucket_capacity)
            or bucket_capacity < 1
            or not math.isfinite(refill_per_second)
            or refill_per_second <= 0
        ):
            raise ValueError("gateway budgets and rate limits must be positive")
        if (
            max_retries < 0
            or retry_backoff_base_seconds < 0
            or retry_backoff_max_seconds < retry_backoff_base_seconds
            or breaker_threshold < 1
            or breaker_cooldown_seconds <= 0
        ):
            raise ValueError("retry and circuit breaker settings are invalid")
        self.providers = tuple(providers)
        self.team_budget_usd = team_budget_usd
        self.user_budget_usd = user_budget_usd if user_budget_usd is not None else team_budget_usd
        self.bucket_capacity = bucket_capacity
        self.refill_per_second = refill_per_second
        self.max_retries = max_retries
        self.retry_backoff_base_seconds = retry_backoff_base_seconds
        self.retry_backoff_max_seconds = retry_backoff_max_seconds
        self.breaker_threshold = breaker_threshold
        self.breaker_cooldown_seconds = breaker_cooldown_seconds
        self.token_limiter = token_limiter or LocalTokenBucketLimiter(
            capacity=int(bucket_capacity), refill_per_second=refill_per_second
        )
        self.spend_ledger = spend_ledger or InMemorySpendLedger()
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
            "model_success": defaultdict(int),
            "cost_usd_by_provider": defaultdict(float),
            "provider_latency_ms": defaultdict(list),
            "fallbacks": 0,
        }

    def _breaker_allows(self, provider: Provider, now: float) -> bool:
        with self._lock:
            circuit = self._circuits[provider.name]
            if circuit.opened_at is None:
                return True
            if now - circuit.opened_at >= self.breaker_cooldown_seconds:
                if circuit.probe_in_flight:
                    return False
                circuit.probe_in_flight = True
                return True
            return False

    def _record_error(self) -> None:
        with self._lock:
            self._metrics["errors"] += 1

    def complete(
        self,
        *,
        team_id: str,
        model: str,
        messages: Sequence[dict[str, str]],
        max_tokens: int,
        user_id: str | None = None,
    ) -> GatewayResponse:
        if not team_id or len(team_id) > 128:
            raise ValueError("team_id must be between 1 and 128 characters")
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        resolved_user_id = user_id or "team-shared"
        if not resolved_user_id or len(resolved_user_id) > 128:
            raise ValueError("user_id must be between 1 and 128 characters")
        with self._lock:
            self._metrics["requests"] += 1
        estimated_input_tokens = sum(
            len(message.get("content", "").encode("utf-8")) + 16 for message in messages
        )
        estimated_tokens = max_tokens + max(1, estimated_input_tokens)
        try:
            allowed = self.token_limiter.consume(
                team_id=team_id, user_id=resolved_user_id, tokens=estimated_tokens
            )
        except RateLimiterUnavailable as exc:
            self._record_error()
            raise GatewayRateLimiterUnavailable(str(exc)) from exc
        if not allowed:
            self._record_error()
            raise GatewayRateLimited("team or user token rate limit exceeded")
        cost_estimates = []
        for provider in self.providers:
            estimate = getattr(provider, "estimate_cost", None)
            if estimate is None:
                cost_estimates = []
                break
            value = estimate(model=model, messages=messages, max_tokens=max_tokens)
            if value is None:
                cost_estimates = []
                break
            cost_estimates.append(value)
        estimated_cost = max(cost_estimates) if cost_estimates else 0.0
        try:
            reservation_id = self.spend_ledger.reserve(
                team_id=team_id,
                user_id=resolved_user_id,
                team_limit=self.team_budget_usd,
                user_limit=self.user_budget_usd,
                estimated_cost_usd=estimated_cost,
            )
        except SpendLimitExceeded as exc:
            self._record_error()
            raise GatewayBudgetExceeded(str(exc)) from exc
        settled = False
        try:
            started = time.perf_counter()
            failed_provider = False
            cost_missing = False
            for provider in self.providers:
                if not self._breaker_allows(provider, time.monotonic()):
                    failed_provider = True
                    continue
                for attempt in range(self.max_retries + 1):
                    try:
                        result = provider.complete(model=model, messages=messages, max_tokens=max_tokens)
                        if (
                            not result.text.strip()
                            or result.input_tokens < 0
                            or result.output_tokens < 0
                            or (
                                result.cost_usd is not None
                                and (not math.isfinite(result.cost_usd) or result.cost_usd < 0)
                            )
                        ):
                            raise ProviderError("provider returned invalid completion metadata")
                    except ProviderError as exc:
                        failed_provider = True
                        with self._lock:
                            circuit = self._circuits[provider.name]
                            circuit.failures += 1
                            self._metrics["provider_failures"][provider.name] += 1
                            if circuit.failures >= self.breaker_threshold:
                                circuit.opened_at = time.monotonic()
                            circuit.probe_in_flight = False
                            circuit_open = circuit.opened_at is not None
                        if not exc.retryable or circuit_open:
                            break
                        if attempt < self.max_retries:
                            delay = min(
                                self.retry_backoff_base_seconds * (2**attempt),
                                self.retry_backoff_max_seconds,
                            )
                            time.sleep(delay)
                        continue
                    with self._lock:
                        circuit = self._circuits[provider.name]
                        circuit.failures = 0
                        circuit.opened_at = None
                        circuit.probe_in_flight = False
                    if result.cost_usd is None:
                        with self._lock:
                            self._metrics["provider_failures"][provider.name] += 1
                        failed_provider = True
                        cost_missing = True
                        continue
                    try:
                        self.spend_ledger.charge(
                            team_id=team_id,
                            user_id=resolved_user_id,
                            cost_usd=result.cost_usd,
                            team_limit=self.team_budget_usd,
                            user_limit=self.user_budget_usd,
                            provider=provider.name,
                            model=result.model,
                            reservation_id=reservation_id,
                        )
                    except SpendLimitExceeded as exc:
                        self._record_error()
                        raise GatewayBudgetExceeded(str(exc)) from exc
                    settled = True
                    with self._lock:
                        self._metrics["provider_success"][provider.name] += 1
                        self._metrics["model_success"][f"{provider.name}:{result.model}"] += 1
                        self._metrics["cost_usd_by_provider"][provider.name] += result.cost_usd
                        self._metrics["input_tokens"] += result.input_tokens
                        self._metrics["output_tokens"] += result.output_tokens
                        elapsed_ms = (time.perf_counter() - started) * 1000
                        self._metrics["latency_ms"].append(elapsed_ms)
                        self._metrics["provider_latency_ms"][provider.name].append(elapsed_ms)
                        if failed_provider:
                            self._metrics["fallbacks"] += 1
                    return result
            self._record_error()
            if cost_missing:
                raise GatewayCostUnavailable(
                    "provider returned no cost; configure token pricing for its models"
                )
            raise GatewayProvidersUnavailable("all configured providers failed")
        finally:
            if not settled:
                self.spend_ledger.release(reservation_id)

    def snapshot(self) -> dict:
        with self._lock:
            latencies = sorted(self._metrics["latency_ms"])

            def percentile(value: float) -> float | None:
                if not latencies:
                    return None
                index = max(0, math.ceil(value * len(latencies)) - 1)
                return round(latencies[index], 2)

            snapshot = {
                "requests": self._metrics["requests"],
                "errors": self._metrics["errors"],
                "error_rate": self._metrics["errors"] / max(1, self._metrics["requests"]),
                "input_tokens": self._metrics["input_tokens"],
                "output_tokens": self._metrics["output_tokens"],
                "latency_ms": {
                    "average": round(sum(latencies) / len(latencies), 2) if latencies else None,
                    "p50": percentile(0.50),
                    "p90": percentile(0.90),
                    "p95": percentile(0.95),
                },
                "provider_success": dict(self._metrics["provider_success"]),
                "provider_failures": dict(self._metrics["provider_failures"]),
                "model_success": dict(self._metrics["model_success"]),
                "cost_usd_by_provider": dict(self._metrics["cost_usd_by_provider"]),
                "provider_latency_ms": {
                    provider: {
                        "average": round(sum(values) / len(values), 2),
                        "count": len(values),
                    }
                    for provider, values in self._metrics["provider_latency_ms"].items()
                    if values
                },
                "circuit_state_by_provider": {
                    name: (
                        "closed"
                        if circuit.opened_at is None
                        else "half_open"
                        if circuit.probe_in_flight
                        else "open"
                    )
                    for name, circuit in self._circuits.items()
                },
                "fallbacks": self._metrics["fallbacks"],
                "team_budget_usd": self.team_budget_usd,
                "user_budget_usd": self.user_budget_usd,
            }
        snapshot.update(self.spend_ledger.snapshot())
        return snapshot
