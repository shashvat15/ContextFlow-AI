from __future__ import annotations

import os
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Protocol

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from dotenv import load_dotenv


load_dotenv()


class ChatRequest(BaseModel):
    team: str = Field(min_length=1, max_length=80)
    prompt: str = Field(min_length=1, max_length=20_000)


@dataclass
class ProviderReply:
    text: str
    input_tokens: int
    output_tokens: int


class Provider(Protocol):
    name: str
    def complete(self, prompt: str) -> ProviderReply: ...


class MockProvider:
    def __init__(self, name: str, should_fail: bool = False):
        self.name = name
        self.should_fail = should_fail

    def complete(self, prompt: str) -> ProviderReply:
        if self.should_fail:
            raise RuntimeError(f"{self.name} is unavailable")
        words = max(1, len(prompt.split()))
        return ProviderReply(f"[{self.name}] Received your request ({words} prompt words).", words, 12)


class Bucket:
    def __init__(self, capacity: float, refill_per_second: float):
        self.capacity = capacity
        self.refill_per_second = refill_per_second
        self.tokens = capacity
        self.updated_at = time.monotonic()

    def allow(self, now: float) -> bool:
        elapsed = max(0.0, now - self.updated_at)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_second)
        self.updated_at = now
        if self.tokens < 1:
            return False
        self.tokens -= 1
        return True


class Breaker:
    def __init__(self, threshold: int = 2, cooldown_seconds: float = 10):
        self.threshold = threshold
        self.cooldown_seconds = cooldown_seconds
        self.failures = 0
        self.opened_at: float | None = None

    def available(self, now: float) -> bool:
        if self.opened_at is None:
            return True
        if now - self.opened_at >= self.cooldown_seconds:
            self.opened_at = None
            self.failures = 0
            return True
        return False

    def record(self, ok: bool, now: float) -> None:
        self.failures = 0 if ok else self.failures + 1
        if not ok and self.failures >= self.threshold:
            self.opened_at = now


class Gateway:
    def __init__(self):
        capacity = float(os.getenv("TEAM_BUCKET_CAPACITY", "2"))
        refill = float(os.getenv("TEAM_RATE_PER_SECOND", "1"))
        self.budget = float(os.getenv("TEAM_BUDGET_USD", "0.05"))
        self.cost_per_1k = float(os.getenv("MOCK_COST_PER_1K_TOKENS", "0.002"))
        primary_fails = os.getenv("MOCK_PRIMARY_FAIL", "false").lower() == "true"
        self.providers: list[Provider] = [MockProvider("mock-primary", primary_fails), MockProvider("mock-secondary")]
        self.buckets: dict[str, Bucket] = {}
        self.spent: defaultdict[str, float] = defaultdict(float)
        self.breakers = {p.name: Breaker() for p in self.providers}
        self.metrics = {"requests": 0, "errors": 0, "input_tokens": 0, "output_tokens": 0, "latency_ms": [], "provider_success": defaultdict(int), "provider_failures": defaultdict(int), "cost_usd": defaultdict(float)}

    def complete(self, team: str, prompt: str) -> dict:
        now = time.monotonic()
        bucket = self.buckets.setdefault(team, Bucket(float(os.getenv("TEAM_BUCKET_CAPACITY", "2")), float(os.getenv("TEAM_RATE_PER_SECOND", "1"))))
        if not bucket.allow(now):
            raise HTTPException(429, "rate limit exceeded; retry after the bucket refills")
        started = time.perf_counter()
        self.metrics["requests"] += 1
        for provider in self.providers:
            breaker = self.breakers[provider.name]
            if not breaker.available(time.monotonic()):
                continue
            try:
                reply = provider.complete(prompt)
            except Exception:
                breaker.record(False, time.monotonic())
                self.metrics["provider_failures"][provider.name] += 1
                continue
            breaker.record(True, time.monotonic())
            cost = (reply.input_tokens + reply.output_tokens) / 1000 * self.cost_per_1k
            if self.spent[team] + cost > self.budget:
                raise HTTPException(402, "team budget exceeded")
            self.spent[team] += cost
            self.metrics["provider_success"][provider.name] += 1
            self.metrics["input_tokens"] += reply.input_tokens
            self.metrics["output_tokens"] += reply.output_tokens
            self.metrics["cost_usd"][team] += cost
            elapsed = (time.perf_counter() - started) * 1000
            self.metrics["latency_ms"].append(elapsed)
            return {"text": reply.text, "provider": provider.name, "usage": {"input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens, "cost_usd": round(cost, 8)}, "team_spend_usd": round(self.spent[team], 8)}
        self.metrics["errors"] += 1
        raise HTTPException(503, "all providers failed")

    def snapshot(self) -> dict:
        latencies = sorted(self.metrics["latency_ms"])
        def percentile(p: float) -> float | None:
            if not latencies:
                return None
            return round(latencies[max(0, int((len(latencies) - 1) * p))], 2)
        return {"requests": self.metrics["requests"], "errors": self.metrics["errors"], "error_rate": self.metrics["errors"] / max(1, self.metrics["requests"]), "input_tokens": self.metrics["input_tokens"], "output_tokens": self.metrics["output_tokens"], "latency_ms": {"p50": percentile(.5), "p90": percentile(.9)}, "provider_success": dict(self.metrics["provider_success"]), "provider_failures": dict(self.metrics["provider_failures"]), "cost_usd_by_team": {team: round(value, 8) for team, value in self.metrics["cost_usd"].items()}, "team_budget_usd": self.budget}

    def reset(self) -> None:
        self.__init__()


gateway = Gateway()
app = FastAPI(title="LLM Gateway", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/v1/chat/completions")
def chat(request: ChatRequest) -> dict:
    return gateway.complete(request.team, request.prompt)


@app.get("/metrics")
def metrics() -> dict:
    return gateway.snapshot()


@app.post("/admin/reset")
def reset() -> dict:
    gateway.reset()
    return {"status": "reset"}


