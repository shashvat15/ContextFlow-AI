from __future__ import annotations

import os
import time
from collections.abc import Sequence

import httpx

from app.gateway.client import GatewayResponse
from app.gateway.orchestrator import ProviderError


class OpenAICompatibleProvider:
    """Adapter for OpenAI Chat Completions compatible APIs, including Ollama."""

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        api_key: str | None = None,
        timeout_seconds: float = 45,
    ):
        self.name = name
        normalized_url = base_url.rstrip("/")
        self.endpoint = (
            normalized_url + "/chat/completions"
            if normalized_url.endswith("/v1")
            else normalized_url + "/v1/chat/completions"
        )
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def complete(
        self, *, model: str, messages: Sequence[dict[str, str]], max_tokens: int
    ) -> GatewayResponse:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        started = time.perf_counter()
        try:
            response = httpx.post(
                self.endpoint,
                headers=headers,
                json={"model": model, "messages": list(messages), "max_tokens": max_tokens},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            message = payload["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise ProviderError(f"provider {self.name} failed to return a valid completion") from exc
        usage = payload.get("usage") or {}
        return GatewayResponse(
            text=str(message),
            provider=self.name,
            model=str(payload.get("model", model)),
            input_tokens=int(usage.get("prompt_tokens", usage.get("input_tokens", 0))),
            output_tokens=int(usage.get("completion_tokens", usage.get("output_tokens", 0))),
            cost_usd=(
                float(payload["cost"])
                if payload.get("cost") is not None
                else None
            ),
            latency_ms=(time.perf_counter() - started) * 1000,
        )


def configured_compatible_providers() -> list[OpenAICompatibleProvider]:
    providers: list[OpenAICompatibleProvider] = []
    for slot in ("PRIMARY", "SECONDARY"):
        base_url = os.getenv(f"GATEWAY_{slot}_URL", "").strip()
        if not base_url:
            continue
        providers.append(
            OpenAICompatibleProvider(
                name=os.getenv(f"GATEWAY_{slot}_NAME", slot.lower()),
                base_url=base_url,
                api_key=os.getenv(f"GATEWAY_{slot}_API_KEY") or None,
            )
        )
    return providers
