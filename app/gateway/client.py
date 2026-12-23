import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import httpx

from app.telemetry import Telemetry


@dataclass(frozen=True, slots=True)
class GatewayResponse:
    text: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None = None
    latency_ms: float | None = None


class GatewayClient(Protocol):
    def complete(
        self,
        *,
        team_id: str,
        model: str,
        messages: Sequence[dict[str, str]],
        max_tokens: int,
        user_id: str | None = None,
    ) -> GatewayResponse: ...


class GatewayUnavailable(RuntimeError):
    pass


class HTTPGatewayClient:
    """OpenAI-compatible client aimed at a gateway URL, never a provider URL directly."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        timeout_seconds: float = 60,
        telemetry: Telemetry | None = None,
    ):
        self.endpoint = base_url.rstrip("/") + "/v1/chat/completions"
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.telemetry = telemetry or Telemetry()

    def complete(
        self,
        *,
        team_id: str,
        model: str,
        messages: Sequence[dict[str, str]],
        max_tokens: int,
        user_id: str | None = None,
    ) -> GatewayResponse:
        headers = {"x-contextflow-team-id": team_id}
        if user_id:
            headers["x-contextflow-user-id"] = user_id
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        self.telemetry.inject(headers)
        started = time.perf_counter()
        try:
            response = httpx.post(
                self.endpoint,
                headers=headers,
                json={"model": model, "messages": list(messages), "max_tokens": max_tokens},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise GatewayUnavailable("configured LLM gateway request failed") from exc
        payload = response.json()
        try:
            text = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise GatewayUnavailable("LLM gateway returned an invalid chat completion") from exc
        usage = payload.get("usage") or {}
        return GatewayResponse(
            text=str(text),
            provider=str(payload.get("provider", "configured-gateway")),
            model=str(payload.get("model", model)),
            input_tokens=int(usage.get("prompt_tokens", usage.get("input_tokens", 0))),
            output_tokens=int(usage.get("completion_tokens", usage.get("output_tokens", 0))),
            cost_usd=float(payload["cost"]) if payload.get("cost") is not None else None,
            latency_ms=(time.perf_counter() - started) * 1000,
        )


class DemoGatewayClient:
    """Local extractive demo; deliberately not presented as an LLM or quality benchmark."""

    _SOURCE = re.compile(r"\[cite:([0-9a-f-]{36})\] source=[^\n]+\n([^\n]+)", re.IGNORECASE)

    def complete(
        self,
        *,
        team_id: str,
        model: str,
        messages: Sequence[dict[str, str]],
        max_tokens: int,
        user_id: str | None = None,
    ) -> GatewayResponse:
        user_message = next((message["content"] for message in reversed(messages) if message["role"] == "user"), "")
        match = self._SOURCE.search(user_message)
        if not match:
            text = "I could not find a source excerpt to answer from."
        else:
            chunk_id, excerpt = match.groups()
            text = f"The retrieved documentation states: {excerpt.strip()} [cite:{chunk_id.lower()}]"
        input_tokens = max(1, len(user_message) // 4)
        return GatewayResponse(text, "demo-extractive", "local-extractive-v1", input_tokens, max(1, len(text) // 4), 0.0)


def create_gateway_client(telemetry: Telemetry | None = None) -> GatewayClient:
    base_url = os.getenv("GATEWAY_URL", "").strip()
    if not base_url:
        return DemoGatewayClient()
    return HTTPGatewayClient(base_url, os.getenv("GATEWAY_API_KEY"), telemetry=telemetry)
