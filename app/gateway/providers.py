from __future__ import annotations

import math
import os
import time
from collections.abc import Sequence

import httpx

from app.gateway.client import GatewayResponse
from app.gateway.orchestrator import ProviderError


def _provider_failure(name: str, exc: Exception) -> ProviderError:
    retryable = isinstance(exc, (httpx.TimeoutException, httpx.NetworkError)) or (
        isinstance(exc, httpx.HTTPStatusError)
        and exc.response.status_code in {408, 409, 425, 429}
        or isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code >= 500
    )
    return ProviderError(f"provider {name} failed to return a valid completion", retryable=retryable)


class OpenAICompatibleProvider:
    """Adapter for OpenAI Chat Completions compatible APIs, including Ollama."""

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        api_key: str | None = None,
        timeout_seconds: float = 45,
        model_map: dict[str, str] | None = None,
        model_costs: dict[str, tuple[float, float]] | None = None,
        input_cost_per_million: float | None = None,
        output_cost_per_million: float | None = None,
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
        self.model_map = model_map or {}
        self.model_costs = model_costs or {}
        self.input_cost_per_million = input_cost_per_million
        self.output_cost_per_million = output_cost_per_million

    def complete(
        self, *, model: str, messages: Sequence[dict[str, str]], max_tokens: int
    ) -> GatewayResponse:
        provider_model = self.model_map.get(model, model)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        started = time.perf_counter()
        try:
            response = httpx.post(
                self.endpoint,
                headers=headers,
                json={"model": provider_model, "messages": list(messages), "max_tokens": max_tokens},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            message = payload["choices"][0]["message"]["content"]
            usage = payload.get("usage") or {}
            input_tokens = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)))
            output_tokens = int(usage.get("completion_tokens", usage.get("output_tokens", 0)))
            if input_tokens < 0 or output_tokens < 0:
                raise ValueError("provider returned negative token usage")
            if input_tokens <= 0:
                input_tokens = max(
                    1, sum(len(item.get("content", "")) for item in messages) // 4
                )
            if output_tokens <= 0:
                output_tokens = max(1, len(str(message)) // 4)
            reported_cost = payload.get("cost")
            cost = (
                float(reported_cost)
                if reported_cost is not None
                else self._estimate_cost(model, input_tokens, output_tokens)
            )
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise _provider_failure(self.name, exc) from exc
        return GatewayResponse(
            text=str(message),
            provider=self.name,
            model=str(payload.get("model", provider_model)),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    def _rates(self, model: str) -> tuple[float, float] | None:
        rates = self.model_costs.get(model)
        if rates is not None:
            return rates
        if self.input_cost_per_million is None or self.output_cost_per_million is None:
            return None
        return self.input_cost_per_million, self.output_cost_per_million

    def _estimate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float | None:
        rates = self._rates(model)
        if rates is None:
            return None
        return (
            input_tokens * rates[0] + output_tokens * rates[1]
        ) / 1_000_000

    def estimate_cost(self, *, model: str, messages: Sequence[dict[str, str]], max_tokens: int) -> float | None:
        rates = self._rates(model)
        if rates is None:
            return None
        input_tokens = max(
            1,
            sum(len(message.get("content", "").encode("utf-8")) + 16 for message in messages),
        )
        return (
            input_tokens * rates[0] + max_tokens * rates[1]
        ) / 1_000_000


class AnthropicNativeProvider:
    """Native Claude Messages API adapter with the gateway provider contract."""

    def __init__(
        self,
        *,
        name: str,
        api_key: str,
        model_map: dict[str, str] | None = None,
        model_costs: dict[str, tuple[float, float]] | None = None,
        input_cost_per_million: float | None = None,
        output_cost_per_million: float | None = None,
        timeout_seconds: float = 45,
    ):
        self.name = name
        self.api_key = api_key
        self.model_map = model_map or {}
        self.model_costs = model_costs or {}
        self.input_cost_per_million = input_cost_per_million
        self.output_cost_per_million = output_cost_per_million
        self.timeout_seconds = timeout_seconds

    def complete(
        self, *, model: str, messages: Sequence[dict[str, str]], max_tokens: int
    ) -> GatewayResponse:
        system_text = "\n\n".join(message["content"] for message in messages if message["role"] == "system")
        conversation = [message for message in messages if message["role"] in {"user", "assistant"}]
        body = {
            "model": self.model_map.get(model, model),
            "max_tokens": max_tokens,
            "messages": conversation,
        }
        if system_text:
            body["system"] = system_text
        started = time.perf_counter()
        try:
            response = httpx.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json=body,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            text = "".join(
                block["text"] for block in payload["content"] if block.get("type") == "text"
            )
            usage = payload["usage"]
            input_tokens = int(usage["input_tokens"])
            output_tokens = int(usage["output_tokens"])
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise _provider_failure(self.name, exc) from exc
        cost = None
        rates = self._rates(model)
        if rates is not None:
            cost = (
                input_tokens * rates[0] + output_tokens * rates[1]
            ) / 1_000_000
        return GatewayResponse(
            text=text,
            provider=self.name,
            model=str(payload.get("model", body["model"])),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    def estimate_cost(self, *, model: str, messages: Sequence[dict[str, str]], max_tokens: int) -> float | None:
        rates = self._rates(model)
        if rates is None:
            return None
        input_tokens = max(
            1,
            sum(len(message.get("content", "").encode("utf-8")) + 16 for message in messages),
        )
        return (
            input_tokens * rates[0] + max_tokens * rates[1]
        ) / 1_000_000

    def _rates(self, model: str) -> tuple[float, float] | None:
        rates = self.model_costs.get(model)
        if rates is not None:
            return rates
        if self.input_cost_per_million is None or self.output_cost_per_million is None:
            return None
        return self.input_cost_per_million, self.output_cost_per_million


def configured_providers() -> list[OpenAICompatibleProvider | AnthropicNativeProvider]:
    providers: list[OpenAICompatibleProvider | AnthropicNativeProvider] = []
    for slot in ("PRIMARY", "SECONDARY"):
        base_url = os.getenv(f"GATEWAY_{slot}_URL", "").strip()
        provider_type = os.getenv(f"GATEWAY_{slot}_PROVIDER", "openai_compatible").lower()
        api_key = os.getenv(f"GATEWAY_{slot}_API_KEY") or ""
        model_map = {
            key: value
            for key, value in {
                "simple": os.getenv(f"GATEWAY_{slot}_SIMPLE_MODEL", "").strip(),
                "complex": os.getenv(f"GATEWAY_{slot}_COMPLEX_MODEL", "").strip(),
            }.items()
            if value
        }
        input_cost = _optional_float(os.getenv(f"GATEWAY_{slot}_INPUT_COST_PER_MILLION"))
        output_cost = _optional_float(os.getenv(f"GATEWAY_{slot}_OUTPUT_COST_PER_MILLION"))
        if (input_cost is None) != (output_cost is None):
            raise ValueError(f"both {slot.lower()} input and output model prices must be configured")
        model_costs: dict[str, tuple[float, float]] = {}
        for complexity in ("simple", "complex"):
            route_input = _optional_float(
                os.getenv(f"GATEWAY_{slot}_{complexity.upper()}_INPUT_COST_PER_MILLION")
            )
            route_output = _optional_float(
                os.getenv(f"GATEWAY_{slot}_{complexity.upper()}_OUTPUT_COST_PER_MILLION")
            )
            if (route_input is None) != (route_output is None):
                raise ValueError(f"both {slot.lower()} {complexity} model prices must be configured")
            if route_input is not None and route_output is not None:
                model_costs[complexity] = (route_input, route_output)
        has_complete_tier_prices = set(model_costs) == {"simple", "complex"}
        if provider_type == "anthropic" and not api_key:
            if base_url:
                raise ValueError(f"GATEWAY_{slot}_API_KEY is required for Anthropic")
            continue
        if provider_type == "anthropic" and api_key:
            if set(model_map) != {"simple", "complex"}:
                raise ValueError(f"both {slot.lower()} simple and complex models must be configured")
            if not has_complete_tier_prices and (input_cost is None or output_cost is None):
                raise ValueError(f"both {slot.lower()} token prices must be configured")
            providers.append(
                AnthropicNativeProvider(
                    name=os.getenv(f"GATEWAY_{slot}_NAME", slot.lower()),
                    api_key=api_key,
                    model_map=model_map,
                    model_costs=model_costs,
                    input_cost_per_million=input_cost,
                    output_cost_per_million=output_cost,
                )
            )
            continue
        if provider_type != "openai_compatible":
            raise ValueError(f"unsupported provider type in GATEWAY_{slot}_PROVIDER")
        if not base_url:
            continue
        if set(model_map) != {"simple", "complex"}:
            raise ValueError(f"both {slot.lower()} simple and complex models must be configured")
        if not has_complete_tier_prices and (input_cost is None or output_cost is None):
            raise ValueError(f"both {slot.lower()} token prices must be configured; use 0 for local models")
        providers.append(
            OpenAICompatibleProvider(
                name=os.getenv(f"GATEWAY_{slot}_NAME", slot.lower()),
                base_url=base_url,
                api_key=api_key or None,
                model_map=model_map,
                model_costs=model_costs,
                input_cost_per_million=input_cost,
                output_cost_per_million=output_cost,
            )
        )
    return providers


def _optional_float(value: str | None) -> float | None:
    if value is None or not value.strip():
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError("provider token cost must be finite and non-negative")
    return number
