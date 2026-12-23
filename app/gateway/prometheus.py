from __future__ import annotations

from typing import Any


def _label(value: object) -> str:
    escaped = str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')
    return f'"{escaped}"'


def render_prometheus_metrics(snapshot: dict[str, Any]) -> str:
    """Render gateway snapshot values in Prometheus text exposition format."""
    lines = [
        "# HELP contextflow_gateway_requests_total Completed gateway requests.",
        "# TYPE contextflow_gateway_requests_total counter",
        f"contextflow_gateway_requests_total {int(snapshot.get('requests', 0))}",
        "# HELP contextflow_gateway_errors_total Gateway requests that failed.",
        "# TYPE contextflow_gateway_errors_total counter",
        f"contextflow_gateway_errors_total {int(snapshot.get('errors', 0))}",
        "# HELP contextflow_gateway_tokens_total Input and output tokens processed.",
        "# TYPE contextflow_gateway_tokens_total counter",
        f'contextflow_gateway_tokens_total{{direction="input"}} {int(snapshot.get("input_tokens", 0))}',
        f'contextflow_gateway_tokens_total{{direction="output"}} {int(snapshot.get("output_tokens", 0))}',
        "# HELP contextflow_gateway_fallbacks_total Requests that used a fallback provider.",
        "# TYPE contextflow_gateway_fallbacks_total counter",
        f"contextflow_gateway_fallbacks_total {int(snapshot.get('fallbacks', 0))}",
        "# HELP contextflow_gateway_cost_usd_total Estimated provider cost in USD.",
        "# TYPE contextflow_gateway_cost_usd_total counter",
    ]
    for provider, cost in sorted(snapshot.get("cost_usd_by_provider", {}).items()):
        lines.append(f"contextflow_gateway_cost_usd_total{{provider={_label(provider)}}} {float(cost)}")
    lines.extend(
        [
            "# HELP contextflow_gateway_provider_requests_total Provider request outcomes.",
            "# TYPE contextflow_gateway_provider_requests_total counter",
        ]
    )
    for provider, count in sorted(snapshot.get("provider_success", {}).items()):
        lines.append(
            f"contextflow_gateway_provider_requests_total{{provider={_label(provider)},outcome=\"success\"}} {int(count)}"
        )
    for provider, count in sorted(snapshot.get("provider_failures", {}).items()):
        lines.append(
            f"contextflow_gateway_provider_requests_total{{provider={_label(provider)},outcome=\"failure\"}} {int(count)}"
        )
    lines.extend(
        [
            "# HELP contextflow_gateway_latency_milliseconds Gateway latency summary values.",
            "# TYPE contextflow_gateway_latency_milliseconds gauge",
        ]
    )
    for quantile, value in snapshot.get("latency_ms", {}).items():
        if value is not None and quantile in {"average", "p50", "p90", "p95"}:
            label_value = "mean" if quantile == "average" else quantile
            lines.append(
                f"contextflow_gateway_latency_milliseconds{{quantile={_label(label_value)}}} {float(value)}"
            )
    return "\n".join(lines) + "\n"
