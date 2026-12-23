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
            "# HELP contextflow_gateway_model_requests_total Successful requests by provider and model.",
            "# TYPE contextflow_gateway_model_requests_total counter",
        ]
    )
    for provider_model, count in sorted(snapshot.get("model_success", {}).items()):
        provider, _, model = provider_model.partition(":")
        lines.append(
            f"contextflow_gateway_model_requests_total{{provider={_label(provider)},model={_label(model)}}} {int(count)}"
        )
    lines.extend(
        [
            "# HELP contextflow_gateway_team_spend_usd_total Estimated spend by team in USD.",
            "# TYPE contextflow_gateway_team_spend_usd_total gauge",
        ]
    )
    for team_id, amount in sorted(snapshot.get("spend_usd_by_team", {}).items()):
        lines.append(
            f"contextflow_gateway_team_spend_usd_total{{team={_label(team_id)}}} {float(amount)}"
        )
    lines.extend(
        [
            "# HELP contextflow_gateway_provider_latency_milliseconds Average provider request latency.",
            "# TYPE contextflow_gateway_provider_latency_milliseconds gauge",
        ]
    )
    for provider, values in sorted(snapshot.get("provider_latency_ms", {}).items()):
        if values.get("average") is not None:
            lines.append(
                f"contextflow_gateway_provider_latency_milliseconds{{provider={_label(provider)}}} {float(values['average'])}"
            )
    lines.extend(
        [
            "# HELP contextflow_gateway_provider_circuit_state Provider circuit state (closed=0, half_open=1, open=2).",
            "# TYPE contextflow_gateway_provider_circuit_state gauge",
        ]
    )
    circuit_values = {"closed": 0, "half_open": 1, "open": 2}
    for provider, state in sorted(snapshot.get("circuit_state_by_provider", {}).items()):
        if state in circuit_values:
            lines.append(
                f"contextflow_gateway_provider_circuit_state{{provider={_label(provider)}}} {circuit_values[state]}"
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
