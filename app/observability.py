from __future__ import annotations

from collections import defaultdict
from threading import Lock

_ROUTES = {"/health", "/documents", "/retrieve", "/ask", "/agent/chat", "/agent/approval"}
_BUCKETS_MS = (5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000)


class HttpMetrics:
    """Small bounded-cardinality request counter and histogram for Prometheus scraping."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._requests: defaultdict[tuple[str, str, int], int] = defaultdict(int)
        self._counts: defaultdict[tuple[str, str], int] = defaultdict(int)
        self._sums: defaultdict[tuple[str, str], float] = defaultdict(float)
        self._buckets: defaultdict[tuple[str, str, int], int] = defaultdict(int)
        self._agent_routes: defaultdict[str, int] = defaultdict(int)

    def observe_agent_route(self, route: str) -> None:
        value = route if route in {"retrieval", "tool", "escalation"} else "unknown"
        with self._lock:
            self._agent_routes[value] += 1

    def observe(self, method: str, path: str, status: int, latency_ms: float) -> None:
        route = path if path in _ROUTES else "other"
        key = (method, route)
        with self._lock:
            self._requests[(method, route, status)] += 1
            self._counts[key] += 1
            self._sums[key] += latency_ms
            for boundary in _BUCKETS_MS:
                if latency_ms <= boundary:
                    self._buckets[(method, route, boundary)] += 1

    def render(self) -> str:
        with self._lock:
            requests = dict(self._requests)
            counts = dict(self._counts)
            sums = dict(self._sums)
            buckets = dict(self._buckets)
            agent_routes = dict(self._agent_routes)
        lines = [
            "# HELP contextflow_http_requests_total HTTP requests handled by the API.",
            "# TYPE contextflow_http_requests_total counter",
        ]
        for (method, route, status), count in sorted(requests.items()):
            lines.append(
                f'contextflow_http_requests_total{{method="{method}",route="{route}",status="{status}"}} {count}'
            )
        lines.extend(
            [
                "# HELP contextflow_http_request_duration_milliseconds HTTP request duration.",
                "# TYPE contextflow_http_request_duration_milliseconds histogram",
            ]
        )
        for method, route in sorted(counts):
            key = (method, route)
            for boundary in _BUCKETS_MS:
                count = buckets.get((method, route, boundary), 0)
                lines.append(
                    f'contextflow_http_request_duration_milliseconds_bucket{{method="{method}",route="{route}",le="{boundary}"}} {count}'
                )
            lines.append(
                f'contextflow_http_request_duration_milliseconds_bucket{{method="{method}",route="{route}",le="+Inf"}} {counts[key]}'
            )
            lines.append(
                f'contextflow_http_request_duration_milliseconds_sum{{method="{method}",route="{route}"}} {sums[key]:.3f}'
            )
            lines.append(
                f'contextflow_http_request_duration_milliseconds_count{{method="{method}",route="{route}"}} {counts[key]}'
            )
        lines.extend(
            [
                "# HELP contextflow_agent_routes_total Completed agent route selections.",
                "# TYPE contextflow_agent_routes_total counter",
            ]
        )
        for route, count in sorted(agent_routes.items()):
            lines.append(f'contextflow_agent_routes_total{{route="{route}"}} {count}')
        return "\n".join(lines) + "\n"
