from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Any

_LOG = logging.getLogger(__name__)


class Telemetry:
    """Optional OpenTelemetry tracer. Without the extra, spans safely become no-ops."""

    def __init__(self, tracer: Any = None, provider: Any = None) -> None:
        self.tracer = tracer
        self.provider = provider

    @property
    def enabled(self) -> bool:
        return self.tracer is not None

    @contextmanager
    def span(
        self,
        name: str,
        attributes: dict[str, Any] | None = None,
        context: Any = None,
    ) -> Iterator[Any]:
        if self.tracer is None:
            with nullcontext() as active:
                yield active
            return
        with self.tracer.start_as_current_span(name, context=context) as active:
            for key, value in (attributes or {}).items():
                if value is not None and isinstance(value, (bool, int, float, str)):
                    active.set_attribute(key, value)
            try:
                yield active
            except Exception:
                from opentelemetry.trace import Status, StatusCode

                active.set_status(Status(StatusCode.ERROR))
                raise

    def extract(self, headers: Any) -> Any:
        if not self.enabled:
            return None
        from opentelemetry.propagate import extract

        return extract(headers)

    def inject(self, headers: dict[str, str]) -> None:
        if not self.enabled:
            return
        from opentelemetry.propagate import inject

        inject(headers)

    def shutdown(self) -> None:
        if self.provider is not None:
            self.provider.shutdown()


def configure_tracing(service_name: str) -> Telemetry:
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    if not endpoint:
        return Telemetry()
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        _LOG.warning("OTLP tracing endpoint is set, but install the observability extra to enable spans")
        return Telemetry()

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint.rstrip('/')}/v1/traces")))
    trace.set_tracer_provider(provider)
    return Telemetry(trace.get_tracer(service_name), provider)
