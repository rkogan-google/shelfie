"""OpenTelemetry tracing configuration for Shelfie and Google ADK."""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

from shelfie.config import ShelfieConfig, load_config

_SENSITIVE_SUBSTRINGS = ("api_key", "apikey", "secret", "token", "password", "authorization")
_TRACING_LOCK = threading.Lock()
_CONFIGURED_PROVIDER: TracerProvider | None = None


def _sanitize_attributes(attrs: dict[str, Any] | None) -> dict[str, Any]:
    """Redact potentially sensitive span attributes before exporting."""
    if not attrs:
        return {}
    cleaned: dict[str, Any] = {}
    for key, value in attrs.items():
        lower_key = str(key).lower()
        if any(s in lower_key for s in _SENSITIVE_SUBSTRINGS):
            cleaned[key] = "[REDACTED]"
        elif isinstance(value, (str, int, float, bool)) or value is None:
            cleaned[key] = value
        else:
            cleaned[key] = str(value)
    return cleaned


class JsonlSpanExporter(SpanExporter):
    """Append OpenTelemetry spans as structured JSON Lines for local inspection and demos."""

    def __init__(self, output_path: Path) -> None:
        self._output_path = output_path
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            self._output_path.parent.mkdir(parents=True, exist_ok=True)
            lines: list[str] = []
            for span in spans:
                ctx = span.get_span_context()
                start_ns = span.start_time or 0
                end_ns = span.end_time or start_ns
                duration_ms = round((end_ns - start_ns) / 1_000_000.0, 3)
                record = {
                    "trace_id": f"{ctx.trace_id:032x}" if ctx else None,
                    "span_id": f"{ctx.span_id:016x}" if ctx else None,
                    "parent_span_id": f"{span.parent.span_id:016x}" if span.parent else None,
                    "name": span.name,
                    "kind": str(span.kind),
                    "start_time_unix_nano": start_ns,
                    "end_time_unix_nano": end_ns,
                    "duration_ms": duration_ms,
                    "status": span.status.status_code.name if span.status else "UNSET",
                    "attributes": _sanitize_attributes(dict(span.attributes or {})),
                }
                lines.append(json.dumps(record, sort_keys=True))

            with self._lock, self._output_path.open("a", encoding="utf-8") as handle:
                for line in lines:
                    handle.write(line + "\n")
            return SpanExportResult.SUCCESS
        except Exception:  # pragma: no cover
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        return None


def configure_tracing(
    config: ShelfieConfig | None = None,
    *,
    force: bool = False,
) -> TracerProvider:
    """Configure OpenTelemetry tracing for ADK and Shelfie custom spans.

    Automatically switches to OTLP HTTP export when OTEL_EXPORTER_OTLP_ENDPOINT is set;
    otherwise exports locally to JSONL (`traces.jsonl`) or console based on SHELFIE_TRACE_EXPORTER.
    """
    global _CONFIGURED_PROVIDER
    with _TRACING_LOCK:
        if _CONFIGURED_PROVIDER is not None and not force:
            return _CONFIGURED_PROVIDER

        cfg = config or load_config()
        resource = Resource.create(
            {
                "service.name": "shelfie",
                "service.version": "0.1.0",
                "deployment.environment": "production" if cfg.otlp_endpoint else "local",
            }
        )
        provider = TracerProvider(resource=resource)

        if cfg.otlp_endpoint or cfg.trace_exporter == "otlp":
            endpoint = cfg.otlp_endpoint or "http://localhost:4318/v1/traces"
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        elif cfg.trace_exporter == "console":
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        elif cfg.trace_exporter == "jsonl":
            provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(cfg.trace_file)))
        elif cfg.trace_exporter == "none":
            pass
        else:
            provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(cfg.trace_file)))

        trace.set_tracer_provider(provider)
        _CONFIGURED_PROVIDER = provider
        return provider


def get_tracer(name: str = "shelfie") -> trace.Tracer:
    """Return an OpenTelemetry Tracer bound to the active TracerProvider."""
    return trace.get_tracer(name)
