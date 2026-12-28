"""Sending traces to an OpenTelemetry backend (Langfuse, Jaeger, Grafana, Datadog, AWS, ...).

Off unless OTEL_EXPORTER_OTLP_ENDPOINT (or OTEL_EXPORTER_OTLP_TRACES_ENDPOINT) is set, plus the
packages in the otel extra (pip install 'plugaroo[otel]'). Every span tracing.py records is also sent, live, over OTLP/HTTP
using the standard OpenTelemetry settings:

  OTEL_EXPORTER_OTLP_ENDPOINT   e.g. http://localhost:3000/api/public/otel for a local Langfuse
  OTEL_EXPORTER_OTLP_HEADERS    e.g. Authorization=Basic <base64 of public-key:secret-key>
  OTEL_SERVICE_NAME             shown as the service (default: agents)

Spans follow the OpenTelemetry names for AI calls (gen_ai.*): "invoke_agent main", "chat <model>",
"execute_tool <name>", with tokens, model and the conversation id. A few langfuse.* attributes are
added so Langfuse shows inputs, outputs and agents nicely; other backends ignore them.

Text is sent with card numbers masked, like the copy in data/traces.db, but not encrypted: the
backend stores it. Deleting a conversation with plugaroo data doesn't delete it there.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache

from . import privacy

log = logging.getLogger(__name__)
MAX_TEXT = 20_000  # characters sent per input or output
KINDS = {  # our span kind: (OpenTelemetry operation, Langfuse observation type)
    "agent": ("invoke_agent", "agent"),
    "model": ("chat", "generation"),
    "tool": ("execute_tool", "tool"),
    "compact": ("compact", "span"),  # summarising a long chat; the model call inside is its own span
}
PROVIDERS = {"bedrock": "aws.bedrock", "claude": "anthropic", "openai": "openai", "gemini": "gcp.gemini",
             "deepseek": "deepseek"}  # gen_ai.provider.name values
_provider = None  # the OpenTelemetry TracerProvider, once set up


def enabled() -> bool:
    return bool(os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"))


@cache
def _tracer():
    """Set up the exporter once. None if it's off or the packages are missing."""
    if not enabled():
        return None
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        log.warning("OTEL_EXPORTER_OTLP_ENDPOINT is set but OpenTelemetry isn't installed: "
                    "pip install 'plugaroo[otel]'. Traces are only saved locally.")
        return None
    global _provider
    _provider = TracerProvider(  # sends what's left when the program exits
        resource=Resource.create({"service.name": os.getenv("OTEL_SERVICE_NAME", "agents")}))
    _provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))  # reads the OTEL_* settings
    return _provider.get_tracer("agents")


def flush() -> None:
    """Send everything recorded so far now, instead of in the next batch (spans go out every few
    seconds, and at exit)."""
    if _provider is not None:
        _provider.force_flush()


def _text(value: str) -> str:
    return privacy.mask_cards(value)[:MAX_TEXT]


@contextmanager
def exported(s) -> Iterator[None]:
    """Mirror one tracing.Span as an OpenTelemetry span. Spans opened inside become its children,
    across threads too (the agent copies the context into each tool thread)."""
    tracer = _tracer()
    if tracer is None:
        yield
        return
    from opentelemetry.trace import SpanKind, Status, StatusCode

    operation, observation = KINDS.get(s.kind, (s.kind, "span"))
    title = f"{operation} {s.agent if s.kind in ('agent', 'compact') else s.name}"
    requested = s.name  # for a model call: the model asked for (a refusal fallback may answer instead)
    kind = SpanKind.CLIENT if s.kind == "model" else SpanKind.INTERNAL
    with tracer.start_as_current_span(title, kind=kind, record_exception=False, set_status_on_exception=False) as o:
        try:
            yield
        finally:
            try:
                o.set_attributes(_attributes(s, operation, observation, requested))
                if s.kind == "model":
                    o.update_name(f"chat {s.name}")  # the model that answered, known only at the end
                if s.error:
                    o.set_status(Status(StatusCode.ERROR, s.error[:500]))
            except Exception:  # exporting must never break the chat
                log.exception("Could not export trace span")


def _attributes(s, operation: str, observation: str, requested: str) -> dict:
    attributes = {
        "gen_ai.operation.name": operation,
        "gen_ai.agent.name": s.agent,
        "gen_ai.conversation.id": s.conversation_id,
        "session.id": s.conversation_id,
        "langfuse.session.id": s.conversation_id,
        "langfuse.observation.type": observation,
        "app.trace_id": s.trace_id,  # the same message in plugaroo trace
    }
    if s.input:
        attributes["langfuse.observation.input"] = _text(s.input)
    if s.output:
        attributes["langfuse.observation.output"] = _text(s.output)
    if s.kind == "agent" and s.parent_id is None:  # the message itself
        attributes["langfuse.trace.name"] = s.agent
        attributes["langfuse.trace.input"] = _text(s.input)
        attributes["langfuse.trace.output"] = _text(s.output)
    if s.kind == "tool":
        attributes["gen_ai.tool.name"] = s.name
    if s.kind == "model":
        attributes |= {
            "gen_ai.request.model": requested,
            "gen_ai.response.model": s.name,
            "langfuse.observation.model.name": s.name,
            "gen_ai.usage.input_tokens": s.input_tokens + s.cache_read_tokens + s.cache_write_tokens,
            "gen_ai.usage.output_tokens": s.output_tokens,
            "gen_ai.usage.cache_read.input_tokens": s.cache_read_tokens,
            "gen_ai.usage.cache_creation.input_tokens": s.cache_write_tokens,
        }
        if s.provider:
            attributes["gen_ai.provider.name"] = PROVIDERS.get(s.provider, s.provider)
    if s.error:
        attributes["error.type"] = s.error.split(":")[0][:100]
    return attributes
