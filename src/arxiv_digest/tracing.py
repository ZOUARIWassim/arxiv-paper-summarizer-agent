"""OpenTelemetry tracing. The package depends on the API only (a no-op by itself); `pip install arxiv-digest[otel]`
adds the SDK and the OTLP exporter. Tracing starts only when an exporter is configured with the standard variables:
OTEL_EXPORTER_OTLP_ENDPOINT (e.g. http://localhost:4318 for a local Jaeger) or OTEL_TRACES_EXPORTER=console."""

import atexit
import logging
import os
from collections.abc import Callable
from typing import Any

from opentelemetry import context, trace

from arxiv_digest import __version__

log = logging.getLogger(__name__)
tracer = trace.get_tracer("arxiv_digest", __version__)

# GenAI semantic conventions (development status: names from opentelemetry-semantic-conventions 0.67b)
PROVIDER = {"gen_ai.provider.name": "gcp.gemini"}  # the Gemini API (AI Studio), not Vertex AI
OPERATION = "gen_ai.operation.name"
REQUEST_MODEL = "gen_ai.request.model"
RESPONSE_MODEL = "gen_ai.response.model"
USAGE = {  # Gemini usage_metadata field -> semantic convention attribute
    "prompt_token_count": "gen_ai.usage.input_tokens",
    "candidates_token_count": "gen_ai.usage.output_tokens",
    "thoughts_token_count": "gen_ai.usage.reasoning_output_tokens",
    "cached_content_token_count": "gen_ai.usage.cache_read.input_tokens",
}


def setup_tracing() -> bool:
    """Install the SDK tracer provider if an exporter is configured. Returns whether tracing is on."""
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    console = os.getenv("OTEL_TRACES_EXPORTER") == "console"
    if not (endpoint or console):
        return False
    try:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
    except ImportError:
        log.warning("OTEL_* is set but the SDK is missing: pip install 'arxiv-digest[otel]'")
        return False
    if console:
        exporter = ConsoleSpanExporter()
    else:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        except ImportError:
            log.warning(
                "OTEL_EXPORTER_OTLP_ENDPOINT is set but the exporter is missing: pip install 'arxiv-digest[otel]'"
            )
            return False
        exporter = OTLPSpanExporter()  # reads the endpoint, headers and timeout from the OTEL_* variables
    # OTEL_SERVICE_NAME and OTEL_RESOURCE_ATTRIBUTES still apply: Resource.create merges them over these defaults
    resource = Resource.create({"service.name": "arxiv-digest", "service.version": __version__})
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    atexit.register(provider.shutdown)  # a CLI exits fast: flush the batch before the process ends
    return True


def record_usage(span: trace.Span, response: Any) -> None:
    """Model and token counts from a Gemini response, when it has them (fakes and some endpoints do not)."""
    if model := getattr(response, "model_version", None):
        span.set_attribute(RESPONSE_MODEL, model)
    reasons = [
        c.finish_reason for c in getattr(response, "candidates", None) or [] if getattr(c, "finish_reason", None)
    ]
    if reasons:
        span.set_attribute("gen_ai.response.finish_reasons", [getattr(r, "name", str(r)).lower() for r in reasons])
    usage = getattr(response, "usage_metadata", None)
    for field, attribute in USAGE.items():
        value = getattr(usage, field, None)
        if isinstance(value, int):
            span.set_attribute(attribute, value)


def in_current_context[T](fn: Callable[..., T]) -> Callable[..., T]:
    """Wrap `fn` to run in the caller's context. Thread pools do not carry the OpenTelemetry context over: without
    this, spans created in a worker thread start new traces instead of joining the current one."""
    parent = context.get_current()

    def run(*args, **kwargs):
        token = context.attach(parent)
        try:
            return fn(*args, **kwargs)
        finally:
            context.detach(token)

    return run
