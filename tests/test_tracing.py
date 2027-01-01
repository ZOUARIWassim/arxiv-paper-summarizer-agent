from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from conftest import make_digest
from google.genai import errors
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from test_rank import FakeBoth, paper

from arxiv_digest import cli, deliver, llm, pipeline, tracing
from arxiv_digest.models import Summary
from arxiv_digest.tracing import tracer

EXPORTER = InMemorySpanExporter()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(EXPORTER))
trace.set_tracer_provider(_provider)  # once per process: the modules' tracers are proxies that pick it up


@pytest.fixture
def spans():
    EXPORTER.clear()
    yield lambda: {span.name: span for span in EXPORTER.get_finished_spans()}
    EXPORTER.clear()


def test_a_ranked_digest_is_one_trace_even_across_worker_threads(monkeypatch, spans):
    monkeypatch.setattr(pipeline, "fetch_latest", lambda c, n: [paper(i, "video") for i in range(1, 5)])
    with tracer.start_as_current_span("digest"):
        pipeline.run_digest(["cs.LG"], 3, interests=["video"], client=FakeBoth(), exclude={"2701.00004"})
    finished = EXPORTER.get_finished_spans()
    assert len({span.context.trace_id for span in finished}) == 1  # a single trace
    by_name = spans()
    root = by_name["digest"]
    assert by_name["rank"].parent.span_id == root.context.span_id
    assert by_name["summarize"].parent.span_id == root.context.span_id
    per_paper = [s for s in finished if s.name == "summarize paper"]
    assert len(per_paper) == 3  # run in the thread pool, still children of "summarize"
    assert {s.parent.span_id for s in per_paper} == {by_name["summarize"].context.span_id}
    assert root.attributes["arxiv_digest.already_sent"] == 1
    assert by_name["summarize"].attributes["arxiv_digest.summary_cache_hits"] == 0


def test_without_passing_the_context_worker_spans_start_new_traces(spans):
    """The bug `in_current_context` fixes: thread pools do not carry the OpenTelemetry context."""

    def work(_):
        with tracer.start_as_current_span("in worker"):
            pass

    with tracer.start_as_current_span("parent") as parent:
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(work, range(2)))
            list(pool.map(tracing.in_current_context(work), range(2)))
    workers = [s for s in EXPORTER.get_finished_spans() if s.name == "in worker"]
    orphans = [s for s in workers if s.context.trace_id != parent.get_span_context().trace_id]
    assert len(orphans) == 2 and all(s.parent is None for s in orphans)


class UsageGemini:
    """A response with the fields Gemini really returns."""

    def __init__(self):
        self.models = self

    def generate_content(self, model, contents, config):
        return SimpleNamespace(
            parsed=Summary(tldr="t", contributions=["c"], why_it_matters="w", tags=["x"]),
            model_version="gemini-3.5-flash-lite-001",
            candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="STOP"))],
            usage_metadata=SimpleNamespace(prompt_token_count=180, candidates_token_count=95, thoughts_token_count=0),
        )


def test_gemini_calls_follow_the_genai_semantic_conventions(spans):
    llm.generate_structured("prompt", Summary, client=UsageGemini())
    (span,) = [s for s in EXPORTER.get_finished_spans() if s.name.startswith("generate_content ")]
    assert span.name == f"generate_content {llm.model()}" and span.kind == trace.SpanKind.CLIENT
    a = span.attributes
    assert a["gen_ai.provider.name"] == "gcp.gemini" and a["gen_ai.operation.name"] == "generate_content"
    assert a["gen_ai.request.model"] == llm.model() and a["gen_ai.response.model"] == "gemini-3.5-flash-lite-001"
    assert a["gen_ai.usage.input_tokens"] == 180 and a["gen_ai.usage.output_tokens"] == 95
    assert a["gen_ai.usage.reasoning_output_tokens"] == 0 and a["gen_ai.output.type"] == "json"
    assert tuple(a["gen_ai.response.finish_reasons"]) == ("stop",)


def test_embedding_spans_one_per_batch(spans):
    from test_rank import FakeEmbedder

    llm.embed([f"t{i}" for i in range(70)], client=FakeEmbedder())
    batches = [s for s in EXPORTER.get_finished_spans() if s.name.startswith("embeddings ")]
    assert [s.attributes["arxiv_digest.batch_size"] for s in batches] == [50, 20]
    assert batches[0].attributes["gen_ai.operation.name"] == "embeddings"
    assert batches[0].attributes["gen_ai.embeddings.dimension.count"] == 768


def test_each_attempt_is_a_span_and_waiting_is_not_latency(spans):
    from conftest import FakeGemini

    with tracer.start_as_current_span("summarize paper"):
        llm.generate_structured("Title: Paper 1\n", Summary, client=FakeGemini(fail_first=1, code=503))
    finished = EXPORTER.get_finished_spans()
    attempts = [s for s in finished if s.name == f"generate_content {llm.model()}"]
    assert [s.attributes.get("error.type") for s in attempts] == ["503", None]  # failed attempt, then success
    assert attempts[0].status.status_code == trace.StatusCode.ERROR
    parent = spans()["summarize paper"].context.span_id
    backoff = spans()["retry backoff"]
    assert {s.parent.span_id for s in [*attempts, backoff]} == {parent}  # siblings: the wait is not in the attempt
    assert attempts[0].end_time <= backoff.start_time and backoff.end_time <= attempts[1].start_time


def test_a_failed_request_records_the_error_type(spans):
    from conftest import FakeGemini

    with pytest.raises(errors.APIError):
        llm.generate_structured("Title: Paper 1\n", Summary, client=FakeGemini(fail_first=1, code=400))
    call = spans()[f"generate_content {llm.model()}"]
    assert call.attributes["error.type"] == "400" and call.status.status_code == trace.StatusCode.ERROR


def test_waiting_for_the_rate_limit_is_its_own_span(monkeypatch, spans):
    clock = {"t": 50.0}
    monkeypatch.setattr("arxiv_digest.llm.time.monotonic", lambda: clock["t"])
    limiter = llm.RateLimiter(rpm=12)
    limiter.wait()  # first call: no wait
    limiter.wait()
    assert spans()["rate limit wait"].attributes["arxiv_digest.wait_s"] == 5.0


def test_the_rate_limit_wait_happens_before_the_request_span(monkeypatch, spans):
    from conftest import FakeGemini

    clock = {"t": 50.0}
    monkeypatch.setattr("arxiv_digest.llm.time.monotonic", lambda: clock["t"])
    monkeypatch.setattr(llm, "_limiter", llm.RateLimiter(rpm=12))
    with tracer.start_as_current_span("summarize paper"):
        for _ in range(2):
            llm.generate_structured("Title: Paper 1\n", Summary, client=FakeGemini())
    wait = spans()["rate limit wait"]
    assert wait.parent.span_id == spans()["summarize paper"].context.span_id  # not inside generate_content


def test_cli_root_span_is_an_error_when_delivery_fails(monkeypatch, spans):
    monkeypatch.setattr(cli, "run_digest", lambda *a, **k: make_digest())
    monkeypatch.setattr(deliver, "load_env", lambda: None)
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    assert cli.main(["digest", "--slack"]) == 1
    by_name = spans()
    root = by_name["digest"]
    assert root.status.status_code == trace.StatusCode.ERROR and root.attributes["process.exit.code"] == 1
    assert by_name["deliver slack"].parent.span_id == root.context.span_id
    assert any(e.name == "exception" for e in root.events)


def test_tracing_is_off_without_an_exporter(monkeypatch):
    for var in ["OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "OTEL_TRACES_EXPORTER"]:
        monkeypatch.delenv(var, raising=False)
    assert tracing.setup_tracing() is False


def test_tracing_is_on_with_an_endpoint(monkeypatch):
    installed = []
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
    monkeypatch.setattr(tracing.trace, "set_tracer_provider", installed.append)
    monkeypatch.setattr(tracing.atexit, "register", lambda fn: None)
    assert tracing.setup_tracing() is True
    assert installed[0].resource.attributes["service.name"] == "arxiv-digest"
