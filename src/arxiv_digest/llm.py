"""The only module that talks to Gemini: client, model choice, rate limiting and retries, structured calls."""

import logging
import os
import re
import threading
import time
from collections.abc import Callable
from contextlib import nullcontext
from functools import cache

from google import genai
from google.genai import errors, types
from opentelemetry import trace
from pydantic import BaseModel

from arxiv_digest.env import load_env
from arxiv_digest.tracing import OPERATION, PROVIDER, REQUEST_MODEL, record_usage, tracer

log = logging.getLogger(__name__)

# Override with GEMINI_MODEL (gemini-2.5-flash was retired for new API keys in late 2026)
DEFAULT_MODEL = "gemini-3.5-flash-lite"
# The free tier allows 15 requests per minute per model: stay under it by default
DEFAULT_RPM = 12
RETRYABLE = {429, 500, 502, 503, 504}
# Override with GEMINI_EMBED_MODEL. gemini-embedding-2 separated relevant papers better than gemini-embedding-001
DEFAULT_EMBED_MODEL = "gemini-embedding-2"
EMBED_DIM = 768
# The API takes at most 100 texts per request, and the free tier counts every text: 100 per minute per model
EMBED_BATCH = 50


def model() -> str:
    load_env()
    return os.getenv("GEMINI_MODEL", DEFAULT_MODEL)


def embed_model() -> str:
    load_env()
    return os.getenv("GEMINI_EMBED_MODEL", DEFAULT_EMBED_MODEL)


@cache
def get_client() -> genai.Client:
    """One client per process, created on first use (reads GEMINI_API_KEY from the environment or .env)."""
    load_env()
    return genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


class RateLimiter:
    """Spaces calls at least 60/rpm seconds apart, across all threads."""

    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm if rpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.interval
        if start > now:
            # A span of its own: in a trace, time spent waiting for the quota shows up as waiting, not as latency
            with tracer.start_as_current_span("rate limit wait", attributes={"arxiv_digest.wait_s": start - now}):
                time.sleep(start - now)


_limiter: RateLimiter | None = None
_limiter_lock = threading.Lock()


def rate_limiter() -> RateLimiter:
    """The process-wide limiter. Built under a lock: functools.cache is not atomic, and two threads calling it at the
    same time would each get their own limiter (seen in a real run: the first two calls went out together)."""
    global _limiter
    with _limiter_lock:
        if _limiter is None:
            load_env()
            _limiter = RateLimiter(float(os.getenv("GEMINI_RPM", DEFAULT_RPM)))
        return _limiter


def _suggested_delay(err: errors.APIError) -> float | None:
    """Gemini puts the wait it wants in the error details (RetryInfo.retryDelay, e.g. '9s')."""
    match = re.search(r"retryDelay'?\"?:\s*'?\"?(\d+(?:\.\d+)?)s", str(err))
    return float(match.group(1)) if match else None


def call[T](fn: Callable[[], T], retries: int = 4, limited: bool = True, span: str | None = None, **attributes) -> T:
    """Run one Gemini request with rate limiting; retry rate limits and server errors (not bad requests).

    The limiter spaces generation calls. Quotas are per model, so embedding calls skip it (limited=False): their
    quota counts texts, not calls, and the retry waits as long as a 429 asks.

    With `span`, every attempt gets its own CLIENT span, opened *after* the rate limit wait: the span's duration is the
    model's latency (what tracing backends aggregate), not the time spent queueing for the quota. A retried request
    shows as a failed attempt (error.type = status code), a "retry backoff" span, then the next attempt."""
    for attempt in range(retries + 1):
        if limited:
            rate_limiter().wait()
        attempt_span = (
            tracer.start_as_current_span(span, kind=trace.SpanKind.CLIENT, attributes=attributes)
            if span
            else nullcontext(trace.get_current_span())
        )
        with attempt_span as current:
            try:
                response = fn()
                if span:
                    record_usage(current, response)
                return response
            except errors.APIError as err:
                current.set_attribute("error.type", str(err.code))
                current.set_attribute("http.response.status_code", err.code)
                if err.code not in RETRYABLE or attempt == retries:
                    raise
                current.set_status(trace.StatusCode.ERROR, f"{err.code}, retried")
                # `err` is deleted when the except block ends: keep what the backoff needs
                code, delay = err.code, _suggested_delay(err) or 2**attempt
        log.warning("Gemini error %s, retry %d/%d in %.0fs", code, attempt + 1, retries, delay)
        backoff = {
            "http.response.status_code": code,
            "arxiv_digest.attempt": attempt + 1,
            "arxiv_digest.wait_s": delay,
        }
        with tracer.start_as_current_span("retry backoff", attributes=backoff):
            time.sleep(delay)
    raise AssertionError("unreachable")


def generate_structured(prompt: str, schema: type[BaseModel], client=None, temperature: float = 0.3):
    """Ask Gemini for JSON matching `schema` and return the parsed object."""
    client, name = client or get_client(), model()
    config = types.GenerateContentConfig(
        temperature=temperature,
        response_mime_type="application/json",
        response_schema=schema,
        thinking_config=types.ThinkingConfig(thinking_level="minimal"),
    )
    attributes = {
        **PROVIDER,
        OPERATION: "generate_content",
        REQUEST_MODEL: name,
        "gen_ai.request.temperature": temperature,
        "gen_ai.output.type": "json",
    }
    response = call(
        lambda: client.models.generate_content(model=name, contents=prompt, config=config),
        span=f"generate_content {name}",
        **attributes,
    )
    if not isinstance(response.parsed, schema):
        raise ValueError(f"Gemini did not return a valid {schema.__name__}")
    return response.parsed


def embed(texts: list[str], client=None) -> list[list[float]]:
    """One embedding per text, in order, in batches of EMBED_BATCH."""
    client, name = client or get_client(), embed_model()
    config = types.EmbedContentConfig(output_dimensionality=EMBED_DIM)
    attributes = {
        **PROVIDER,
        OPERATION: "embeddings",
        REQUEST_MODEL: name,
        "gen_ai.embeddings.dimension.count": EMBED_DIM,
    }
    vectors = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start : start + EMBED_BATCH]
        # A list of plain strings is embedded as ONE input by gemini-embedding-2 (one vector back): wrap each text
        contents = [types.Content(parts=[types.Part(text=text)]) for text in batch]
        response = call(
            lambda: client.models.embed_content(model=name, contents=contents, config=config),
            limited=False,
            span=f"embeddings {name}",
            **attributes,
            **{"arxiv_digest.batch_size": len(batch)},
        )
        if len(response.embeddings) != len(batch):
            raise ValueError(f"asked for {len(batch)} embeddings, got {len(response.embeddings)}")
        vectors += [e.values for e in response.embeddings]
    return vectors
