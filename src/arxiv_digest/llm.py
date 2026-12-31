"""The only module that talks to Gemini: client, model choice, rate limiting and retries, structured calls."""

import logging
import os
import re
import threading
import time
from collections.abc import Callable
from functools import cache

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

log = logging.getLogger(__name__)

# Override with GEMINI_MODEL (gemini-2.5-flash was retired for new API keys in late 2026)
DEFAULT_MODEL = "gemini-3.5-flash-lite"
# The free tier allows 15 requests per minute per model: stay under it by default
DEFAULT_RPM = 12
RETRYABLE = {429, 500, 502, 503, 504}


def model() -> str:
    load_dotenv()
    return os.getenv("GEMINI_MODEL", DEFAULT_MODEL)


@cache
def get_client() -> genai.Client:
    """One client per process, created on first use (reads GEMINI_API_KEY from the environment or .env)."""
    load_dotenv()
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
            time.sleep(start - now)


_limiter: RateLimiter | None = None
_limiter_lock = threading.Lock()


def rate_limiter() -> RateLimiter:
    """The process-wide limiter. Built under a lock: functools.cache is not atomic, and two threads calling it at the
    same time would each get their own limiter (seen in a real run: the first two calls went out together)."""
    global _limiter
    with _limiter_lock:
        if _limiter is None:
            load_dotenv()
            _limiter = RateLimiter(float(os.getenv("GEMINI_RPM", DEFAULT_RPM)))
        return _limiter


def _suggested_delay(err: errors.APIError) -> float | None:
    """Gemini puts the wait it wants in the error details (RetryInfo.retryDelay, e.g. '9s')."""
    match = re.search(r"retryDelay'?\"?:\s*'?\"?(\d+(?:\.\d+)?)s", str(err))
    return float(match.group(1)) if match else None


def call[T](fn: Callable[[], T], retries: int = 4) -> T:
    """Run one Gemini request with rate limiting; retry rate limits and server errors (not bad requests)."""
    for attempt in range(retries + 1):
        rate_limiter().wait()
        try:
            return fn()
        except errors.APIError as err:
            if err.code not in RETRYABLE or attempt == retries:
                raise
            delay = _suggested_delay(err) or 2**attempt
            log.warning("Gemini error %s, retry %d/%d in %.0fs", err.code, attempt + 1, retries, delay)
            time.sleep(delay)
    raise AssertionError("unreachable")


def generate_structured(prompt: str, schema: type[BaseModel], client=None, temperature: float = 0.3):
    """Ask Gemini for JSON matching `schema` and return the parsed object."""
    client = client or get_client()
    config = types.GenerateContentConfig(
        temperature=temperature,
        response_mime_type="application/json",
        response_schema=schema,
        thinking_config=types.ThinkingConfig(thinking_level="minimal"),
    )
    response = call(lambda: client.models.generate_content(model=model(), contents=prompt, config=config))
    if not isinstance(response.parsed, schema):
        raise ValueError(f"Gemini did not return a valid {schema.__name__}")
    return response.parsed
