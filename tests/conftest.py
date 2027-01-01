from datetime import date

import pytest

from arxiv_digest.models import Paper, Summary


def make_paper(i: int) -> Paper:
    return Paper(
        arxiv_id=f"2612.0000{i}",
        title=f"Paper {i}",
        abstract=f"Abstract {i} with 42% gain.",
        authors=["Ada", "Alan", "Grace", "Linus"],
        published=date(2026, 12, 30),
        url=f"https://arxiv.org/abs/2612.0000{i}",
        categories=["cs.LG"],
    )


def make_summary(i: int) -> Summary:
    return Summary(
        tldr=f"TLDR {i}", contributions=[f"C{i}a", f"C{i}b"], why_it_matters=f"Matters {i}", tags=["llm", "eval"]
    )


class FakeGemini:
    """Stands in for genai.Client: returns the summary matching the paper title found in the prompt."""

    def __init__(self, fail_first=0, code=429):
        self.calls, self.fail_first, self.code = [], fail_first, code
        self.models = self

    def generate_content(self, model, contents, config):
        from types import SimpleNamespace

        from google.genai import errors

        self.calls.append(contents)
        if len(self.calls) <= self.fail_first:
            raise errors.APIError(self.code, {"error": {"code": self.code, "message": "fake", "status": "X"}})
        i = int(contents.split("Title: Paper ")[1].split()[0])
        return SimpleNamespace(parsed=make_summary(i))


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    """No real sleeping in tests: retries and the rate limiter return immediately."""
    from arxiv_digest import llm

    monkeypatch.setattr("arxiv_digest.llm.time.sleep", lambda s: None)
    monkeypatch.setattr(llm, "_limiter", llm.RateLimiter(rpm=0))


def make_digest(n: int = 2):
    from arxiv_digest.models import Digest, DigestItem

    return Digest(
        ["cs.LG", "cs.AI"], [DigestItem(make_paper(i), make_summary(i)) for i in range(1, n + 1)], date(2026, 12, 31)
    )


@pytest.fixture(autouse=True)
def isolated_cwd(tmp_path, monkeypatch):
    """Every test runs in an empty directory: a real ./arxiv-digest.toml or .cache/ in the repo is never read."""
    monkeypatch.chdir(tmp_path)
