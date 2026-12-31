from datetime import datetime
from types import SimpleNamespace

import pytest
from conftest import FakeGemini, make_paper, make_summary
from google.genai import errors

from arxiv_digest import agent, emailer, fetch, llm
from arxiv_digest.models import Summary
from arxiv_digest.pipeline import DigestItem, to_markdown
from arxiv_digest.summarize import SummaryCache, summarize_all


def arxiv_result(short_id, title="A  Paper\n Title"):
    return SimpleNamespace(
        get_short_id=lambda: short_id,
        title=title,
        summary=" An\nabstract. ",
        authors=[SimpleNamespace(name="Ada")],
        published=datetime(2026, 12, 30, 9),
        categories=["cs.LG", "cs.AI"],
    )


def test_fetch_builds_category_query_and_drops_versions_and_duplicates():
    seen = {}

    class FakeArxiv:
        def results(self, search):
            seen["query"], seen["max"] = search.query, search.max_results
            return [arxiv_result("2612.11111v2"), arxiv_result("2612.11111v1"), arxiv_result("2612.22222v1")]

    papers = fetch.fetch_latest(["cs.LG", "cs.AI"], 3, client=FakeArxiv())
    assert seen == {"query": "cat:cs.LG OR cat:cs.AI", "max": 3}
    assert [p.arxiv_id for p in papers] == ["2612.11111", "2612.22222"]
    assert papers[0].url == "https://arxiv.org/abs/2612.11111"
    assert papers[0].title == "A Paper Title" and papers[0].abstract == "An abstract."


def test_structured_call_retries_rate_limits():
    client = FakeGemini(fail_first=2, code=429)
    prompt = "Title: Paper 1\n..."
    assert llm.generate_structured(prompt, Summary, client=client) == make_summary(1)
    assert len(client.calls) == 3


def test_structured_call_does_not_retry_bad_requests():
    client = FakeGemini(fail_first=1, code=400)
    with pytest.raises(errors.APIError):
        llm.generate_structured("Title: Paper 1", Summary, client=client)
    assert len(client.calls) == 1


def test_summaries_keep_paper_order_and_use_the_cache(tmp_path):
    papers = [make_paper(i) for i in range(1, 6)]
    client = FakeGemini()
    first = summarize_all(papers, cache=SummaryCache(tmp_path), workers=4, client=client)
    assert [s.tldr for s in first] == [f"TLDR {i}" for i in range(1, 6)]  # order kept despite parallel calls
    assert len(client.calls) == 5

    again = summarize_all(papers, cache=SummaryCache(tmp_path), client=client)
    assert again == first and len(client.calls) == 5  # all from cache, no new Gemini call


def test_prompt_contains_title_and_abstract_only_from_the_paper():
    client = FakeGemini()
    summarize_all([make_paper(3)], client=client)
    assert "Title: Paper 3" in client.calls[0] and "Abstract 3 with 42% gain." in client.calls[0]


def test_markdown_digest():
    md = to_markdown([DigestItem(make_paper(1), make_summary(1))])
    assert "## 1. [Paper 1](https://arxiv.org/abs/2612.00001)" in md
    assert "Ada, Alan, Grace et al." in md and "**TL;DR** TLDR 1" in md and "- C1a" in md


def test_ask_uses_the_chat_api_with_both_tools():
    created = {}

    class FakeChat:
        def send_message(self, request):
            created["request"] = request
            return SimpleNamespace(text="Here are 3 papers…")

    class FakeChats:
        def create(self, model, config):
            created["tools"] = config.tools
            return FakeChat()

    assert agent.ask("find papers", client=SimpleNamespace(chats=FakeChats())) == "Here are 3 papers…"
    assert created["tools"] == [agent.search_arxiv, agent.summarize_abstract]


def test_send_email_requires_configuration(monkeypatch):
    monkeypatch.setattr(emailer, "load_dotenv", lambda: None)
    for var in ["DESTINATION_ADDRESS", "EMAIL_ADDRESS", "EMAIL_PASSWORD", "SMTP_SERVER"]:
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(ValueError):
        emailer.send_email("Subject", "Body")


def test_retry_uses_the_delay_suggested_by_gemini(monkeypatch):
    waits = []
    monkeypatch.setattr("arxiv_digest.llm.time.sleep", waits.append)
    err = errors.APIError(429, {"error": {"code": 429, "message": "quota", "details": [{"retryDelay": "9s"}]}})
    attempts = iter([err, "ok"])

    def flaky():
        result = next(attempts)
        if isinstance(result, Exception):
            raise result
        return result

    assert llm.call(flaky) == "ok"
    assert 9.0 in waits


def test_rate_limiter_spaces_calls(monkeypatch):
    clock = {"t": 100.0}
    slept = []
    monkeypatch.setattr("arxiv_digest.llm.time.monotonic", lambda: clock["t"])
    monkeypatch.setattr("arxiv_digest.llm.time.sleep", slept.append)
    limiter = llm.RateLimiter(rpm=12)  # one call every 5 s
    for _ in range(3):
        limiter.wait()
    assert slept == [5.0, 10.0]


def test_one_rate_limiter_even_when_threads_ask_at_the_same_time(monkeypatch):
    import threading

    monkeypatch.setattr(llm, "_limiter", None)
    barrier, seen = threading.Barrier(8), []

    def grab():
        barrier.wait()
        seen.append(id(llm.rate_limiter()))

    threads = [threading.Thread(target=grab) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(seen)) == 1
