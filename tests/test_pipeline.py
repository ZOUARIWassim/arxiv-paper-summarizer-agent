"""Tests with Gemini, arXiv and SMTP faked: no API key, network or email account needed."""

from datetime import datetime
from types import SimpleNamespace

import pytest

import main
from agents.email_sender import EmailSender
from agents.search_agent import PaperFetcher
from tools import emailer, fetcher
from tools.fetcher import fetch_papers
from tools.summarizer import summarize


class FakeModels:
    def __init__(self, text):
        self.text, self.calls = text, []

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "tools": config.tools})
        return SimpleNamespace(text=self.text, candidates=["<raw candidate objects>"])


def fake_client(text="Digest of 3 papers"):
    return SimpleNamespace(models=FakeModels(text))


def test_search_agent_returns_text_not_candidates():
    """Regression: run() used to return response.candidates, which crashed the email step."""
    client = fake_client("Digest of 3 papers")
    assert PaperFetcher(client).run("Search and summarize ...") == "Digest of 3 papers"
    assert client.models.calls[0]["tools"] == [fetch_papers, summarize]


def test_search_agent_raises_on_empty_answer():
    with pytest.raises(RuntimeError):
        PaperFetcher(fake_client(text=None)).run("goal")


def test_pipeline_passes_the_digest_into_the_email_prompt():
    client = fake_client("Digest of 3 papers")
    summary = PaperFetcher(client).run("goal")
    EmailSender(client, send=main.preview_email).run(summary)
    email_call = client.models.calls[1]
    assert "Digest of 3 papers" in email_call["contents"]
    assert "{{summary}}" not in email_call["contents"]
    assert email_call["tools"] == [main.preview_email]


def test_preview_email_does_not_send(capsys):
    assert "not sent" in main.preview_email("Weekly ML digest", "Body")
    assert "Subject: Weekly ML digest" in capsys.readouterr().out


def test_fetch_papers_maps_arxiv_results(monkeypatch):
    result = SimpleNamespace(
        title=" A Paper \n",
        summary=" An abstract. ",
        authors=[SimpleNamespace(name="Ada"), SimpleNamespace(name="Alan")],
        published=datetime(2026, 12, 1, 9, 30),
        entry_id="http://arxiv.org/abs/2612.00001v1",
    )
    seen = {}

    class FakeClient:
        def results(self, search):
            seen["query"], seen["max_results"] = search.query, search.max_results
            return [result]

    monkeypatch.setattr(fetcher.arxiv, "Client", FakeClient)
    papers = fetch_papers("cat:cs.LG", 1)
    assert seen == {"query": "cat:cs.LG", "max_results": 1}
    assert papers == [
        {
            "title": "A Paper",
            "abstract": "An abstract.",
            "authors": ["Ada", "Alan"],
            "published": "2026-12-01",
            "url": "http://arxiv.org/abs/2612.00001v1",
        }
    ]


def test_send_email_requires_configuration(monkeypatch):
    monkeypatch.setattr(emailer, "load_dotenv", lambda: None)
    for var in ["DESTINATION_ADDRESS", "EMAIL_ADDRESS", "EMAIL_PASSWORD", "SMTP_SERVER"]:
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(ValueError):
        emailer.send_email("Subject", "Body")


def test_send_email_uses_starttls_and_login(monkeypatch):
    monkeypatch.setattr(emailer, "load_dotenv", lambda: None)
    env = {
        "DESTINATION_ADDRESS": "to@example.com",
        "EMAIL_ADDRESS": "me@example.com",
        "EMAIL_PASSWORD": "app-password",
        "SMTP_SERVER": "smtp.example.com",
        "SMTP_PORT": "587",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    events = []

    class FakeSMTP:
        def __init__(self, server, port):
            events.append(("connect", server, port))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def starttls(self):
            events.append(("starttls",))

        def login(self, user, password):
            events.append(("login", user))

        def send_message(self, msg):
            events.append(("send", msg["To"], msg["Subject"]))

    monkeypatch.setattr(emailer.smtplib, "SMTP", FakeSMTP)
    assert emailer.send_email("Digest", "Body") == "Email successfully sent to to@example.com"
    assert events == [
        ("connect", "smtp.example.com", 587),
        ("starttls",),
        ("login", "me@example.com"),
        ("send", "to@example.com", "Digest"),
    ]
