import json
import xml.etree.ElementTree as ET
from email import message_from_bytes, policy
from pathlib import Path

import pytest
from conftest import make_digest

from arxiv_digest import cli, deliver
from arxiv_digest.deliver import DeliveryError
from arxiv_digest.render import format_for, render


def test_markdown_digest():
    md = render(make_digest(), "markdown")
    assert md.startswith(
        "# arXiv digest · cs.LG, cs.AI · 2026-12-31\n\n## 1. [Paper 1](https://arxiv.org/abs/2612.00001)\n"
    )
    assert "*Ada, Alan, Grace et al. · 2026-12-30 · llm, eval*" in md
    assert "**TL;DR** TLDR 1\n\n- C1a\n- C1b\n\n**Why it matters:** Matters 1\n" in md
    assert "## 2. [Paper 2]" in md


def test_html_escapes_titles_but_markdown_does_not():
    digest = make_digest(1)
    object.__setattr__(digest.items[0].paper, "title", "Attention <script>alert(1)</script> & more")
    html = render(digest, "html")
    assert "<script>alert" not in html and "&lt;script&gt;" in html and "&amp; more" in html
    assert "<script>alert(1)</script> & more" in render(digest, "markdown")


def test_rss_is_valid_xml_with_one_item_per_paper():
    digest = make_digest(3)
    object.__setattr__(digest.items[0].paper, "title", "Q&A <models>")
    channel = ET.fromstring(render(digest, "rss")).find("channel")
    items = channel.findall("item")
    assert [i.findtext("guid") for i in items] == [f"https://arxiv.org/abs/2612.0000{i}" for i in (1, 2, 3)]
    assert items[0].findtext("title") == "Q&A <models>"
    assert items[0].findtext("pubDate") == "Wed, 30 Dec 2026 00:00:00 +0000"
    assert [c.text for c in items[0].findall("category")] == ["llm", "eval"]


def test_email_html_and_page_contain_every_paper():
    for fmt in ("html", "email"):
        out = render(make_digest(3), fmt)
        assert all(f"https://arxiv.org/abs/2612.0000{i}" in out for i in (1, 2, 3))


def test_unknown_format_and_suffix():
    with pytest.raises(ValueError):
        render(make_digest(), "pdf")
    assert format_for(Path("site/feed.xml")) == "rss" and format_for(Path("d.HTML")) == "html"
    with pytest.raises(ValueError):
        format_for(Path("digest.txt"))


class FakeSMTP:
    sent = []

    def __init__(self, host, port, timeout):
        self.host = host

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def starttls(self):
        pass

    def login(self, user, password):
        pass

    def send_message(self, msg):
        FakeSMTP.sent.append(msg)


@pytest.fixture
def smtp_env(monkeypatch):
    monkeypatch.setattr(deliver, "load_dotenv", lambda: None)
    for var, value in {
        "DESTINATION_ADDRESS": "me@example.com",
        "EMAIL_ADDRESS": "bot@example.com",
        "EMAIL_PASSWORD": "secret",
        "SMTP_SERVER": "smtp.example.com",
    }.items():
        monkeypatch.setenv(var, value)
    FakeSMTP.sent = []
    monkeypatch.setattr(deliver.smtplib, "SMTP", FakeSMTP)


def test_email_is_multipart_with_text_and_html(smtp_env):
    digest = make_digest()
    deliver.send_email(digest.title, render(digest, "markdown"), render(digest, "email"))
    msg = message_from_bytes(FakeSMTP.sent[0].as_bytes(), policy=policy.default)
    assert msg.get_content_type() == "multipart/alternative"
    assert [part.get_content_type() for part in msg.get_payload()] == ["text/plain", "text/html"]
    assert msg["Subject"] == digest.title and msg["To"] == "me@example.com"


def test_email_requires_configuration(monkeypatch):
    monkeypatch.setattr(deliver, "load_dotenv", lambda: None)
    for var in ["DESTINATION_ADDRESS", "EMAIL_ADDRESS", "EMAIL_PASSWORD", "SMTP_SERVER"]:
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(DeliveryError, match="DESTINATION_ADDRESS"):
        deliver.send_email("Subject", "Body", "<p>Body</p>")


def test_slack_blocks_escape_text_and_split_at_50_blocks():
    digest = make_digest(1)
    object.__setattr__(digest.items[0].paper, "title", "A <b> & C")
    (message,) = deliver.slack_messages(digest)
    assert message["blocks"][0]["type"] == "header"
    assert "<https://arxiv.org/abs/2612.00001|A &lt;b&gt; &amp; C>" in message["blocks"][1]["text"]["text"]

    big = make_digest(60)
    messages = deliver.slack_messages(big)
    assert [len(m["blocks"]) for m in messages] == [50, 12]  # header + 49 papers, header + 11 papers


def test_post_slack_sends_json_and_hides_the_url_on_errors(monkeypatch):
    import urllib.error

    posted = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b"ok"

    def fake_urlopen(request, timeout):
        posted.append((request.full_url, json.loads(request.data)))
        return Response()

    monkeypatch.setattr(deliver.urllib.request, "urlopen", fake_urlopen)
    assert deliver.post_slack(make_digest(), url="https://hooks.slack.com/services/T/B/SECRET").startswith("Posted")
    assert posted[0][1]["blocks"][1]["type"] == "section"

    def failing(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 404, "no_service", {}, None)

    monkeypatch.setattr(deliver.urllib.request, "urlopen", failing)
    with pytest.raises(DeliveryError) as err:
        deliver.post_slack(make_digest(), url="https://hooks.slack.com/services/T/B/SECRET")
    assert "404" in str(err.value) and "SECRET" not in str(err.value)


def test_cli_writes_every_requested_format(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "run_digest", lambda *a, **k: make_digest())
    out = [tmp_path / "digest.md", tmp_path / "site" / "index.html", tmp_path / "site" / "feed.xml"]
    assert cli.main(["digest", *[arg for path in out for arg in ("--out", str(path))]]) == 0
    assert out[0].read_text().startswith("# arXiv digest")
    assert out[1].read_text().startswith("<!DOCTYPE html>")
    ET.parse(out[2])


def test_cli_rejects_unknown_suffix_before_calling_gemini(monkeypatch):
    monkeypatch.setattr(cli, "run_digest", lambda *a, **k: pytest.fail("should not run"))
    with pytest.raises(SystemExit):
        cli.main(["digest", "--out", "digest.pdf"])


def test_cli_returns_1_when_delivery_fails(monkeypatch, capsys):
    monkeypatch.setattr(cli, "run_digest", lambda *a, **k: make_digest())
    monkeypatch.setattr(deliver, "load_dotenv", lambda: None)
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    assert cli.main(["digest", "--slack"]) == 1
    assert "SLACK_WEBHOOK_URL" in capsys.readouterr().err


def test_email_login_refused_points_to_the_app_password(smtp_env, monkeypatch):
    def refuse(self, user, password):
        raise deliver.smtplib.SMTPServerDisconnected("Connection unexpectedly closed")

    monkeypatch.setattr(FakeSMTP, "login", refuse)
    with pytest.raises(DeliveryError, match="app password"):
        deliver.send_email("Subject", "Body", "<p>Body</p>")
