"""Delivery channels: email (SMTP, HTML with a plain-text fallback) and Slack (incoming webhook). Errors are raised."""

import json
import os
import smtplib
import urllib.request
from email.message import EmailMessage

from opentelemetry import trace

from arxiv_digest.env import load_env
from arxiv_digest.models import Digest
from arxiv_digest.tracing import tracer

SLACK_MAX_BLOCKS = 50  # per message
SLACK_MAX_TEXT = 3000  # per section block


EMAIL_VARS = {
    "to_addr": "DESTINATION_ADDRESS",
    "from_addr": "EMAIL_ADDRESS",
    "password": "EMAIL_PASSWORD",
    "smtp_server": "SMTP_SERVER",
}


class DeliveryError(RuntimeError):
    pass


def email_config() -> dict:
    """SMTP settings from the environment (.env), read when an email is sent."""
    load_env()
    return {key: os.getenv(var) for key, var in EMAIL_VARS.items()} | {"smtp_port": int(os.getenv("SMTP_PORT", 587))}


def build_email(subject: str, text: str, html: str, from_addr: str, to_addr: str) -> EmailMessage:
    """multipart/alternative: clients show the HTML part, and fall back to the text part (Markdown here)."""
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = from_addr, to_addr, subject
    msg.set_content(text)
    msg.add_alternative(html, subtype="html")
    return msg


@tracer.start_as_current_span("deliver email")
def send_email(subject: str, text: str, html: str) -> str:
    config = email_config()
    missing = [var for key, var in EMAIL_VARS.items() if not config[key]]
    if missing:
        raise DeliveryError(f"email not configured, missing in .env: {', '.join(missing)}")
    msg = build_email(subject, text, html, config["from_addr"], config["to_addr"])
    try:
        with smtplib.SMTP(config["smtp_server"], config["smtp_port"], timeout=30) as server:
            server.starttls()
            try:
                server.login(config["from_addr"], config["password"])
            except (smtplib.SMTPAuthenticationError, smtplib.SMTPServerDisconnected) as err:
                # Gmail closes the connection on a normal account password: it wants a 16-character app password
                raise DeliveryError(
                    f"SMTP login refused, check EMAIL_PASSWORD (Gmail: an app password): {err}"
                ) from err
            server.send_message(msg)
    except (smtplib.SMTPException, OSError) as err:
        raise DeliveryError(f"email failed: {err}") from err
    return f"Email sent to {config['to_addr']}"


def _slack_escape(text: str) -> str:
    """Slack mrkdwn treats &, < and > as control characters."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def slack_messages(digest: Digest) -> list[dict]:
    """Block Kit payloads: a header, then one section per paper, split into messages of at most 50 blocks."""
    blocks = []
    for i, item in enumerate(digest.items, 1):
        p, s = item.paper, item.summary
        text = (
            f"*{i}. <{p.url}|{_slack_escape(p.title)}>*\n"
            f"*TL;DR* {_slack_escape(s.tldr)}\n"
            f"_Why it matters:_ {_slack_escape(s.why_it_matters)}\n"
            f"`{'` `'.join(_slack_escape(t) for t in s.tags)}`"
        )
        if item.score is not None:
            text += f"  ·  relevance {item.score:.2f} ({_slack_escape(item.interest or '')})"
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": text[:SLACK_MAX_TEXT]}})
    header = {"type": "header", "text": {"type": "plain_text", "text": digest.title[:150]}}
    per_message = SLACK_MAX_BLOCKS - 1
    chunks = [blocks[i : i + per_message] for i in range(0, len(blocks), per_message)] or [[]]
    # `text` is the fallback shown in notifications
    return [{"text": digest.title, "blocks": [header, *chunk]} for chunk in chunks]


def post_json(url: str, payload: dict) -> None:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            response.read()
    except OSError as err:  # URLError and HTTPError (non-2xx) are both OSErrors
        # never put the URL in the message: a webhook URL is a secret
        raise DeliveryError(f"webhook failed: {getattr(err, 'code', '')} {getattr(err, 'reason', err)}") from err


@tracer.start_as_current_span("deliver slack")
def post_slack(digest: Digest, url: str | None = None) -> str:
    load_env()
    url = url or os.getenv("SLACK_WEBHOOK_URL")
    if not url:
        raise DeliveryError("Slack not configured, missing in .env: SLACK_WEBHOOK_URL")
    messages = slack_messages(digest)
    trace.get_current_span().set_attribute("arxiv_digest.messages", len(messages))
    for message in messages:
        post_json(url, message)
    return f"Posted to Slack ({len(messages)} message{'s' if len(messages) > 1 else ''})"
