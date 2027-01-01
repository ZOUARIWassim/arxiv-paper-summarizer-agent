"""Render a Digest with Jinja templates: Markdown, HTML page, RSS feed, HTML email. Same data, one template each."""

from datetime import UTC, datetime, time
from email.utils import format_datetime
from pathlib import Path

from jinja2 import Environment, PackageLoader, StrictUndefined, select_autoescape

from arxiv_digest.models import Digest
from arxiv_digest.tracing import tracer

TEMPLATES = {
    "markdown": "digest.md.j2",
    "html": "digest.html.j2",
    "rss": "feed.xml.j2",
    "email": "email.html.j2",
}
SUFFIXES = {".md": "markdown", ".html": "html", ".xml": "rss", ".rss": "rss"}


def authors(names: list[str], limit: int = 3) -> str:
    return ", ".join(names[:limit]) + (" et al." if len(names) > limit else "")


def rfc822(day) -> str:
    """RSS dates are RFC 822 ('Wed, 30 Dec 2026 00:00:00 +0000'), not ISO 8601."""
    return format_datetime(datetime.combine(day, time(), tzinfo=UTC))


env = Environment(
    loader=PackageLoader("arxiv_digest", "templates"),
    # Escape titles and abstracts in HTML and XML (a "<" in a title must not break the page); never in Markdown
    autoescape=select_autoescape(["html.j2", "xml.j2"], default_for_string=False, default=False),
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=True,
)
env.filters.update(authors=authors, rfc822=rfc822)


def render(
    digest: Digest, fmt: str, site_url: str = "https://github.com/ZOUARIWassim/arxiv-paper-summarizer-agent"
) -> str:
    if fmt not in TEMPLATES:
        raise ValueError(f"unknown format {fmt!r}, expected one of {', '.join(TEMPLATES)}")
    with tracer.start_as_current_span("render", attributes={"arxiv_digest.format": fmt}):
        return env.get_template(TEMPLATES[fmt]).render(digest=digest, site_url=site_url)


def format_for(path: Path) -> str:
    """The format to write to `path`, from its suffix (digest.md, digest.html, feed.xml)."""
    try:
        return SUFFIXES[path.suffix.lower()]
    except KeyError:
        raise ValueError(f"{path}: unknown suffix, expected one of {', '.join(SUFFIXES)}") from None
