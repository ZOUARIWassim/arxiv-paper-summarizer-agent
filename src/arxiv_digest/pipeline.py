"""Deterministic digest: fetch the newest papers, then summarize each one."""

from dataclasses import dataclass
from pathlib import Path

from arxiv_digest.fetch import fetch_latest
from arxiv_digest.models import Paper, Summary
from arxiv_digest.summarize import SummaryCache, summarize_all


@dataclass
class DigestItem:
    paper: Paper
    summary: Summary


def run_digest(categories: list[str], max_papers: int, cache_dir: Path | None = None, client=None) -> list[DigestItem]:
    papers = fetch_latest(categories, max_papers)
    cache = SummaryCache(cache_dir) if cache_dir else None
    summaries = summarize_all(papers, cache=cache, client=client)
    return [DigestItem(paper, summary) for paper, summary in zip(papers, summaries)]


def to_markdown(items: list[DigestItem]) -> str:
    """Plain Markdown digest (the HTML, RSS and email renderers come next)."""
    lines = []
    for i, item in enumerate(items, 1):
        p, s = item.paper, item.summary
        authors = ", ".join(p.authors[:3]) + (" et al." if len(p.authors) > 3 else "")
        lines += [
            f"## {i}. [{p.title}]({p.url})",
            f"*{authors} · {p.published:%Y-%m-%d} · {', '.join(s.tags)}*",
            "",
            f"**TL;DR** {s.tldr}",
            "",
        ]
        lines += [f"- {c}" for c in s.contributions]
        lines += ["", f"**Why it matters:** {s.why_it_matters}", ""]
    return "\n".join(lines)
