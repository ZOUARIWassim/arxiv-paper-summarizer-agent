"""Deterministic arXiv fetch: the newest papers of the given categories."""

import re

import arxiv

from arxiv_digest.models import Paper
from arxiv_digest.tracing import tracer

_VERSION = re.compile(r"v\d+$")


def to_paper(result: arxiv.Result) -> Paper:
    arxiv_id = _VERSION.sub("", result.get_short_id())
    return Paper(
        arxiv_id=arxiv_id,
        title=" ".join(result.title.split()),
        abstract=" ".join(result.summary.split()),
        authors=[author.name for author in result.authors],
        published=result.published.date(),
        url=f"https://arxiv.org/abs/{arxiv_id}",
        categories=list(result.categories),
    )


def fetch_latest(categories: list[str], max_results: int, client: arxiv.Client | None = None) -> list[Paper]:
    """Newest papers submitted in any of `categories` (e.g. ["cs.LG", "cs.AI"]), newest first, without duplicates."""
    query = " OR ".join(f"cat:{category}" for category in categories)
    search = arxiv.Search(query=query, sort_by=arxiv.SortCriterion.SubmittedDate, max_results=max_results)
    attributes = {"arxiv_digest.categories": categories, "arxiv_digest.requested": max_results}
    with tracer.start_as_current_span("fetch arxiv", attributes=attributes) as span:
        papers, seen = [], set()
        for result in (client or arxiv.Client()).results(search):
            paper = to_paper(result)
            if paper.arxiv_id not in seen:
                seen.add(paper.arxiv_id)
                papers.append(paper)
        span.set_attribute("arxiv_digest.papers", len(papers))
    return papers
