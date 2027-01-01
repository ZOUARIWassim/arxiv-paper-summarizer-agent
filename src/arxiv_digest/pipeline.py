"""Deterministic digest: fetch the newest papers, drop the ones already sent, rank them against the interests (if
any), summarize the ones kept."""

import logging
from pathlib import Path

from opentelemetry import trace

from arxiv_digest.fetch import fetch_latest
from arxiv_digest.models import Digest, DigestItem
from arxiv_digest.rank import EmbeddingCache, rank
from arxiv_digest.summarize import SummaryCache, summarize_all

log = logging.getLogger(__name__)


def run_digest(
    categories: list[str],
    max_papers: int,
    interests: list[str] | None = None,
    pool: int = 50,
    cache_dir: Path | None = None,
    client=None,
    exclude: set[str] | None = None,
) -> Digest:
    """Without interests: the `max_papers` newest papers. With interests: the `max_papers` most relevant among the
    `pool` newest ones (embeddings are cheap, summaries are not: only the kept papers are summarized). Papers whose
    arXiv id is in `exclude` (already sent) are skipped, so the pool is fetched then too."""
    interests = interests or []
    papers = fetch_latest(categories, max(pool, max_papers) if interests or exclude else max_papers)
    if exclude:
        fresh = [paper for paper in papers if paper.arxiv_id not in exclude]
        log.info("%d papers fetched, %d already sent, %d new", len(papers), len(papers) - len(fresh), len(fresh))
        trace.get_current_span().set_attribute("arxiv_digest.already_sent", len(papers) - len(fresh))
        papers = fresh
    if interests and papers:
        cache = EmbeddingCache(cache_dir / "embeddings") if cache_dir else None
        ranked = rank(papers, interests, max_papers, cache=cache, client=client)
    else:
        ranked = [(paper, None, None) for paper in papers[:max_papers]]
    summary_cache = SummaryCache(cache_dir / "summaries") if cache_dir else None
    summaries = summarize_all([paper for paper, _, _ in ranked], cache=summary_cache, client=client)
    items = [DigestItem(paper, summary, score, match) for (paper, score, match), summary in zip(ranked, summaries)]
    return Digest(categories, items, interests=interests)
