"""Deterministic digest: fetch the newest papers, then summarize each one."""

from pathlib import Path

from arxiv_digest.fetch import fetch_latest
from arxiv_digest.models import Digest, DigestItem
from arxiv_digest.summarize import SummaryCache, summarize_all


def run_digest(categories: list[str], max_papers: int, cache_dir: Path | None = None, client=None) -> Digest:
    papers = fetch_latest(categories, max_papers)
    cache = SummaryCache(cache_dir) if cache_dir else None
    summaries = summarize_all(papers, cache=cache, client=client)
    return Digest(categories, [DigestItem(paper, summary) for paper, summary in zip(papers, summaries)])
