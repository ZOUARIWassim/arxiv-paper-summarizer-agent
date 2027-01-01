"""Structured summaries of papers: one Gemini call per paper, run in parallel, cached on disk by arXiv id."""

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from importlib.resources import files
from pathlib import Path

from arxiv_digest import llm
from arxiv_digest.models import Paper, Summary
from arxiv_digest.tracing import in_current_context, tracer

log = logging.getLogger(__name__)
PROMPT = files("arxiv_digest").joinpath("prompts/summary.txt").read_text(encoding="utf-8")
PROMPT_VERSION = "2"  # bump when the prompt or the Summary schema changes, to invalidate the cache


class SummaryCache:
    """One JSON file per (arXiv id, model, prompt version): a paper is never summarized twice."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)

    def _path(self, paper: Paper, model: str) -> Path:
        return self.directory / f"{paper.arxiv_id}__{model}__p{PROMPT_VERSION}.json"

    def get(self, paper: Paper, model: str) -> Summary | None:
        path = self._path(paper, model)
        return Summary.model_validate_json(path.read_text()) if path.exists() else None

    def put(self, paper: Paper, model: str, summary: Summary) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self._path(paper, model).write_text(json.dumps(summary.model_dump(), indent=2))


def summarize_paper(paper: Paper, client=None) -> Summary:
    with tracer.start_as_current_span("summarize paper", attributes={"arxiv_digest.arxiv_id": paper.arxiv_id}):
        prompt = PROMPT.format(title=paper.title, abstract=paper.abstract)
        return llm.generate_structured(prompt, Summary, client=client)


def summarize_all(
    papers: list[Paper], cache: SummaryCache | None = None, workers: int = 4, client=None
) -> list[Summary]:
    """Summaries in the same order as `papers`; cached ones are reused, the others are generated in parallel."""
    model = llm.model()
    with tracer.start_as_current_span("summarize", attributes={"arxiv_digest.papers": len(papers)}) as span:
        results: list[Summary | None] = [cache.get(p, model) if cache else None for p in papers]
        todo = [i for i, summary in enumerate(results) if summary is None]
        log.info("%d papers: %d from cache, %d to summarize", len(papers), len(papers) - len(todo), len(todo))
        span.set_attribute("arxiv_digest.summary_cache_hits", len(papers) - len(todo))
        # in_current_context: worker threads do not inherit the trace context, their spans would start new traces
        work = in_current_context(lambda i: summarize_paper(papers[i], client))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, summary in zip(todo, pool.map(work, todo)):
                results[i] = summary
                if cache:
                    cache.put(papers[i], model, summary)
    return results
