"""Relevance ranking: embed the interests and the papers with Gemini, score each paper by cosine similarity."""

import json
import logging
import math
from pathlib import Path

from opentelemetry import trace

from arxiv_digest import llm
from arxiv_digest.models import Paper
from arxiv_digest.tracing import tracer

log = logging.getLogger(__name__)


class EmbeddingCache:
    """One JSON file per (arXiv id, model, dimension): a paper is embedded once, even if it shows up in many runs."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)

    def _path(self, paper: Paper, model: str) -> Path:
        return self.directory / f"{paper.arxiv_id}__{model}__d{llm.EMBED_DIM}.json"

    def get(self, paper: Paper, model: str) -> list[float] | None:
        path = self._path(paper, model)
        return json.loads(path.read_text()) if path.exists() else None

    def put(self, paper: Paper, model: str, vector: list[float]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self._path(paper, model).write_text(json.dumps(vector))


def paper_text(paper: Paper) -> str:
    return f"{paper.title}\n\n{paper.abstract}"


def cosine(a: list[float], b: list[float]) -> float:
    # Vectors truncated to 768 dimensions are not unit length, so divide by the norms
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def embed_papers(papers: list[Paper], cache: EmbeddingCache | None = None, client=None) -> list[list[float]]:
    model = llm.embed_model()
    vectors = [cache.get(p, model) if cache else None for p in papers]
    todo = [i for i, v in enumerate(vectors) if v is None]
    log.info("%d papers: %d embeddings from cache, %d to compute", len(papers), len(papers) - len(todo), len(todo))
    trace.get_current_span().set_attribute("arxiv_digest.embedding_cache_hits", len(papers) - len(todo))
    if todo:
        for i, vector in zip(todo, llm.embed([paper_text(papers[i]) for i in todo], client=client)):
            vectors[i] = vector
            if cache:
                cache.put(papers[i], model, vector)
    return vectors


def rank(
    papers: list[Paper], interests: list[str], top: int, cache: EmbeddingCache | None = None, client=None
) -> list[tuple[Paper, float, str]]:
    """The `top` papers closest to any interest, best first, as (paper, score, closest interest).

    A paper scores its best match: with interests "video diffusion" and "robot learning", a great robotics paper
    should not be pulled down by its distance to diffusion (which a mean would do)."""
    if not interests:
        raise ValueError("ranking needs at least one interest")
    attributes = {"arxiv_digest.papers": len(papers), "arxiv_digest.interests": len(interests), "arxiv_digest.top": top}
    with tracer.start_as_current_span("rank", attributes=attributes) as span:
        interest_vectors = llm.embed(interests, client=client)  # a few texts, not worth caching
        scored = []
        for paper, vector in zip(papers, embed_papers(papers, cache, client)):
            score, interest = max((cosine(vector, iv), text) for iv, text in zip(interest_vectors, interests))
            scored.append((paper, score, interest))
        scored.sort(key=lambda item: item[1], reverse=True)
        if scored:
            span.set_attribute("arxiv_digest.score.best", scored[0][1])
            span.set_attribute("arxiv_digest.score.kept_min", scored[: max(top, 1)][-1][1])
    for paper, score, interest in scored[:top]:
        log.info("%.3f  %s  (%s)", score, paper.title[:70], interest)
    return scored[:top]
