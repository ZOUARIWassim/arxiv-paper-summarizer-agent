from dataclasses import dataclass, field
from datetime import date

from pydantic import BaseModel, Field


@dataclass(frozen=True)
class Paper:
    """One arXiv paper, as returned by the arXiv API."""

    arxiv_id: str  # without version, e.g. "2612.49156"
    title: str
    abstract: str
    authors: list[str]
    published: date
    url: str  # abstract page of the latest version
    categories: list[str] = field(default_factory=list)


class Summary(BaseModel):
    """Structured summary returned by Gemini (used as the response schema)."""

    tldr: str = Field(description="One sentence, at most 30 words, saying what the paper does and its main result.")
    contributions: list[str] = Field(description="2 to 4 key contributions, one short sentence each.")
    why_it_matters: str = Field(description="One sentence on why a machine learning practitioner should care.")
    tags: list[str] = Field(
        description="2 to 5 lowercase topic tags, e.g. 'llm', 'diffusion', 'reinforcement learning'."
    )


@dataclass
class DigestItem:
    paper: Paper
    summary: Summary
    score: float | None = None  # cosine similarity to the closest interest, when the digest is ranked
    interest: str | None = None  # that closest interest


@dataclass
class Digest:
    """Everything a renderer needs: the papers with their summaries, and what the digest is about."""

    categories: list[str]
    items: list[DigestItem]
    day: date = field(default_factory=date.today)
    interests: list[str] = field(default_factory=list)  # empty: newest papers, not ranked

    @property
    def title(self) -> str:
        return f"arXiv digest · {', '.join(self.categories)} · {self.day:%Y-%m-%d}"
