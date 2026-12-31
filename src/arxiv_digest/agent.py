"""Free-form mode: Gemini decides which tools to call (automatic function calling, through the Chat API)."""

from google.genai import types

from arxiv_digest import llm
from arxiv_digest.fetch import fetch_latest
from arxiv_digest.models import Paper
from arxiv_digest.summarize import summarize_paper


def search_arxiv(categories: list[str], max_results: int) -> list[dict]:
    """
    Fetches the newest arXiv papers in the given categories.

    Args:
        categories: arXiv categories, e.g. ["cs.LG"] for machine learning, ["cs.CV"] for computer vision.
        max_results: how many papers to return (keep it under 10).

    Returns:
        Papers with arxiv_id, title, abstract, authors, published date and url.
    """
    return [
        {
            "arxiv_id": p.arxiv_id,
            "title": p.title,
            "abstract": p.abstract,
            "authors": p.authors[:5],
            "published": p.published.isoformat(),
            "url": p.url,
        }
        for p in fetch_latest(categories, max_results)
    ]


def summarize_abstract(title: str, abstract: str) -> str:
    """
    Summarizes one paper in one sentence from its title and abstract.

    Args:
        title: the paper title.
        abstract: the paper abstract.

    Returns:
        A one-sentence summary.
    """
    paper = Paper(arxiv_id="", title=title, abstract=abstract, authors=[], published=None, url="")  # type: ignore[arg-type]
    return summarize_paper(paper).tldr


def ask(request: str, client=None) -> str:
    client = client or llm.get_client()
    chat = client.chats.create(
        model=llm.model(),
        config=types.GenerateContentConfig(
            temperature=0.3,
            thinking_config=types.ThinkingConfig(thinking_level="minimal"),
            tools=[search_arxiv, summarize_abstract],
            system_instruction=(
                "You help researchers find and understand recent arXiv papers. Always cite the paper URL."
            ),
        ),
    )
    return llm.call(lambda: chat.send_message(request)).text or ""
