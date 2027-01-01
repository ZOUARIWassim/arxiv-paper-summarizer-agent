"""Free-form mode: Gemini decides which tools to call (automatic function calling, through the Chat API)."""

from google.genai import types
from opentelemetry import trace

from arxiv_digest import llm
from arxiv_digest.fetch import fetch_latest
from arxiv_digest.models import Paper
from arxiv_digest.summarize import summarize_paper
from arxiv_digest.tracing import OPERATION, PROVIDER, REQUEST_MODEL, tracer

AGENT = "arxiv-digest"


def _tool_span(name: str):
    return tracer.start_as_current_span(
        f"execute_tool {name}",
        kind=trace.SpanKind.INTERNAL,
        attributes={OPERATION: "execute_tool", "gen_ai.tool.name": name},
    )


def search_arxiv(categories: list[str], max_results: int) -> list[dict]:
    """
    Fetches the newest arXiv papers in the given categories.

    Args:
        categories: arXiv categories, e.g. ["cs.LG"] for machine learning, ["cs.CV"] for computer vision.
        max_results: how many papers to return (keep it under 10).

    Returns:
        Papers with arxiv_id, title, abstract, authors, published date and url.
    """
    with _tool_span("search_arxiv"):
        papers = fetch_latest(categories, max_results)
    return [
        {
            "arxiv_id": p.arxiv_id,
            "title": p.title,
            "abstract": p.abstract,
            "authors": p.authors[:5],
            "published": p.published.isoformat(),
            "url": p.url,
        }
        for p in papers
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
    with _tool_span("summarize_abstract"):
        return summarize_paper(paper).tldr


def ask(request: str, client=None) -> str:
    client, name = client or llm.get_client(), llm.model()
    chat = client.chats.create(
        model=name,
        config=types.GenerateContentConfig(
            temperature=0.3,
            thinking_config=types.ThinkingConfig(thinking_level="minimal"),
            tools=[search_arxiv, summarize_abstract],
            system_instruction=(
                "You help researchers find and understand recent arXiv papers. Always cite the paper URL."
            ),
        ),
    )
    attributes = {**PROVIDER, OPERATION: "invoke_agent", "gen_ai.agent.name": AGENT, REQUEST_MODEL: name}
    # One span for the whole request: Gemini's automatic function calling runs the tools inside send_message, so
    # their execute_tool spans (and their own Gemini calls) appear as children
    with tracer.start_as_current_span(f"invoke_agent {AGENT}", kind=trace.SpanKind.CLIENT, attributes=attributes):
        return llm.call(lambda: chat.send_message(request)).text or ""
