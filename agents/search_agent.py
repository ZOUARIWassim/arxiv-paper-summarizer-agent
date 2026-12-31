from google.genai import types

from agents.base import BaseAgent
from tools.fetcher import fetch_papers
from tools.llm import MODEL
from tools.summarizer import summarize


class PaperFetcher(BaseAgent):
    """
    Agent that lets Gemini decide when to call the tools: fetch papers from arXiv, then summarize their abstracts
    (automatic function calling of the Google Gen AI SDK).
    """

    def __init__(self, client):
        self.client = client

    def run(self, user_goal: str) -> str:
        """Run the agent on a natural-language goal and return its final text answer (the digest)."""
        response = self.client.models.generate_content(
            model=MODEL,
            contents=user_goal,
            config=types.GenerateContentConfig(
                temperature=0.3,
                thinking_config=types.ThinkingConfig(thinking_level="minimal"),
                tools=[fetch_papers, summarize],
            ),
        )
        if not response.text:
            raise RuntimeError("The search agent returned no text")
        return response.text
