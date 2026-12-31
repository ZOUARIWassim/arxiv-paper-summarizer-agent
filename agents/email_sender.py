from collections.abc import Callable

from google.genai import types

from agents.base import BaseAgent
from tools.emailer import send_email
from tools.llm import MODEL, load_prompt


class EmailSender(BaseAgent):
    """Agent that writes an email (subject and body) from the digest and calls the email tool to send it."""

    def __init__(self, client, send: Callable[[str, str], str] = send_email):
        self.client = client
        self.send = send  # the tool Gemini calls; --dry-run passes a function that only prints

    def run(self, summary: str) -> str:
        content = load_prompt("email_sender.txt").replace("{{summary}}", summary)
        response = self.client.models.generate_content(
            model=MODEL,
            contents=content,
            config=types.GenerateContentConfig(
                temperature=0.3,
                thinking_config=types.ThinkingConfig(thinking_level="minimal"),
                tools=[self.send],
            ),
        )
        return response.text or "Email tool called."
