import os
from functools import cache
from pathlib import Path

from dotenv import load_dotenv
from google import genai

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"
# Override with GEMINI_MODEL in .env (gemini-2.5-flash was retired for new API keys in late 2026)
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


@cache
def get_client() -> genai.Client:
    """One Gemini client for the whole run, created on first use (reads GEMINI_API_KEY from .env)."""
    load_dotenv()
    return genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def load_prompt(name: str) -> str:
    return (PROMPTS / name).read_text(encoding="utf-8")
