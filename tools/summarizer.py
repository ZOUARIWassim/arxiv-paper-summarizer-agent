from google import genai
from google.genai import types
import os
from dotenv import load_dotenv

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=GEMINI_API_KEY)

def load_prompt(path="prompts/abstract_summary.txt") -> str:
    """Load the prompt template from a text file."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def summarize(abstract: str) -> str:
    """
    Summarizes an academic abstract using Google GenAI.

    Args:
        abstract (str): The abstract text to summarize.

    Returns:
        str: The summary output.
    """
    prompt_template = load_prompt()
    prompt = prompt_template.format(abstract=abstract)

    config = types.GenerateContentConfig(
        temperature=1,
        thinking_config=types.ThinkingConfig(
            thinking_budget=0
        )
    )

    response = client.models.generate_content(model = "gemini-2.5-flash", contents = prompt, config=config)

    return response.text.strip()
