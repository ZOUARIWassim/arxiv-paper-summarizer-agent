from google.genai import types

from tools.llm import MODEL, get_client, load_prompt


def summarize(abstract: str) -> str:
    """
    Summarizes an academic abstract, focusing on its key contributions and novelty.

    Args:
        abstract (str): The abstract text to summarize.

    Returns:
        str: The summary.
    """
    prompt = load_prompt("abstract_summary.txt").format(abstract=abstract)
    config = types.GenerateContentConfig(temperature=1, thinking_config=types.ThinkingConfig(thinking_level="minimal"))
    response = get_client().models.generate_content(model=MODEL, contents=prompt, config=config)
    return response.text.strip()
