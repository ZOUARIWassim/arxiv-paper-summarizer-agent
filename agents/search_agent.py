from agents.base import BaseAgent
from tools.fetcher import fetch_papers
from tools.summarizer import summarize
from google.genai import types

class PaperFetcher(BaseAgent):
    """
    An agent that uses Google GenAI’s tool use feature to
    autonomously decide when to fetch papers and summarize abstracts.
    """

    def __init__(self,client):
        
        self.client = client

    def run(self, user_goal: str):
        """
        Run the agent with a natural language goal.
        The LLM will decide how to use tools to fulfill the goal.

        Args:
            user_goal (str): Natural language instruction to the agent.

        Returns:
            str: Agent’s response.
        """

        response = self.client.models.generate_content(
            model="gemini-2.5-flash",
            contents=user_goal,
            config=types.GenerateContentConfig(
                temperature=0.3,
                thinking_config=types.ThinkingConfig(
                    thinking_budget=0
                ),
                tools=[fetch_papers, summarize]
            )
        )
        
        return response.candidates