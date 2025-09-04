from .base import BaseAgent
from google.genai import types
from tools.emailer import send_email

class EmailSender(BaseAgent):

    def __init__(self,client):
        self.client = client
    
    def run(self,summary):

        with open("prompts/email_sender.txt","r") as f:
            template = f.read()

        content = template.replace("{{summary}}", summary)

        response = self.client.models.generate_content(
            model = "gemini-2.5-flash",
            contents=content,
            config=types.GenerateContentConfig(
                temperature=0.3,
                thinking_config=types.ThinkingConfig(
                    thinking_budget=0
                ),
                tools=[send_email]
            )
        )

        return response.text or "✅ Email triggered successfully."