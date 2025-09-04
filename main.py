from agents.search_agent import PaperFetcher
from agents.email_sender import EmailSender
from google import genai
from google.genai import types
from tools.emailer import send_email
import dotenv
import os

dotenv.load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key = GEMINI_API_KEY)

def main():
    user_goal = "Serach and summarize the latest arXiv article about machine learning"

    search_agent = PaperFetcher(client)
    summary = search_agent.run(user_goal)
    print(summary)
    print("✅ Paper summary generated.\n")

    print("\n📨 Sending summary via email...")
    email_agent = EmailSender(client)
    response = email_agent.run(summary)
    print("\n" + response)

if __name__ == "__main__":
    main()
