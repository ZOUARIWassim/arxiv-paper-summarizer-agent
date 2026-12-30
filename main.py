"""Fetch the latest arXiv papers on a topic, summarize them with Gemini and email the digest."""

import argparse

from agents.email_sender import EmailSender
from agents.search_agent import PaperFetcher
from tools.emailer import send_email
from tools.llm import get_client


def preview_email(subject: str, body: str) -> str:
    """
    Prints the email instead of sending it (dry run).

    Args:
        subject (str): Email subject.
        body (str): Email body.
    Returns:
        str: Confirmation message.
    """
    print(f"\n--- Email preview ---\nSubject: {subject}\n\n{body}\n--- End of preview ---")
    return "Email previewed (dry run), not sent."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", default="machine learning", help="what to search on arXiv")
    parser.add_argument("--max-papers", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true", help="print the email instead of sending it")
    args = parser.parse_args()

    client = get_client()
    goal = f"Search and summarize the {args.max_papers} latest arXiv papers about {args.topic}."
    summary = PaperFetcher(client).run(goal)
    print(summary)
    print("\nPaper summaries generated.")

    sender = EmailSender(client, send=preview_email if args.dry_run else send_email)
    print("\n" + sender.run(summary))


if __name__ == "__main__":
    main()
