"""Command line: `arxiv-digest digest` (deterministic daily digest) and `arxiv-digest ask "..."` (free-form agent)."""

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

from arxiv_digest import __version__
from arxiv_digest.agent import ask
from arxiv_digest.emailer import send_email
from arxiv_digest.pipeline import run_digest, to_markdown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="arxiv-digest", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    digest = sub.add_parser("digest", help="summarize the newest papers of some arXiv categories")
    digest.add_argument("--categories", nargs="+", default=["cs.LG"], help="e.g. cs.LG cs.AI cs.CL")
    digest.add_argument("--max-papers", type=int, default=5)
    digest.add_argument("--cache-dir", type=Path, default=Path(".cache/summaries"))
    digest.add_argument("--out", type=Path, help="write the Markdown digest to this file instead of printing it")
    digest.add_argument("--email", action="store_true", help="also send the digest by email (SMTP settings in .env)")

    ask_cmd = sub.add_parser("ask", help="free-form request, Gemini decides which tools to use")
    ask_cmd.add_argument("request", help='e.g. "find 3 recent papers on video diffusion and explain them"')

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")

    if args.command == "ask":
        print(ask(args.request))
        return 0

    items = run_digest(args.categories, args.max_papers, cache_dir=args.cache_dir)
    markdown = f"# arXiv digest · {', '.join(args.categories)} · {date.today():%Y-%m-%d}\n\n" + to_markdown(items)
    if args.out:
        args.out.write_text(markdown, encoding="utf-8")
    else:
        print(markdown)
    if args.email:
        print(send_email(f"arXiv digest {date.today():%Y-%m-%d}", markdown), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
