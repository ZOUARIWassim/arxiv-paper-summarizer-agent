"""Command line: `arxiv-digest digest` (deterministic daily digest) and `arxiv-digest ask "..."` (free-form agent)."""

import argparse
import logging
import sys
from pathlib import Path

from arxiv_digest import __version__
from arxiv_digest.agent import ask
from arxiv_digest.deliver import DeliveryError, post_slack, send_email
from arxiv_digest.pipeline import run_digest
from arxiv_digest.render import format_for, render


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="arxiv-digest", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    digest = sub.add_parser("digest", help="summarize the newest papers of some arXiv categories")
    digest.add_argument("--categories", nargs="+", default=["cs.LG"], help="e.g. cs.LG cs.AI cs.CL")
    digest.add_argument("--max-papers", type=int, default=5)
    digest.add_argument(
        "--interest",
        dest="interests",
        action="append",
        default=[],
        help='rank papers by relevance to this topic, e.g. "diffusion models for video"; repeatable',
    )
    digest.add_argument("--pool", type=int, default=50, help="with --interest: how many new papers to rank")
    digest.add_argument("--cache-dir", type=Path, default=Path(".cache"), help="summaries/ and embeddings/ go here")
    digest.add_argument(
        "--out",
        type=Path,
        action="append",
        default=[],
        help="write the digest to this file, format from the suffix: .md, .html, .xml (RSS); repeatable. "
        "Without --out, Markdown is printed",
    )
    digest.add_argument("--email", action="store_true", help="also send the digest by email (SMTP settings in .env)")
    digest.add_argument(
        "--slack", action="store_true", help="also post the digest to Slack (SLACK_WEBHOOK_URL in .env)"
    )

    ask_cmd = sub.add_parser("ask", help="free-form request, Gemini decides which tools to use")
    ask_cmd.add_argument("request", help='e.g. "find 3 recent papers on video diffusion and explain them"')

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")

    if args.command == "ask":
        print(ask(args.request))
        return 0

    try:
        formats = [(path, format_for(path)) for path in args.out]  # check suffixes before any Gemini call
    except ValueError as err:
        parser.error(str(err))

    result = run_digest(
        args.categories, args.max_papers, interests=args.interests, pool=args.pool, cache_dir=args.cache_dir
    )
    for path, fmt in formats:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render(result, fmt), encoding="utf-8")
    if not formats:
        print(render(result, "markdown"))

    try:
        if args.email:
            print(send_email(result.title, render(result, "markdown"), render(result, "email")), file=sys.stderr)
        if args.slack:
            print(post_slack(result), file=sys.stderr)
    except DeliveryError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
