"""Command line: `arxiv-digest digest` (deterministic daily digest), `arxiv-digest ask "..."` (free-form agent) and
`arxiv-digest init` (write an example arxiv-digest.toml)."""

import argparse
import logging
import sys
from pathlib import Path

from opentelemetry import trace

from arxiv_digest import __version__
from arxiv_digest.agent import ask
from arxiv_digest.config import Config, ConfigError, load_config, write_example
from arxiv_digest.dedup import SeenStore
from arxiv_digest.deliver import DeliveryError, post_slack, send_email
from arxiv_digest.env import load_env
from arxiv_digest.pipeline import run_digest
from arxiv_digest.render import format_for, render
from arxiv_digest.tracing import setup_tracing, tracer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arxiv-digest", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    # Flags default to None: only the flags actually given override arxiv-digest.toml
    digest = sub.add_parser("digest", help="summarize the newest papers of some arXiv categories")
    digest.add_argument("--config", type=Path, help="settings file (default: ./arxiv-digest.toml if it exists)")
    digest.add_argument("--categories", nargs="+", help="e.g. cs.LG cs.AI cs.CL (default cs.LG)")
    digest.add_argument("--max-papers", type=int, help="how many papers the digest keeps (default 5)")
    digest.add_argument(
        "--interest",
        dest="interests",
        action="append",
        help='rank papers by relevance to this topic, e.g. "diffusion models for video"; repeatable',
    )
    digest.add_argument("--pool", type=int, help="with interests or dedup: how many new papers to look at (default 50)")
    digest.add_argument("--cache-dir", type=Path, help="summaries/ and embeddings/ go here (default .cache)")
    digest.add_argument(
        "--out",
        dest="outputs",
        type=Path,
        action="append",
        help="write the digest to this file, format from the suffix: .md, .html, .xml (RSS); repeatable. "
        "Without any output, Markdown is printed",
    )
    channels = "(settings in .env)"
    digest.add_argument("--email", action=argparse.BooleanOptionalAction, help=f"send the digest by email {channels}")
    digest.add_argument("--slack", action=argparse.BooleanOptionalAction, help=f"post the digest to Slack {channels}")
    digest.add_argument(
        "--dedup", action=argparse.BooleanOptionalAction, help="skip papers already sent (remembered in seen_file)"
    )

    init = sub.add_parser("init", help="write an example arxiv-digest.toml in the current directory")
    init.add_argument("--force", action="store_true", help="overwrite an existing file")

    ask_cmd = sub.add_parser("ask", help="free-form request, Gemini decides which tools to use")
    ask_cmd.add_argument("request", help='e.g. "find 3 recent papers on video diffusion and explain them"')
    return parser


def digest_command(config: Config) -> int:
    attributes = {
        "arxiv_digest.categories": config.categories,
        "arxiv_digest.max_papers": config.max_papers,
        "arxiv_digest.pool": config.pool,
        "arxiv_digest.interests": len(config.interests),
        "arxiv_digest.dedup": config.dedup,
    }
    with tracer.start_as_current_span("digest", attributes=attributes) as span:
        code = _digest(config)
        span.set_attribute("process.exit.code", code)
        if code:
            span.set_status(trace.StatusCode.ERROR)
        return code


def _digest(config: Config) -> int:
    store = SeenStore(config.seen_file, config.seen_days) if config.dedup else None
    result = run_digest(
        config.categories,
        config.max_papers,
        interests=config.interests,
        pool=config.pool,
        cache_dir=config.cache_dir,
        exclude=store.ids() if store else None,
    )
    for path in config.outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render(result, format_for(path)), encoding="utf-8")
    if not config.outputs:
        print(render(result, "markdown"))
    trace.get_current_span().set_attribute("arxiv_digest.papers", len(result.items))
    if not result.items:
        print("No new papers: nothing sent", file=sys.stderr)
        return 0

    try:
        if config.email:
            print(send_email(result.title, render(result, "markdown"), render(result, "email")), file=sys.stderr)
        if config.slack:
            print(post_slack(result), file=sys.stderr)
    except DeliveryError as err:
        # Not marked as seen: the next run tries these papers again
        print(f"error: {err}", file=sys.stderr)
        trace.get_current_span().record_exception(err)
        return 1
    if store:
        store.add([item.paper for item in result.items])
        store.save()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    load_env()
    setup_tracing()

    if args.command == "ask":
        print(ask(args.request))
        return 0
    try:
        if args.command == "init":
            print(f"Wrote {write_example(force=args.force)}: edit it, then run `arxiv-digest digest`")
            return 0
        flags = {key: value for key, value in vars(args).items() if key in Config.model_fields and value is not None}
        config = load_config(args.config, flags)  # checked (suffixes too) before any Gemini call
    except ConfigError as err:
        parser.error(str(err))
    return digest_command(config)


if __name__ == "__main__":
    sys.exit(main())
