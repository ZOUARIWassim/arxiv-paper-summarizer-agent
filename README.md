# arxiv-paper-summarizer-agent

[![CI](https://github.com/ZOUARIWassim/arxiv-paper-summarizer-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/ZOUARIWassim/arxiv-paper-summarizer-agent/actions/workflows/ci.yml)

Two small Gemini agents that use **tool calling**: the first fetches the latest arXiv papers on a topic and summarizes them,
the second writes an email from the digest and sends it. Personal project (2025), cleaned up and fixed in December 2026.

## How it works

```
goal ("summarize the 3 latest arXiv papers about machine learning")
  │
  ▼
PaperFetcher (Gemini 2.5 Flash) ── calls ──► fetch_papers(query, max_results)   arXiv API, newest first
  │                               └─ calls ──► summarize(abstract)              Gemini, prompts/abstract_summary.txt
  ▼ digest (text)
EmailSender (Gemini 2.5 Flash) ── calls ──► send_email(subject, body)           SMTP with STARTTLS
                                     or ──► preview_email(subject, body)        with --dry-run
```

- The tools are plain Python functions with type hints and docstrings. The Google Gen AI SDK turns them into function
  declarations and runs them when the model asks (**automatic function calling**), so the model decides the arXiv query,
  how many papers to fetch and when to summarize.
- Prompts live in `prompts/` as text files, not in the code.
- `--dry-run` swaps the email tool for one that only prints, so the whole loop can be tried without an SMTP account.

## Quickstart

```bash
git clone https://github.com/ZOUARIWassim/arxiv-paper-summarizer-agent.git
cd arxiv-paper-summarizer-agent
uv sync
cp .env.example .env          # GEMINI_API_KEY (Google AI Studio); SMTP settings only needed to really send
uv run python main.py --topic "diffusion models" --max-papers 3 --dry-run
uv run python main.py --topic "machine learning"       # sends the email (for Gmail, use an app password)
```

## Tests

```bash
uv run pytest -q      # 7 tests: agents, arXiv mapping, SMTP flow; Gemini, arXiv and SMTP are faked
```
CI (GitHub Actions) runs ruff and the tests on every push.

## What I fixed in December 2026

- **The pipeline could not run end to end:** the search agent returned `response.candidates` (a list of objects) instead
  of the text, so building the email prompt raised `TypeError`. It now returns the text, with a regression test.
- One Gemini client per run (each module used to create its own at import), prompts loaded relative to the code
  (the script only worked from the repo root), the non-deprecated `arxiv.Client().results()` API, and the publication date
  and link added to each paper.
- CLI options (`--topic`, `--max-papers`, `--dry-run`), tests, ruff, CI, `uv` instead of Poetry, committed `.DS_Store`
  and `__pycache__` removed, and the repo renamed from `ArXivPaperSummurizerAgent`.

## Limits and next steps

- The model chooses the arXiv query itself; for a fixed category (`cat:cs.LG`) a deterministic fetch followed by
  summarization would be cheaper and more predictable than letting the agent decide.
- No evaluation of summary quality yet, and no deduplication between runs (a scheduled job would send the same papers twice).

## Project structure
```
main.py              CLI: goal → search agent → email agent
agents/              PaperFetcher (search + summarize), EmailSender (write + send)
tools/               fetcher (arXiv), summarizer (Gemini), emailer (SMTP), llm (shared client, prompt loading)
prompts/             prompt templates
tests/               tests with fakes for Gemini, arXiv and SMTP
```

## Tech stack
Python 3.12 · Google Gen AI SDK (Gemini 2.5 Flash, automatic function calling) · arxiv · smtplib · uv · pytest · ruff · GitHub Actions

## Licence
MIT, see `LICENSE`.
