# arxiv-paper-summarizer-agent

[![CI](https://github.com/ZOUARIWassim/arxiv-paper-summarizer-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/ZOUARIWassim/arxiv-paper-summarizer-agent/actions/workflows/ci.yml)

`arxiv-digest`: daily digests of the newest arXiv papers, summarized with Gemini. Two modes:

- **`digest`**: deterministic pipeline for a regular digest: fetch the newest papers of some categories, then one
  structured summary per paper (TL;DR, contributions, why it matters, tags), in parallel and cached; rendered as
  Markdown, an HTML page, an RSS feed or an HTML email, and delivered by email or to Slack.
- **`ask`**: free-form requests (*"find 3 recent papers on video diffusion and explain them"*); Gemini decides which tools
  to call (search arXiv, summarize an abstract).

Work in progress towards a published package and a daily digest website: see the roadmap below.

## Example (real output, 2026-12-31)

```markdown
## 4. [Weight-Space 3D Object Localization on Real-World NeRFs](https://arxiv.org/abs/2612.49149)
*Azeez Abdikarim, Simon Matern, Olaf Hellwich · 2026-12-30 · nerf, 3d vision, object localization, representation learning*

**TL;DR** The paper extends weight-space learning to 3D object localization in real-world NeRF scenes, predicting bounding boxes directly from triplane-based neural representation weights.

- Fitted 12,491 Tri-MipRF models to real-world Objectron scenes to study weight-space localization at scale.
- Proposed a supervised weight-space reader using ImageNet-initialized ResNet-50 encoders to predict 3D bounding boxes in 11.5 ms per scene.
- Demonstrated that the proposed reader outperforms PointNet on every accuracy metric at a similar speed.
...
```

## How it works

```
digest:  fetch (arXiv API, newest first) → summarize (Gemini, JSON schema, 4 in parallel, cached by arXiv id)
         → render (Jinja: Markdown, HTML, RSS, email) → deliver (files, SMTP, Slack webhook)
ask:     Gemini chat with tools: search_arxiv(categories, max_results), summarize_abstract(title, abstract)
```
- **Render from data:** one Jinja template per format, all fed the same `Digest` object; HTML and RSS are
  autoescaped (a `<` in a title cannot break the page), Markdown is not. The email is `multipart/alternative`: an
  HTML part with inline styles (email clients drop `<style>`) and the Markdown as the plain-text fallback.
- **Fail loudly:** a delivery error (missing setting, SMTP login refused, webhook 4xx) exits with code 1 and a clear
  message; the webhook URL is never printed, because it is a secret.

- **Structured output:** summaries are Pydantic models used as Gemini's response schema, so the output is validated data,
  not free text, and can be rendered in any format.
- **Cache:** one JSON file per (arXiv id, model, prompt version) in `.cache/summaries/`; a paper is never summarized twice.
- **Free-tier friendly:** a process-wide rate limiter (12 requests/min by default, `GEMINI_RPM`) and retries on 429/5xx
  that wait as long as Gemini asks (`retryDelay`). Bad requests (400) are not retried.
- **One Gemini module** (`llm.py`): the model and the API details live in one place (`gemini-2.5-flash` was retired and
  `thinking_budget` replaced by `thinking_level` within a year).

## Quickstart

```bash
git clone https://github.com/ZOUARIWassim/arxiv-paper-summarizer-agent.git
cd arxiv-paper-summarizer-agent
uv sync
cp .env.example .env            # GEMINI_API_KEY from https://aistudio.google.com/apikey
uv run arxiv-digest digest --categories cs.LG cs.AI --max-papers 8          # Markdown on stdout
uv run arxiv-digest digest --out site/index.html --out site/feed.xml --out digest.md   # format from the suffix
uv run arxiv-digest digest --email --slack     # SMTP settings and SLACK_WEBHOOK_URL in .env (Gmail: an app password)
uv run arxiv-digest ask "Find 2 recent computer vision papers and explain each in one sentence"
```

Measured on the free tier: 5 papers in about 7 s (one call every 5 s with the default limit, 4 in parallel), about 1 s
when they are already cached.

## Tests

```bash
uv run pytest -q      # 22 tests; Gemini, arXiv, SMTP and Slack are faked
```
CI (GitHub Actions) runs ruff and the tests on every push.

## Roadmap
- [x] Deterministic pipeline, structured summaries, cache, rate limiting
- [x] HTML, RSS and email rendering from the same data; Slack webhook
- [ ] Relevance ranking against your interests (Gemini embeddings)
- [ ] Config file, deduplication between runs
- [ ] OpenTelemetry tracing of every step (GenAI semantic conventions)
- [ ] PyPI package (`pip install arxiv-digest`), daily digest site on GitHub Pages

## Project structure
```
src/arxiv_digest/
├── cli.py         arxiv-digest digest | ask
├── pipeline.py    fetch → summarize → Digest
├── fetch.py       arXiv API (categories, newest first, versions stripped, deduplicated)
├── summarize.py   structured summaries, parallel, on-disk cache
├── llm.py         the only Gemini module: client, model, rate limiter, retries
├── agent.py       ask mode (Chat API with tools)
├── render.py      Digest → Markdown, HTML, RSS, email (Jinja)
├── deliver.py     SMTP (STARTTLS, multipart), Slack incoming webhook (Block Kit)
├── models.py      Paper, Summary, Digest
├── templates/     digest.md.j2, digest.html.j2, feed.xml.j2, email.html.j2
└── prompts/       prompt templates
tests/             tests with fakes for Gemini, arXiv, SMTP and Slack
```

## Tech stack
Python 3.12+ · Google Gen AI SDK (Gemini 3.5 Flash-Lite, structured output, function calling) · Pydantic · Jinja · arxiv · uv · pytest · ruff · GitHub Actions

## Licence
MIT, see `LICENSE`.
