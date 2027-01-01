# arxiv-paper-summarizer-agent

[![CI](https://github.com/ZOUARIWassim/arxiv-paper-summarizer-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/ZOUARIWassim/arxiv-paper-summarizer-agent/actions/workflows/ci.yml)

`arxiv-digest`: daily digests of the newest arXiv papers, summarized with Gemini. Two modes:

- **`digest`**: deterministic pipeline for a regular digest: fetch the newest papers of some categories, optionally
  keep only the ones closest to your interests (Gemini embeddings), then one structured summary per paper (TL;DR, contributions, why it matters, tags), in parallel and cached; rendered as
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
digest:  fetch (arXiv API, newest first) → rank (Gemini embeddings vs --interest, cosine, top N; optional)
         → summarize (Gemini, JSON schema, 4 in parallel, cached by arXiv id)
         → render (Jinja: Markdown, HTML, RSS, email) → deliver (files, SMTP, Slack webhook)
ask:     Gemini chat with tools: search_arxiv(categories, max_results), summarize_abstract(title, abstract)
```
- **Relevance ranking:** with `--interest`, the `--pool` newest papers (default 50) and your interests are embedded
  with `gemini-embedding-2` (768 dimensions); each paper scores its cosine similarity to its *closest* interest, and
  only the top `--max-papers` are summarized (embeddings are cheap, summaries are not). Paper embeddings are cached by
  arXiv id. Scores are relative (a real run spread 50 papers between 0.65 and 0.79), so the digest keeps a top N
  rather than applying a threshold.
- **Config file + dedup:** `arxiv-digest init` writes a commented `arxiv-digest.toml` (categories, interests, pool,
  outputs, channels); flags override it. Unknown keys are errors, so a typo (`max_paper`) is not silently ignored.
  With `dedup = true`, papers already in a digest are remembered in `.cache/seen.json` (30 days) and skipped next
  time; they are recorded only after every output and delivery succeeded, so a failed run is retried.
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
uv run arxiv-digest init        # writes arxiv-digest.toml: edit categories, interests, outputs, channels
uv run arxiv-digest digest      # everything from the config; run it again tomorrow: only new papers
uv run arxiv-digest digest --categories cs.LG cs.AI --max-papers 8          # Markdown on stdout
uv run arxiv-digest digest --categories cs.LG cs.AI cs.CV --pool 50 --max-papers 5 \
    --interest "LLM agents that use tools" --interest "diffusion models for image and video generation"
uv run arxiv-digest digest --out site/index.html --out site/feed.xml --out digest.md   # format from the suffix
uv run arxiv-digest digest --email --slack     # SMTP settings and SLACK_WEBHOOK_URL in .env (Gmail: an app password)
uv run arxiv-digest ask "Find 2 recent computer vision papers and explain each in one sentence"
```

Measured on the free tier (2027-01-01): ranking 50 papers and summarizing the top 5 takes about 26 s cold, almost
all of it the 5 summaries at one call every 5 s (`GEMINI_RPM=12`); about 2 s when everything is cached.

## Observability (OpenTelemetry)

Every step is a span: `digest` → `fetch arxiv`, `rank` (→ `embeddings …`), `summarize` (→ one `summarize paper` per
paper, across the worker threads) → `render`, `deliver slack|email`. Gemini calls follow the
[GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/): `generate_content <model>` and
`embeddings <model>` CLIENT spans with `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.response.model`,
`gen_ai.usage.input_tokens`/`output_tokens`; `ask` is an `invoke_agent` span with `execute_tool` children (the chat turns the SDK makes inside
`send_message` for automatic function calling are not separate spans).

- One span per request attempt, opened **after** the rate-limit wait: span durations are model latency, the wait is a
  sibling `rate limit wait` span, a retry shows as a failed attempt (`error.type=429`), `retry backoff`, next attempt.
- Off by default and free without an exporter: the package depends on `opentelemetry-api` only.

```bash
pip install 'arxiv-digest[otel]'            # or: uv sync --all-extras
docker run -d --rm --name jaeger -p 16686:16686 -p 4318:4318 jaegertracing/jaeger:latest
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 arxiv-digest digest   # then open http://localhost:16686
OTEL_TRACES_EXPORTER=console arxiv-digest digest                         # or print spans to stdout
```

Any OTLP backend works with the standard `OTEL_*` variables (endpoint, headers, `OTEL_SERVICE_NAME`).

![Trace of a cold digest in Jaeger: 5 summaries, about 1 s of model latency each, the rest is waiting for the free-tier quota](docs/jaeger-trace.png)

A cold run (50 papers ranked, 5 summarized) takes 24 s; the trace shows where: fetch 0.5 s, rank 2.5 s
(15,663 embedding tokens), each summary 0.9 s of model latency, and 5 to 19 s of `rate limit wait` per summary at
12 requests per minute.

## Tests

```bash
uv run pytest -q      # 61 tests; Gemini, arXiv, SMTP and Slack are faked, spans checked in memory
```
CI (GitHub Actions) runs ruff and the tests on every push.

## Roadmap
- [x] Deterministic pipeline, structured summaries, cache, rate limiting
- [x] HTML, RSS and email rendering from the same data; Slack webhook
- [x] Relevance ranking against your interests (Gemini embeddings)
- [x] Config file, deduplication between runs
- [x] OpenTelemetry tracing of every step (GenAI semantic conventions)
- [ ] PyPI package (`pip install arxiv-digest`), daily digest site on GitHub Pages

## Project structure
```
src/arxiv_digest/
├── cli.py         arxiv-digest digest | ask | init
├── config.py      arxiv-digest.toml (validated with Pydantic), flags override it
├── dedup.py       papers already sent (.cache/seen.json)
├── env.py         .env from the current directory
├── pipeline.py    fetch → rank → summarize → Digest
├── rank.py        embeddings (cached), cosine similarity, top N
├── fetch.py       arXiv API (categories, newest first, versions stripped, deduplicated)
├── summarize.py   structured summaries, parallel, on-disk cache
├── llm.py         the only Gemini module: client, models, rate limiter, retries, embeddings
├── tracing.py     OpenTelemetry setup (OTLP or console), GenAI attributes, context for worker threads
├── agent.py       ask mode (Chat API with tools)
├── render.py      Digest → Markdown, HTML, RSS, email (Jinja)
├── deliver.py     SMTP (STARTTLS, multipart), Slack incoming webhook (Block Kit)
├── models.py      Paper, Summary, Digest
├── templates/     digest.md.j2, digest.html.j2, feed.xml.j2, email.html.j2
├── example-config.toml   what `arxiv-digest init` writes
└── prompts/       prompt templates
tests/             tests with fakes for Gemini, arXiv, SMTP and Slack
```

## Tech stack
Python 3.12+ · Google Gen AI SDK (Gemini 3.5 Flash-Lite, structured output, function calling, Gemini Embedding 2) · Pydantic · Jinja · arxiv · OpenTelemetry · uv · pytest · ruff · GitHub Actions

## Licence
MIT, see `LICENSE`.
