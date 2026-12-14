# ragingest

Production-grade, **layout-aware website ingestion pipeline** for RAG: turn any
website into a clean, structure-aware chunked, hybrid-searchable Qdrant index that
powers a per-website chatbot.

```
discover → fetch → parse (layout-aware) → clean → enrich (image captions) → chunk (structure-first) → embed → Qdrant
```

> 🚧 Work in progress. Full architecture, design decisions and retrieval
> benchmarks will land here as the stages are implemented.

## Status

| Stage | State |
|---|---|
| Config, data contracts, CLI, observability (Logfire), pre-flight checks | ✅ |
| Discovery (sitemap, robots.txt + Content-Signal) & polite async fetching | ✅ |
| JS rendering only when content needs it (Playwright), with per-page reason | ✅ |
| Layout-aware HTML parsing (typed element tree) | ✅ |
| Cleaning: generic rules + per-site YAML rules, every drop counted | ✅ |
| Parse/clean evaluation: word recall & precision, structure checks, golden pages, review files | ✅ |
| Layout-aware image captioning (Gemini vision + section context, cached, SVG rasterised) | ✅ |
| Structure-first chunking (300–500 tokens, code/tables kept whole, lead-ins kept with what they introduce) | ✅ |
| Gemini embeddings (free-tier paced, cached) + Qdrant hybrid index (dense + BM25, per-site, idempotent) | ✅ |
| Incremental updates: re-run reports new / updated / unchanged / deleted pages; only changed chunks are embedded and uploaded; removed pages are deleted from Qdrant | ✅ |
| Retrieval evaluation | ⏳ |

## Quick start

```bash
cp .env.example .env          # add Gemini + Qdrant keys (free tiers)
make install                  # uv sync + git hooks
make check                    # verify Qdrant / Gemini / Logfire
uv run ragingest sites show fastapi_docs
uv run playwright install chromium-headless-shell   # only needed for JS-rendered sites
uv run ragingest crawl fastapi_docs                 # → data/raw/fastapi_docs/
uv run ragingest parse fastapi_docs                 # → data/parsed/fastapi_docs/
uv run ragingest clean fastapi_docs                 # → data/clean/fastapi_docs/
uv run ragingest enrich fastapi_docs                # → data/enriched/fastapi_docs/
uv run ragingest chunk fastapi_docs                 # → data/chunks/fastapi_docs/
uv run ragingest index fastapi_docs                 # → Qdrant Cloud (alias website_rag)
uv run ragingest run fastapi_docs                   # all stages in one go (one Logfire trace); re-run to apply site changes
uv run ragingest search fastapi_docs "How do I declare a path parameter?"
```

Without uv: `pip install -r requirements.txt && pip install -e .` (Python 3.12+).

Adding a website = adding one YAML file in [`configs/sites/`](configs/sites/).

## Development

```bash
make ci      # ruff format/lint + mypy --strict + unit tests
```
