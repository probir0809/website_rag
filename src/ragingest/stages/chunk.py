"""Stage 6: structure-first chunking (``data/enriched`` → ``data/chunks``)."""

from __future__ import annotations

import statistics
import time
from datetime import datetime
from pathlib import Path

import logfire
from pydantic import BaseModel, Field

from ragingest.chunk.chunker import CHUNKER_VERSION, HARD_TOKENS, TARGET_TOKENS, chunk_document
from ragingest.chunk.tokens import GemmaTokenizer
from ragingest.clean.review import review_filename
from ragingest.config.settings import Settings
from ragingest.config.site import SiteConfig
from ragingest.models import ChunkedDocument, utcnow
from ragingest.storage.store import chunked_store, enriched_store

BUCKETS = [(0, 100), (100, 300), (300, 500), (500, 800), (800, None)]


class ChunkReport(BaseModel):
    site_id: str
    started_at: datetime = Field(default_factory=utcnow)
    duration_s: float = 0.0
    chunker: str = CHUNKER_VERSION
    target_tokens: int = TARGET_TOKENS
    hard_tokens: int = HARD_TOKENS
    documents: int = 0
    chunks: int = 0
    tokens: dict[str, float] = Field(default_factory=dict)  # min / median / p90 / max
    size_buckets: dict[str, int] = Field(default_factory=dict)  # "300-500" → count
    over_hard: dict[str, int] = Field(default_factory=dict)  # section url → tokens
    review_dir: str = ""

    def save(self, data_dir: Path) -> Path:
        folder = data_dir / "reports" / self.site_id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"chunk-{self.started_at:%Y%m%dT%H%M%SZ}.json"
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path


def render_chunk_review(doc: ChunkedDocument) -> str:
    lines = [
        f"# Chunks: {doc.title}",
        "",
        f"**Live page:** <{doc.url}>  ",
        f"**Chunks:** {len(doc.chunks)} · tokens: "
        + ", ".join(str(c.token_count) for c in doc.chunks),
        "",
    ]
    for c in doc.chunks:
        lines += [
            "---",
            "",
            f"## Chunk {c.chunk_index} · {c.token_count} tokens · <{c.section_url}>",
            "",
            f"**Embedding header:** `{c.embed_text.split(chr(10), 1)[0]}`",
            "",
            c.text,
            "",
        ]
    return "\n".join(lines) + "\n"


def chunk_site(site: SiteConfig, settings: Settings) -> ChunkReport:
    start = time.perf_counter()
    report = ChunkReport(site_id=site.site_id)
    tokenizer = GemmaTokenizer()
    out = chunked_store(settings.data_dir, site.site_id)
    out.clear()  # fully derived from enriched docs
    review_dir = settings.data_dir / "review" / site.site_id / "chunks"
    review_dir.mkdir(parents=True, exist_ok=True)
    for old in review_dir.glob("*.md"):
        old.unlink()

    sizes: list[int] = []
    with logfire.span("stage.chunk {site_id}", site_id=site.site_id) as span:
        for doc in enriched_store(settings.data_dir, site.site_id):
            chunks = chunk_document(doc, tokenizer)
            chunked = ChunkedDocument(
                doc_id=doc.doc_id,
                site_id=doc.site_id,
                url=doc.url,
                title=doc.title,
                content_hash=doc.content_hash,
                chunker=CHUNKER_VERSION,
                chunks=chunks,
            )
            out.save(chunked)
            (review_dir / review_filename(doc.url)).write_text(
                render_chunk_review(chunked), encoding="utf-8"
            )
            report.documents += 1
            sizes += [c.token_count for c in chunks]
            report.over_hard |= {
                c.section_url: c.token_count for c in chunks if c.token_count > HARD_TOKENS
            }

        report.chunks = len(sizes)
        if sizes:
            ordered = sorted(sizes)
            report.tokens = {
                "min": ordered[0],
                "median": statistics.median(ordered),
                "p90": ordered[int(0.9 * (len(ordered) - 1))],
                "max": ordered[-1],
            }
        for lo, hi in BUCKETS:
            label = f"{lo}-{hi}" if hi else f">{lo}"
            report.size_buckets[label] = sum(lo <= s < (hi or 10**9) for s in sizes)
        report.review_dir = str(review_dir)
        report.duration_s = round(time.perf_counter() - start, 2)
        span.set_attributes({"documents": report.documents, "chunks": report.chunks})

    path = report.save(settings.data_dir)
    logfire.info("Chunk report written to {path}", path=str(path))
    return report
