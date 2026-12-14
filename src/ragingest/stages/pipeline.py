"""The whole ingestion for one site, in one command and one Logfire trace.

crawl → parse → clean → enrich → chunk → index. Re-running it is the
incremental update: the crawl reports which pages are new / updated /
unchanged / deleted, every later stage is rebuilt from its input (cleaning
has cross-page rules, so per-page rebuilds would be wrong), and the costly
steps are cached — image captions, embeddings, and Qdrant uploads (only new or
changed chunks are sent; chunks of deleted pages are removed).
"""

from __future__ import annotations

import time

import logfire
from pydantic import BaseModel, Field

from ragingest.config.settings import Settings
from ragingest.config.site import SiteConfig
from ragingest.stages.chunk import ChunkReport, chunk_site
from ragingest.stages.clean import CleanReport, clean_site
from ragingest.stages.crawl import CrawlReport, crawl_site
from ragingest.stages.enrich import EnrichReport, enrich_site
from ragingest.stages.index import IndexReport, index_site
from ragingest.stages.parse import ParseReport, parse_site


class PipelineReport(BaseModel):
    site_id: str
    duration_s: float = 0.0
    stage_seconds: dict[str, float] = Field(default_factory=dict)
    crawl: CrawlReport | None = None
    parse: ParseReport | None = None
    clean: CleanReport | None = None
    enrich: EnrichReport | None = None
    chunk: ChunkReport | None = None
    index: IndexReport | None = None


async def run_pipeline(site: SiteConfig, settings: Settings) -> PipelineReport:
    report = PipelineReport(site_id=site.site_id)
    start = time.perf_counter()

    def timed(name: str, began: float) -> None:
        report.stage_seconds[name] = round(time.perf_counter() - began, 1)

    with logfire.span("pipeline {site_id}", site_id=site.site_id) as span:
        t = time.perf_counter()
        report.crawl = await crawl_site(site, settings)
        timed("crawl", t)
        t = time.perf_counter()
        report.parse = parse_site(site, settings)
        timed("parse", t)
        t = time.perf_counter()
        report.clean = clean_site(site, settings)
        timed("clean", t)
        t = time.perf_counter()
        report.enrich = await enrich_site(site, settings)
        timed("enrich", t)
        t = time.perf_counter()
        report.chunk = chunk_site(site, settings)
        timed("chunk", t)
        t = time.perf_counter()
        report.index = index_site(site, settings)
        timed("index", t)

        report.duration_s = round(time.perf_counter() - start, 1)
        span.set_attributes(
            {
                "duration_s": report.duration_s,
                **{f"pages_{k}": v for k, v in report.crawl.page_status.items()},
                "points_upserted": report.index.points_upserted,
                "points_deleted": report.index.points_deleted,
                "embedding_tokens_sent": report.index.tokens_sent,
            }
        )
    return report
