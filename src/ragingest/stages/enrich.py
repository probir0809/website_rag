"""Stage 5: layout-aware image captioning (``data/clean`` → ``data/enriched``)."""

from __future__ import annotations

import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import httpx
import logfire
from pydantic import BaseModel, Field

from ragingest.config.settings import Settings
from ragingest.config.site import SiteConfig
from ragingest.enrich.enricher import ImageRecord, enrich_documents
from ragingest.enrich.images import CaptionCache, GeminiCaptioner, download_image, rasterize_svg
from ragingest.models import utcnow
from ragingest.storage.store import clean_store, enriched_store


class EnrichReport(BaseModel):
    site_id: str
    started_at: datetime = Field(default_factory=utcnow)
    duration_s: float = 0.0
    caption_model: str = ""
    images: Counter[str] = Field(default_factory=Counter)  # status → count
    failures: dict[str, str] = Field(default_factory=dict)  # image src → error
    review_file: str = ""

    def save(self, data_dir: Path) -> Path:
        folder = data_dir / "reports" / self.site_id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"enrich-{self.started_at:%Y%m%dT%H%M%SZ}.json"
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path


def render_image_review(records: list[ImageRecord]) -> str:
    lines = [
        "# Image captions review",
        "",
        "Each image with the layout context sent to Gemini and the caption it returned.",
        "",
    ]
    for r in records:
        lines += [
            "---",
            "",
            f"### [{r.status}] {r.section or '(top of page)'}",
            f"**Page:** <{r.page_url}>  ",
            f"**Image:** <{r.src}>",
            "",
            f"![image]({r.src})",
            "",
            "<details><summary>Layout context sent to the model</summary>",
            "",
            "```",
            r.context,
            "```",
            "</details>",
            "",
        ]
        if r.caption:
            lines += [f"**Caption:** {r.caption}", ""]
        if r.visible_text:
            lines += [f"**Visible text:** {r.visible_text}", ""]
        if r.error:
            lines += [f"**Error:** `{r.error}`", ""]
    return "\n".join(lines) + "\n"


async def enrich_site(site: SiteConfig, settings: Settings) -> EnrichReport:
    start = time.perf_counter()
    report = EnrichReport(site_id=site.site_id, caption_model=settings.caption_model)
    captioner = GeminiCaptioner(settings.gemini_api_key.get_secret_value(), settings.caption_model)
    cache = CaptionCache(settings.data_dir / "cache" / "captions")

    with logfire.span("stage.enrich {site_id}", site_id=site.site_id) as span:
        docs = list(clean_store(settings.data_dir, site.site_id))
        async with httpx.AsyncClient(timeout=site.crawl.timeout_seconds) as client:

            async def fetch(url: str) -> tuple[bytes, str]:
                return await download_image(client, url, site.crawl.user_agent)

            result = await enrich_documents(
                docs,
                captioner=captioner,
                cache=cache,
                fetch=fetch,
                rasterize=rasterize_svg,
                in_scope=site.is_own_host,
            )

        out = enriched_store(settings.data_dir, site.site_id)
        out.clear()  # fully derived from clean docs
        for doc in result.documents:
            out.save(doc)

        review = settings.data_dir / "review" / site.site_id / "_images.md"
        review.parent.mkdir(parents=True, exist_ok=True)
        review.write_text(render_image_review(result.records), encoding="utf-8")

        report.images = result.status_counts
        report.failures = {r.src: r.error for r in result.records if r.status == "failed"}
        report.review_file = str(review)
        report.duration_s = round(time.perf_counter() - start, 2)
        span.set_attributes({"images": sum(report.images.values()), **dict(report.images)})

    path = report.save(settings.data_dir)
    logfire.info("Enrich report written to {path}", path=str(path))
    return report
