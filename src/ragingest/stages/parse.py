"""Stage 3: parse every raw page into a ParsedDocument (``data/parsed/<site_id>/``)."""

from __future__ import annotations

import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import logfire
from pydantic import BaseModel, Field

from ragingest.config.settings import Settings
from ragingest.config.site import SiteConfig
from ragingest.models import utcnow
from ragingest.parse.html_parser import parse_html
from ragingest.stages.crawl import PageFailure
from ragingest.storage.store import parsed_store, raw_store


class ParseReport(BaseModel):
    site_id: str
    started_at: datetime = Field(default_factory=utcnow)
    duration_s: float = 0.0
    documents: int = 0
    elements: Counter[str] = Field(default_factory=Counter)  # element type → count
    empty_documents: list[str] = Field(default_factory=list)  # parsed, but no elements
    failures: list[PageFailure] = Field(default_factory=list)

    def save(self, data_dir: Path) -> Path:
        folder = data_dir / "reports" / self.site_id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"parse-{self.started_at:%Y%m%dT%H%M%SZ}.json"
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path


def parse_site(site: SiteConfig, settings: Settings) -> ParseReport:
    start = time.perf_counter()
    report = ParseReport(site_id=site.site_id)
    out = parsed_store(settings.data_dir, site.site_id)

    with logfire.span("stage.parse {site_id}", site_id=site.site_id) as span:
        for page in raw_store(settings.data_dir, site.site_id):
            with logfire.span("parse {url}", url=page.url) as page_span:
                try:
                    doc = parse_html(page, site.extraction)
                except Exception as exc:  # one bad page must not stop the stage
                    logfire.exception("Parse failed for {url}", url=page.url)
                    report.failures.append(PageFailure(url=page.url, error=repr(exc)))
                    continue
                out.save(doc)
                report.documents += 1
                report.elements.update(e.type.value for e in doc.elements)
                if not doc.elements:
                    report.empty_documents.append(page.url)
                page_span.set_attributes({"elements": len(doc.elements), "title": doc.title})

        report.duration_s = round(time.perf_counter() - start, 2)
        span.set_attributes({"documents": report.documents, "failures": len(report.failures)})

    path = report.save(settings.data_dir)
    logfire.info("Parse report written to {path}", path=str(path))
    return report
