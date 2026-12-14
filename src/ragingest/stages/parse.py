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
from ragingest.parse.fidelity import PageQuality, measure
from ragingest.parse.html_parser import parse_html
from ragingest.stages.crawl import PageFailure
from ragingest.storage.store import parsed_store, raw_store

FLAG_BELOW = 0.99


class ParseReport(BaseModel):
    site_id: str
    started_at: datetime = Field(default_factory=utcnow)
    duration_s: float = 0.0
    documents: int = 0
    elements: Counter[str] = Field(default_factory=Counter)  # element type → count
    empty_documents: list[str] = Field(default_factory=list)  # parsed, but no elements
    mean_recall: float = 0.0  # share of source words that reached the output
    mean_precision: float = 0.0  # share of output words found in the source
    flagged: list[PageQuality] = Field(default_factory=list)  # below threshold / structure diff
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
    out.clear()  # fully derived from raw pages: a page deleted by the crawl must go too

    qualities: list[PageQuality] = []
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
                quality = measure(page, doc, site.extraction)
                qualities.append(quality)
                page_span.set_attributes(
                    {
                        "elements": len(doc.elements),
                        "title": doc.title,
                        "recall": quality.recall,
                        "precision": quality.precision,
                    }
                )

        if qualities:
            report.mean_recall = round(sum(q.recall for q in qualities) / len(qualities), 4)
            report.mean_precision = round(sum(q.precision for q in qualities) / len(qualities), 4)
        report.flagged = [
            q for q in qualities if q.structure or min(q.recall, q.precision) < FLAG_BELOW
        ]
        report.duration_s = round(time.perf_counter() - start, 2)
        span.set_attributes({"documents": report.documents, "failures": len(report.failures)})

    path = report.save(settings.data_dir)
    logfire.info("Parse report written to {path}", path=str(path))
    return report
