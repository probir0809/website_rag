"""Stage 4: clean parsed documents (``data/parsed`` → ``data/clean``)."""

from __future__ import annotations

import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import logfire
from pydantic import BaseModel, Field

from ragingest.clean.cleaner import clean_documents
from ragingest.clean.review import write_reviews
from ragingest.config.settings import Settings
from ragingest.config.site import SiteConfig
from ragingest.models import utcnow
from ragingest.storage.store import clean_store, parsed_store


class CleanReport(BaseModel):
    site_id: str
    started_at: datetime = Field(default_factory=utcnow)
    duration_s: float = 0.0
    documents_in: int = 0
    documents_out: int = 0
    elements_in: int = 0
    elements_out: int = 0
    elements_dropped: Counter[str] = Field(default_factory=Counter)  # reason → count
    documents_dropped: dict[str, str] = Field(default_factory=dict)  # url → reason
    review_dir: str = ""  # human review files (markdown, one per page)

    def save(self, data_dir: Path) -> Path:
        folder = data_dir / "reports" / self.site_id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"clean-{self.started_at:%Y%m%dT%H%M%SZ}.json"
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path


def clean_site(site: SiteConfig, settings: Settings) -> CleanReport:
    start = time.perf_counter()
    with logfire.span("stage.clean {site_id}", site_id=site.site_id) as span:
        docs = list(parsed_store(settings.data_dir, site.site_id))
        result = clean_documents(docs, site.cleaning)

        out = clean_store(settings.data_dir, site.site_id)
        out.clear()  # fully derived from parsed docs: no stale leftovers
        for doc in result.documents:
            out.save(doc)
        review_dir = settings.data_dir / "review" / site.site_id
        write_reviews(review_dir, result.documents, result.removed)

        report = CleanReport(
            site_id=site.site_id,
            documents_in=len(docs),
            documents_out=len(result.documents),
            elements_in=sum(len(d.elements) for d in docs),
            elements_out=sum(len(d.elements) for d in result.documents),
            elements_dropped=result.elements_dropped,
            documents_dropped=result.documents_dropped,
            duration_s=round(time.perf_counter() - start, 2),
            review_dir=str(review_dir),
        )
        span.set_attributes(
            {
                "documents_out": report.documents_out,
                "elements_out": report.elements_out,
                "elements_dropped": report.elements_in - report.elements_out,
            }
        )
    path = report.save(settings.data_dir)
    logfire.info("Clean report written to {path}", path=str(path))
    return report
