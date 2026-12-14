"""Filesystem store for fetched pages: ``data/raw/<site_id>/<doc_id>.json.gz``.

Keyed by deterministic ``doc_id``, so a re-crawl overwrites in place. Writes go
to a temp file + atomic rename, so a crash never leaves a half-written page.
"""

from __future__ import annotations

import gzip
from collections.abc import Iterator
from pathlib import Path

from ragingest.ids import doc_id_for
from ragingest.models import RawPage


class RawPageStore:
    def __init__(self, data_dir: Path, site_id: str) -> None:
        self.site_id = site_id
        self.root = data_dir / "raw" / site_id
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, url: str) -> Path:
        return self.root / f"{doc_id_for(self.site_id, url)}.json.gz"

    def save(self, page: RawPage) -> Path:
        path = self.path_for(page.url)
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as fh:
            fh.write(page.model_dump_json())
        tmp.replace(path)
        return path

    def __iter__(self) -> Iterator[RawPage]:
        for path in sorted(self.root.glob("*.json.gz")):
            yield self._read(path)

    @staticmethod
    def _read(path: Path) -> RawPage:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return RawPage.model_validate_json(fh.read())
