"""Filesystem store for stage artifacts: ``data/<stage>/<site_id>/<doc_id>.json.gz``.

Keyed by deterministic ``doc_id``, so a re-run overwrites in place. Writes go
to a temp file + atomic rename, so a crash never leaves a half-written file.
"""

from __future__ import annotations

import gzip
from collections.abc import Iterator
from pathlib import Path

from ragingest.ids import doc_id_for
from ragingest.models import ParsedDocument, RawPage


class ArtifactStore[T: (RawPage, ParsedDocument)]:
    def __init__(self, data_dir: Path, stage: str, site_id: str, model: type[T]) -> None:
        self.site_id = site_id
        self.model: type[T] = model
        self.root = data_dir / stage / site_id
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, url: str) -> Path:
        return self.root / f"{doc_id_for(self.site_id, url)}.json.gz"

    def save(self, item: T) -> Path:
        path = self.path_for(item.url)
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as fh:
            fh.write(item.model_dump_json())
        tmp.replace(path)
        return path

    def __iter__(self) -> Iterator[T]:
        for path in sorted(self.root.glob("*.json.gz")):
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                yield self.model.model_validate_json(fh.read())


def raw_store(data_dir: Path, site_id: str) -> ArtifactStore[RawPage]:
    return ArtifactStore(data_dir, "raw", site_id, RawPage)


def parsed_store(data_dir: Path, site_id: str) -> ArtifactStore[ParsedDocument]:
    return ArtifactStore(data_dir, "parsed", site_id, ParsedDocument)
