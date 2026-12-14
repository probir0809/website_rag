"""Filesystem store for stage artifacts: ``data/<stage>/<site_id>/<doc_id>.json[.gz]``.

Raw pages (full HTML, ~8x compressible) are gzipped; parsed and clean documents
are plain indented JSON so they can be opened and inspected directly.

Keyed by deterministic ``doc_id``, so a re-run overwrites in place. Writes go
to a temp file + atomic rename, so a crash never leaves a half-written file.
"""

from __future__ import annotations

import gzip
from collections.abc import Iterator
from pathlib import Path
from typing import cast

from ragingest.ids import doc_id_for
from ragingest.models import ChunkedDocument, CleanDocument, ParsedDocument, RawPage


class ArtifactStore[T: RawPage | ParsedDocument | ChunkedDocument]:
    def __init__(
        self, data_dir: Path, stage: str, site_id: str, model: type[T], *, compress: bool
    ) -> None:
        self.site_id = site_id
        self.compress = compress
        self.suffix = ".json.gz" if compress else ".json"
        self.model: type[T] = model
        self.root = data_dir / stage / site_id
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, url: str) -> Path:
        return self.root / f"{doc_id_for(self.site_id, url)}{self.suffix}"

    def save(self, item: T) -> Path:
        path = self.path_for(item.url)
        tmp = path.with_name(path.name + ".tmp")
        if self.compress:
            with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as fh:
                fh.write(item.model_dump_json(exclude_computed_fields=True))
        else:
            # computed fields are derived on load; storing them would fail strict validation
            text = item.model_dump_json(indent=2, exclude_computed_fields=True)
            tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
        return path

    def clear(self) -> None:
        """Remove all artifacts (for stages whose output is fully derived each run)."""
        for path in self.root.glob(f"*{self.suffix}"):
            path.unlink()

    def __iter__(self) -> Iterator[T]:
        for path in sorted(self.root.glob(f"*{self.suffix}")):
            if self.compress:
                with gzip.open(path, "rt", encoding="utf-8") as fh:
                    text = fh.read()
            else:
                text = path.read_text(encoding="utf-8")
            yield cast(T, self.model.model_validate_json(text))


def raw_store(data_dir: Path, site_id: str) -> ArtifactStore[RawPage]:
    return ArtifactStore(data_dir, "raw", site_id, RawPage, compress=True)


def parsed_store(data_dir: Path, site_id: str) -> ArtifactStore[ParsedDocument]:
    return ArtifactStore(data_dir, "parsed", site_id, ParsedDocument, compress=False)


def clean_store(data_dir: Path, site_id: str) -> ArtifactStore[CleanDocument]:
    return ArtifactStore(data_dir, "clean", site_id, CleanDocument, compress=False)


def enriched_store(data_dir: Path, site_id: str) -> ArtifactStore[CleanDocument]:
    return ArtifactStore(data_dir, "enriched", site_id, CleanDocument, compress=False)


def chunked_store(data_dir: Path, site_id: str) -> ArtifactStore[ChunkedDocument]:
    return ArtifactStore(data_dir, "chunks", site_id, ChunkedDocument, compress=False)
