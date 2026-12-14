"""Typed data contracts between pipeline stages.

Each stage consumes one model and emits the next, and every artifact is
persisted as JSON under ``data/<stage>/<site_id>/``. That makes any stage
re-runnable in isolation (e.g. re-chunk without re-crawling) and makes runs
reproducible and debuggable.

    discover → fetch → RawPage → parse → ParsedDocument → clean → CleanDocument
             → chunk → Chunk[] → embed + index → Qdrant
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, computed_field

SCHEMA_VERSION = 1


def utcnow() -> datetime:
    return datetime.now(UTC)


class _Contract(BaseModel):
    """Base for persisted artifacts: strict, immutable, versioned."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: int = SCHEMA_VERSION


# --------------------------------------------------------------------- fetch ---


class RawPage(_Contract):
    site_id: str
    url: str  # canonical URL (what we key on)
    final_url: str  # after redirects
    status_code: int
    content_type: str
    html: str
    html_hash: str
    fetched_at: datetime = Field(default_factory=utcnow)
    elapsed_ms: float
    rendered: bool = False  # True if a headless browser executed JS
    render_reason: str | None = None  # why we did / didn't render (auditable)
    render_metrics: dict[str, float | int | str] = Field(default_factory=dict)


# --------------------------------------------------------------------- parse ---


class ElementType(StrEnum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST = "list"
    TABLE = "table"
    CODE = "code"
    CALLOUT = "callout"  # admonitions: note / warning / tip
    QUOTE = "quote"
    IMAGE = "image"  # alt text / caption only


class Link(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    url: str
    text: str


class Element(BaseModel):
    """One layout block of a page, in reading order."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: ElementType
    text: str  # markdown rendering of the block (tables → markdown tables)
    heading_path: list[str] = Field(default_factory=list)  # ["Security", "OAuth2 scopes"]
    level: int | None = None  # heading level 1-6
    language: str | None = None  # code language, if known
    attrs: dict[str, Any] = Field(default_factory=dict)  # e.g. callout kind, image src
    links: list[Link] = Field(default_factory=list)  # hyperlinks inside this block, for citations


class ParsedDocument(_Contract):
    doc_id: str
    site_id: str
    url: str
    title: str
    description: str | None = None
    language: str | None = None
    elements: list[Element]
    html_hash: str  # ties the document back to the exact fetched bytes
    parser: str  # e.g. "html-dom/1", "docling/2.x"
    parsed_at: datetime = Field(default_factory=utcnow)


# --------------------------------------------------------------------- clean ---


class CleanDocument(ParsedDocument):
    content_hash: str  # hash of cleaned text → drives incremental re-indexing
    cleaning_stats: dict[str, int] = Field(default_factory=dict)  # what was removed, and why


# --------------------------------------------------------------------- chunk ---


class Chunk(_Contract):
    chunk_id: str  # deterministic UUIDv5 → Qdrant point id
    doc_id: str
    site_id: str
    url: str
    title: str
    chunk_index: int
    heading_path: list[str]
    text: str  # what the LLM sees as context
    embed_text: str  # text + contextual header; what gets embedded
    element_types: list[ElementType]
    token_count: int
    content_hash: str
    anchor: str | None = None  # id of the section heading, for deep links
    created_at: datetime = Field(default_factory=utcnow)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def section_url(self) -> str:
        """Deep link to the chunk's section (``url#anchor``), used for citations."""
        return f"{self.url}#{self.anchor}" if self.anchor else self.url


class ChunkedDocument(_Contract):
    """All chunks of one page, stored together (one file per page)."""

    doc_id: str
    site_id: str
    url: str
    title: str
    content_hash: str  # of the source document
    chunker: str  # e.g. "structure/1"
    chunks: list[Chunk]


# ----------------------------------------------------------------- run state ---


class PageStatus(StrEnum):
    NEW = "new"
    UNCHANGED = "unchanged"  # same content hash → skipped
    UPDATED = "updated"
    FAILED = "failed"
    SKIPPED = "skipped"  # out of scope, robots disallow, non-HTML, too thin ...
    DELETED = "deleted"  # disappeared from the site → chunks removed
