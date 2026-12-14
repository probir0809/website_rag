"""Stage 7: embed chunks and sync them to Qdrant Cloud (``data/chunks`` → Qdrant)."""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import logfire
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models

from ragingest.chunk.tokens import GemmaTokenizer
from ragingest.config.settings import Settings
from ragingest.config.site import SiteConfig
from ragingest.index.embedder import EmbeddingCache, GeminiEmbeddings, PacedEmbedder
from ragingest.index.qdrant_store import build_point, ensure_collection, hybrid_search, sync_site
from ragingest.index.sparse import Bm25
from ragingest.models import utcnow
from ragingest.storage.store import chunked_store


class IndexReport(BaseModel):
    site_id: str
    started_at: datetime = Field(default_factory=utcnow)
    duration_s: float = 0.0
    collection: str = ""
    embedding_model: str = ""
    embedding_dim: int = 0
    documents: int = 0
    chunks: int = 0
    embedded_via_api: int = 0
    embedded_from_cache: int = 0
    tokens_sent: int = 0
    points_upserted: int = 0  # new or changed chunks uploaded
    points_unchanged: int = 0
    points_deleted: int = 0  # chunks/pages no longer produced
    points_for_site: int = 0

    def save(self, data_dir: Path) -> Path:
        folder = data_dir / "reports" / self.site_id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"index-{self.started_at:%Y%m%dT%H%M%SZ}.json"
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path


def _qdrant(settings: Settings) -> QdrantClient:
    return QdrantClient(
        url=settings.qdrant_url, api_key=settings.qdrant_api_key.get_secret_value(), timeout=60
    )


def _gemini(settings: Settings) -> GeminiEmbeddings:
    return GeminiEmbeddings(
        settings.gemini_api_keys, settings.embedding_model, settings.embedding_dim
    )


def index_site(site: SiteConfig, settings: Settings) -> IndexReport:
    start = time.perf_counter()
    report = IndexReport(
        site_id=site.site_id,
        embedding_model=settings.embedding_model,
        embedding_dim=settings.embedding_dim,
    )
    docs = list(chunked_store(settings.data_dir, site.site_id))
    chunks = [c for d in docs for c in d.chunks]
    if not chunks:  # syncing nothing would delete the whole site from the index
        raise ValueError(f"no chunks for {site.site_id!r}; run `ragingest chunk` first")
    report.documents, report.chunks = len(docs), len(chunks)
    texts = [c.embed_text for c in chunks]

    with logfire.span("stage.index {site_id}", site_id=site.site_id) as span:
        cache = EmbeddingCache(
            settings.data_dir / "cache" / "embeddings",
            namespace=f"{settings.embedding_model}-{settings.embedding_dim}-RETRIEVAL_DOCUMENT",
        )
        embedder = PacedEmbedder(_gemini(settings).documents, GemmaTokenizer().count, cache)
        with logfire.span("embed dense"):
            dense = embedder.embed(texts)
        with logfire.span("embed bm25"):
            sparse = Bm25(settings.data_dir / "cache" / "fastembed").documents(texts)

        client = _qdrant(settings)
        report.collection = ensure_collection(
            client, settings.qdrant_collection_alias, settings.embedding_dim
        )
        points = [build_point(c, d, s) for c, d, s in zip(chunks, dense, sparse, strict=True)]
        with logfire.span("qdrant sync"):
            sync = sync_site(client, report.collection, site.site_id, points)
            report.points_upserted, report.points_unchanged, report.points_deleted = sync
        report.points_for_site = client.count(
            report.collection,
            count_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="site_id", match=models.MatchValue(value=site.site_id)
                    )
                ]
            ),
            exact=True,
        ).count

        report.embedded_via_api = embedder.sent
        report.embedded_from_cache = embedder.cached
        report.tokens_sent = embedder.tokens_sent
        report.duration_s = round(time.perf_counter() - start, 2)
        span.set_attributes(report.model_dump(mode="json", exclude={"started_at"}))

    path = report.save(settings.data_dir)
    logfire.info("Index report written to {path}", path=str(path))
    return report


def search_site(
    site: SiteConfig, settings: Settings, query: str, limit: int = 5
) -> list[models.ScoredPoint]:
    with logfire.span("search {site_id}: {query}", site_id=site.site_id, query=query):
        return hybrid_search(
            _qdrant(settings),
            settings.qdrant_collection_alias,
            site_id=site.site_id,
            dense=_gemini(settings).query(query),
            sparse=Bm25(settings.data_dir / "cache" / "fastembed").query(query),
            limit=limit,
        )
