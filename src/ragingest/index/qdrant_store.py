"""Qdrant collection management, idempotent per-site sync, and hybrid search.

* Readers use the alias (``website_rag``); data lives in a versioned physical
  collection (``website_rag_v1``) so a future re-index can be built alongside
  and switched over by moving the alias.
* Each point holds a dense Gemini vector and a BM25 sparse vector (Qdrant
  applies IDF server-side), and the chunk as payload for answers + citations.
* Point id = deterministic chunk id. A sync compares with what is stored for
  *that site*: only new/changed points are uploaded, points no longer produced
  are deleted, and other sites are never touched.
"""

from __future__ import annotations

from typing import NamedTuple

from qdrant_client import QdrantClient, models

from ragingest.models import Chunk

DENSE = "dense"
SPARSE = "bm25"
PROTECTED_PREFIX = "enterprise_rag"  # pre-existing collections: never touch
UPSERT_BATCH = 64


def _check_not_protected(name: str) -> None:
    if name.startswith(PROTECTED_PREFIX):
        raise ValueError(f"refusing to use protected collection {name!r}")


def ensure_collection(client: QdrantClient, alias: str, dim: int) -> str:
    """Create the physical collection + alias if missing; return the physical name."""
    _check_not_protected(alias)
    aliases = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}
    name = aliases.get(alias) or f"{alias}_v1"
    _check_not_protected(name)

    if not client.collection_exists(name):
        client.create_collection(
            name,
            vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        client.create_payload_index(
            name,
            "site_id",
            models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True),
        )
        client.create_payload_index(name, "doc_id", models.PayloadSchemaType.KEYWORD)
    else:
        vectors = client.get_collection(name).config.params.vectors
        size = vectors[DENSE].size if isinstance(vectors, dict) and DENSE in vectors else None
        if size != dim:
            raise ValueError(f"{name!r} has {size}-dim vectors; settings ask for {dim}")

    if alias not in aliases:
        client.update_collection_aliases(
            change_aliases_operations=[
                models.CreateAliasOperation(
                    create_alias=models.CreateAlias(collection_name=name, alias_name=alias)
                )
            ]
        )
    return name


def build_point(
    chunk: Chunk, dense: list[float], sparse: models.SparseVector
) -> models.PointStruct:
    return models.PointStruct(
        id=chunk.chunk_id,
        vector={DENSE: dense, SPARSE: sparse},
        payload=chunk.model_dump(mode="json", exclude={"embed_text"}),  # incl. section_url
    )


def _site_filter(site_id: str) -> models.Filter:
    return models.Filter(
        must=[models.FieldCondition(key="site_id", match=models.MatchValue(value=site_id))]
    )


class SyncResult(NamedTuple):
    upserted: int
    unchanged: int
    deleted: int


def _stored_hashes(client: QdrantClient, collection: str, site_id: str) -> dict[str, str]:
    """point id → content_hash for every point of this site already in Qdrant."""
    stored: dict[str, str] = {}
    offset: models.ExtendedPointId | None = None
    while True:
        points, offset = client.scroll(
            collection,
            scroll_filter=_site_filter(site_id),
            with_payload=["content_hash"],
            limit=1000,
            offset=offset,
        )
        stored |= {str(p.id): str((p.payload or {}).get("content_hash")) for p in points}
        if offset is None:
            return stored


def sync_site(
    client: QdrantClient, collection: str, site_id: str, points: list[models.PointStruct]
) -> SyncResult:
    """Make this site's points in Qdrant equal ``points``, uploading only what changed."""
    _check_not_protected(collection)
    stored = _stored_hashes(client, collection, site_id)
    changed = [p for p in points if stored.get(str(p.id)) != (p.payload or {}).get("content_hash")]
    for i in range(0, len(changed), UPSERT_BATCH):
        client.upsert(collection, points=changed[i : i + UPSERT_BATCH], wait=True)
    keep = {str(p.id) for p in points}
    stale: list[models.ExtendedPointId] = [pid for pid in stored if pid not in keep]
    if stale:
        client.delete(collection, points_selector=models.PointIdsList(points=stale), wait=True)
    return SyncResult(len(changed), len(points) - len(changed), len(stale))


def hybrid_search(
    client: QdrantClient,
    collection: str,
    *,
    site_id: str,
    dense: list[float],
    sparse: models.SparseVector,
    limit: int = 5,
    candidates: int = 20,
) -> list[models.ScoredPoint]:
    """Dense + BM25 candidates for one site, fused with reciprocal rank fusion."""
    flt = _site_filter(site_id)
    return client.query_points(
        collection,
        prefetch=[
            models.Prefetch(query=dense, using=DENSE, limit=candidates, filter=flt),
            models.Prefetch(query=sparse, using=SPARSE, limit=candidates, filter=flt),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit,
        with_payload=True,
    ).points
