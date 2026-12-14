import pytest
from qdrant_client import QdrantClient, models

from ragingest.index.qdrant_store import (
    SyncResult,
    build_point,
    ensure_collection,
    hybrid_search,
    sync_site,
)
from ragingest.models import Chunk, ElementType

DIM = 4


def chunk(site: str, i: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"00000000-0000-0000-0000-{hash((site, i, text)) % 10**12:012d}",
        doc_id=f"{site}-doc",
        site_id=site,
        url=f"https://{site}.com/page/",
        title="Page",
        chunk_index=i,
        heading_path=["Page", f"S{i}"],
        text=text,
        embed_text=f"Page > S{i}\n\n{text}",
        element_types=[ElementType.PARAGRAPH],
        token_count=3,
        content_hash="h",
        anchor=f"s{i}",
    )


def point(c: Chunk, term: int) -> models.PointStruct:
    dense = [1.0, float(c.chunk_index), 0.5, 0.0]
    return build_point(c, dense, models.SparseVector(indices=[term], values=[1.0]))


@pytest.fixture
def client() -> QdrantClient:
    return QdrantClient(":memory:")


def ids(client: QdrantClient, name: str, site: str) -> set[str]:
    flt = models.Filter(
        must=[models.FieldCondition(key="site_id", match=models.MatchValue(value=site))]
    )
    points, _ = client.scroll(name, scroll_filter=flt, limit=100)
    return {str(p.id) for p in points}


def test_collection_is_versioned_behind_an_alias_and_idempotent(client: QdrantClient) -> None:
    name = ensure_collection(client, "website_rag", DIM)
    assert name == "website_rag_v1"
    aliases = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}
    assert aliases == {"website_rag": "website_rag_v1"}
    assert ensure_collection(client, "website_rag", DIM) == name  # second run: no-op


def test_dimension_mismatch_is_refused(client: QdrantClient) -> None:
    ensure_collection(client, "website_rag", DIM)
    with pytest.raises(ValueError, match="768"):
        ensure_collection(client, "website_rag", 768)


def test_protected_collections_are_never_touched(client: QdrantClient) -> None:
    with pytest.raises(ValueError, match="protected"):
        ensure_collection(client, "enterprise_rag_hybrid", DIM)


def test_sync_uploads_only_changes_and_removes_only_this_sites_stale_chunks(
    client: QdrantClient,
) -> None:
    name = ensure_collection(client, "website_rag", DIM)
    a = [chunk("a", i, f"alpha {i}") for i in range(3)]
    b = [chunk("b", i, f"beta {i}") for i in range(2)]
    assert sync_site(client, name, "a", [point(c, 1) for c in a]) == SyncResult(3, 0, 0)
    assert sync_site(client, name, "b", [point(c, 2) for c in b]) == SyncResult(2, 0, 0)
    # re-run with nothing changed: nothing uploaded, nothing deleted
    assert sync_site(client, name, "a", [point(c, 1) for c in a]) == SyncResult(0, 3, 0)
    assert ids(client, name, "a") == {c.chunk_id for c in a}

    a2 = [a[0], chunk("a", 1, "alpha 1 edited")]  # chunk 1 changed, chunk 2 removed
    result = sync_site(client, name, "a", [point(c, 1) for c in a2])
    assert result == SyncResult(upserted=1, unchanged=1, deleted=2)
    assert ids(client, name, "a") == {c.chunk_id for c in a2}
    assert ids(client, name, "b") == {c.chunk_id for c in b}  # other site untouched


def test_payload_carries_citation_fields_but_not_embed_text(client: QdrantClient) -> None:
    c = chunk("a", 0, "alpha")
    p = point(c, 1)
    assert p.payload is not None
    assert p.payload["section_url"] == "https://a.com/page/#s0"
    assert p.payload["text"] == "alpha" and p.payload["heading_path"] == ["Page", "S0"]
    assert "embed_text" not in p.payload


def test_hybrid_search_is_filtered_by_site(client: QdrantClient) -> None:
    name = ensure_collection(client, "website_rag", DIM)
    sync_site(client, name, "a", [point(chunk("a", i, f"alpha {i}"), 10 + i) for i in range(3)])
    sync_site(client, name, "b", [point(chunk("b", i, f"beta {i}"), 10 + i) for i in range(3)])
    hits = hybrid_search(
        client,
        "website_rag",  # readers go through the alias
        site_id="a",
        dense=[1.0, 2.0, 0.5, 0.0],
        sparse=models.SparseVector(indices=[12], values=[1.0]),
        limit=3,
    )
    assert hits and all(h.payload and h.payload["site_id"] == "a" for h in hits)
    assert hits[0].payload and hits[0].payload["chunk_index"] == 2  # both signals agree
