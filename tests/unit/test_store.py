import gzip
import json
from pathlib import Path

from ragingest.ids import bytes_hash, doc_id_for
from ragingest.models import Chunk, ChunkedDocument, ElementType, ParsedDocument, RawPage
from ragingest.storage.store import chunked_store, parsed_store, raw_store

URL = "https://ex.com/page/"


def test_parsed_documents_are_plain_readable_json(tmp_path: Path) -> None:
    store = parsed_store(tmp_path, "ex")
    doc = ParsedDocument(
        doc_id=doc_id_for("ex", URL),
        site_id="ex",
        url=URL,
        title="Page",
        elements=[],
        html_hash="h",
        parser="test",
    )
    path = store.save(doc)
    assert path.name.endswith(".json") and not path.name.endswith(".gz")
    assert json.loads(path.read_text())["title"] == "Page"  # no decompression needed
    assert "\n  " in path.read_text()  # indented for humans
    assert list(store) == [doc]


def test_raw_pages_are_gzipped(tmp_path: Path) -> None:
    store = raw_store(tmp_path, "ex")
    page = RawPage(
        site_id="ex",
        url=URL,
        final_url=URL,
        status_code=200,
        content_type="text/html",
        html="<p>hi</p>",
        html_hash=bytes_hash(b"<p>hi</p>"),
        elapsed_ms=1.0,
    )
    path = store.save(page)
    assert path.name.endswith(".json.gz")
    assert json.loads(gzip.decompress(path.read_bytes()))["html"] == "<p>hi</p>"
    assert list(store) == [page]
    assert not list(path.parent.glob("*.tmp"))  # atomic write leaves no temp files


def test_chunked_documents_round_trip(tmp_path: Path) -> None:
    store = chunked_store(tmp_path, "ex")
    chunk = Chunk(
        chunk_id="c",
        doc_id="d",
        site_id="ex",
        url=URL,
        title="Page",
        chunk_index=0,
        heading_path=["Page"],
        text="hi",
        embed_text="Page\n\nhi",
        element_types=[ElementType.PARAGRAPH],
        token_count=3,
        content_hash="h",
        anchor="top",
    )
    doc = ChunkedDocument(
        doc_id="d",
        site_id="ex",
        url=URL,
        title="Page",
        content_hash="h",
        chunker="t",
        chunks=[chunk],
    )
    store.save(doc)
    assert list(store) == [doc]  # computed fields (section_url) must not break reloading
