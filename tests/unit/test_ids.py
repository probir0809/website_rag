import pytest

from ragingest.ids import chunk_id_for, content_hash, doc_id_for, normalize_url


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("HTTPS://FastAPI.Tiangolo.com/tutorial/", "https://fastapi.tiangolo.com/tutorial/"),
        (
            "https://fastapi.tiangolo.com/tutorial/#path-params",
            "https://fastapi.tiangolo.com/tutorial/",
        ),
        ("https://example.com:443/a", "https://example.com/a"),
        ("http://example.com:8080/a", "http://example.com:8080/a"),
        ("https://example.com", "https://example.com/"),
        ("https://example.com/docs/index.html", "https://example.com/docs/"),
        ("https://example.com/a?utm_source=x&b=2&a=1&gclid=z", "https://example.com/a?a=1&b=2"),
    ],
)
def test_normalize_url(raw: str, expected: str) -> None:
    assert normalize_url(raw) == expected


def test_normalize_url_is_idempotent() -> None:
    url = "HTTPS://Example.com/Docs/index.html?b=1&a=2#x"
    assert normalize_url(normalize_url(url)) == normalize_url(url)


def test_content_hash_ignores_whitespace_only_changes() -> None:
    assert content_hash("Hello   world\n\n") == content_hash(" Hello world")
    assert content_hash("Hello world") != content_hash("Hello World")


def test_doc_id_stable_across_url_variants() -> None:
    a = doc_id_for("fastapi_docs", "https://fastapi.tiangolo.com/tutorial/#intro")
    b = doc_id_for("fastapi_docs", "HTTPS://fastapi.tiangolo.com/tutorial/")
    assert a == b


def test_doc_id_is_tenant_scoped() -> None:
    url = "https://example.com/"
    assert doc_id_for("site_a", url) != doc_id_for("site_b", url)


def test_chunk_id_deterministic_and_content_sensitive() -> None:
    doc = doc_id_for("s", "https://example.com/")
    assert chunk_id_for(doc, 0, "text") == chunk_id_for(doc, 0, "text")
    assert chunk_id_for(doc, 0, "text") != chunk_id_for(doc, 1, "text")
    assert chunk_id_for(doc, 0, "text") != chunk_id_for(doc, 0, "changed text")
