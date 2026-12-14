import pytest
from pydantic import ValidationError

from ragingest.config.settings import Settings
from ragingest.ids import chunk_id_for, content_hash, doc_id_for
from ragingest.models import Chunk, Element, ElementType, ParsedDocument

URL = "https://fastapi.tiangolo.com/tutorial/"


def make_chunk(**overrides: object) -> Chunk:
    doc_id = doc_id_for("fastapi_docs", URL)
    text = "Path parameters are declared with Python format strings."
    fields: dict[str, object] = {
        "chunk_id": chunk_id_for(doc_id, 0, text),
        "doc_id": doc_id,
        "site_id": "fastapi_docs",
        "url": URL,
        "title": "Tutorial",
        "chunk_index": 0,
        "heading_path": ["Tutorial", "Path Parameters"],
        "text": text,
        "embed_text": f"Tutorial > Path Parameters\n\n{text}",
        "element_types": [ElementType.PARAGRAPH],
        "token_count": 9,
        "content_hash": content_hash(text),
    }
    return Chunk.model_validate(fields | overrides)


def test_chunk_section_url_deep_link() -> None:
    assert make_chunk().section_url == URL
    assert make_chunk(anchor="path-parameters").section_url == URL + "#path-parameters"


def test_contracts_are_strict_and_immutable() -> None:
    chunk = make_chunk()
    with pytest.raises(ValidationError):
        chunk.text = "mutated"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        make_chunk(unexpected_field=1)


def test_parsed_document_json_roundtrip() -> None:
    doc = ParsedDocument(
        doc_id=doc_id_for("fastapi_docs", URL),
        site_id="fastapi_docs",
        url=URL,
        title="Tutorial",
        elements=[
            Element(type=ElementType.HEADING, text="Tutorial", level=1),
            Element(type=ElementType.CODE, text="print('hi')", language="python"),
        ],
        html_hash="abc",
        parser="html-dom/1",
    )
    assert ParsedDocument.model_validate_json(doc.model_dump_json()) == doc


def test_settings_from_env_and_secret_masking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gem-secret")
    monkeypatch.setenv("QDRANT_CLUSTER_ENDPOINT", "https://q.example.com:6333/")
    monkeypatch.setenv("QDRANT_API_KEY", "q-secret")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.qdrant_url == "https://q.example.com:6333"  # trailing slash stripped
    assert s.embedding_dim == 768
    dumped = repr(s) + s.model_dump_json()
    assert "gem-secret" not in dumped and "q-secret" not in dumped


def test_settings_missing_required_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("GEMINI_API_KEY", "QDRANT_CLUSTER_ENDPOINT", "QDRANT_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]
