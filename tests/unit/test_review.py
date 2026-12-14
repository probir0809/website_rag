from pathlib import Path

from ragingest.clean.review import render_review, review_filename, write_reviews
from ragingest.models import CleanDocument, Element, ElementType, Link

URL = "https://fastapi.tiangolo.com/tutorial/path-params/"


def make_doc() -> CleanDocument:
    return CleanDocument(
        doc_id="d",
        site_id="s",
        url=URL,
        title="Path Parameters",
        html_hash="h",
        parser="t",
        content_hash="c",
        cleaning_stats={"elements_in": 4, "elements_out": 3},
        elements=[
            Element(type=ElementType.HEADING, text="Path Parameters", level=1),
            Element(
                type=ElementType.PARAGRAPH,
                text="See the docs.",
                links=[Link(url="https://x.dev/docs", text="docs")],
            ),
            Element(type=ElementType.CODE, text="app = FastAPI()", attrs={"filename": "main.py"}),
        ],
    )


def test_review_filename_is_readable_and_safe() -> None:
    assert review_filename(URL) == "tutorial__path-params.md"
    assert review_filename("https://x.com/") == "index.md"
    assert review_filename("https://x.com/a b/?q=1&r=<2>") == "a-b__q-1-r-2-.md"


def test_review_shows_live_link_content_links_and_removals() -> None:
    removed = [
        (
            "repeated on >=30% of pages",
            Element(type=ElementType.PARAGRAPH, text="Install the AI skill."),
        )
    ]
    text = render_review(make_doc(), removed)
    assert f"**Live page:** <{URL}>" in text
    assert "# Path Parameters" in text
    assert "🔗 [docs](https://x.dev/docs)" in text
    assert "*(filename: main.py)*\n\n```\napp = FastAPI()\n```" in text
    assert "## Removed by cleaning (1)" in text
    assert "- **repeated on >=30% of pages** · `paragraph` · Install the AI skill." in text


def test_write_reviews_replaces_stale_files(tmp_path: Path) -> None:
    (tmp_path / "stale.md").write_text("old")
    assert write_reviews(tmp_path, [make_doc()], {}) == 1
    assert [p.name for p in tmp_path.glob("*.md")] == ["tutorial__path-params.md"]
