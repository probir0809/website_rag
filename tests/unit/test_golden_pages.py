"""Golden pages: real FastAPI HTML (tests/fixtures/fastapi) with hand-checked expectations.

Covers parse fidelity, structure, and what cleaning must drop / must keep. Any
parser or cleaner change that breaks real-world output fails here.
"""

from pathlib import Path

import pytest

from ragingest.clean.cleaner import CleanResult, clean_documents
from ragingest.config.site import SiteConfig, resolve_site
from ragingest.ids import bytes_hash
from ragingest.models import CleanDocument, ElementType, ParsedDocument, RawPage
from ragingest.parse.fidelity import measure
from ragingest.parse.html_parser import parse_html

ROOT = Path(__file__).parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "fastapi"
H, P, C, T, L, K = (
    ElementType.HEADING,
    ElementType.PARAGRAPH,
    ElementType.CODE,
    ElementType.TABLE,
    ElementType.LIST,
    ElementType.CALLOUT,
)


@pytest.fixture(scope="module")
def site() -> SiteConfig:
    return resolve_site("fastapi_docs", ROOT / "configs" / "sites")


@pytest.fixture(scope="module")
def pages() -> dict[str, RawPage]:
    out = {}
    for f in sorted(FIXTURES.glob("*.html")):
        html = f.read_text(encoding="utf-8")
        url = f"https://fastapi.tiangolo.com/{f.stem.replace('__', '/')}/"
        out[f.stem] = RawPage(
            site_id="fastapi_docs",
            url=url,
            final_url=url,
            status_code=200,
            content_type="text/html",
            html=html,
            html_hash=bytes_hash(html.encode()),
            elapsed_ms=0.0,
        )
    return out


@pytest.fixture(scope="module")
def parsed(pages: dict[str, RawPage], site: SiteConfig) -> dict[str, ParsedDocument]:
    return {k: parse_html(p, site.extraction) for k, p in pages.items()}


@pytest.fixture(scope="module")
def cleaned(parsed: dict[str, ParsedDocument], site: SiteConfig) -> CleanResult:
    return clean_documents(list(parsed.values()), site.cleaning)


def clean_doc(cleaned: CleanResult, key: str) -> CleanDocument:
    return next(d for d in cleaned.documents if d.url.endswith(f"/{key.replace('__', '/')}/"))


def texts(doc: ParsedDocument, type_: ElementType) -> list[str]:
    return [e.text for e in doc.elements if e.type is type_]


# ------------------------------------------------------------------ every page ---


def test_all_golden_pages_parse_faithfully(
    pages: dict[str, RawPage], parsed: dict[str, ParsedDocument], site: SiteConfig
) -> None:
    for key, page in pages.items():
        q = measure(page, parsed[key], site.extraction)
        assert q.recall >= 0.99, (key, q)
        assert q.precision >= 0.99, (key, q)
        assert q.structure == {}, (key, q)


# ---------------------------------------------------------------- per page -------


def test_path_params_outline_and_callouts(parsed: dict[str, ParsedDocument]) -> None:
    doc = parsed["tutorial__path-params"]
    assert doc.title == "Path Parameters"
    assert texts(doc, H)[:5] == [
        "Path Parameters",
        "Path parameters with types",
        "Data conversion",
        "Data validation",
        "Documentation",
    ]
    tip = next(e for e in doc.elements if e.type is K)
    assert (tip.attrs["kind"], tip.attrs["title"]) == ("tip", "Tip")
    assert tip.heading_path == ["Path Parameters", "Path parameters with types"]
    assert tip.attrs["anchor"] == "path-parameters-with-types"


def test_reference_page_parameter_tables(parsed: dict[str, ParsedDocument]) -> None:
    doc = parsed["reference__uploadfile"]
    tables = texts(doc, T)
    assert len(tables) == 3
    assert tables[0].startswith("| PARAMETER | DESCRIPTION |\n| --- | --- |\n| `size` |")


def test_code_filename_captions(parsed: dict[str, ParsedDocument]) -> None:
    captions = [
        e.attrs["filename"]
        for e in parsed["tutorial__bigger-applications"].elements
        if "filename" in e.attrs
    ]
    assert len(captions) == 13
    assert captions[0] == "app/routers/users.py"


def test_nested_tables_flattened_once(parsed: dict[str, ParsedDocument]) -> None:
    (table,) = texts(parsed["tutorial__metadata"], T)
    assert table.splitlines()[:3] == [
        "| Parameter | Type | Description |",
        "| --- | --- | --- |",
        "| `title` | `str` | The title of the API. |",
    ]


def test_referral_links_stay_on_their_paragraph(parsed: dict[str, ParsedDocument]) -> None:
    doc = parsed["how-to__testing-database"]
    para = next(e for e in doc.elements if "testing SQL databases" in e.text)
    assert [(lnk.text, lnk.url) for lnk in para.links] == [
        ("testing SQL databases", "https://sqlmodel.tiangolo.com/tutorial/fastapi/tests/")
    ]


def test_code_tabs_are_labelled(parsed: dict[str, ParsedDocument]) -> None:
    tabbed = [e for e in parsed["tutorial__cookie-params"].elements if "tab" in e.attrs]
    assert {e.attrs["tab"] for e in tabbed} == {"non-Annotated"}


# ---------------------------------------------------------------- cleaning -------


def test_cleaning_drops_boilerplate_and_configured_blocks(cleaned: CleanResult) -> None:
    all_elements = [e for d in cleaned.documents for e in d.elements]
    assert not any(e.attrs.get("details") == "AI coding agents" for e in all_elements)
    assert not any(e.attrs.get("details", "").startswith("Source code in") for e in all_elements)
    assert not any(e.attrs.get("tab") for e in all_elements)  # all tabs were "other versions"
    assert cleaned.documents_dropped == {}


def test_cleaning_keeps_real_use_of_boilerplate_text(cleaned: CleanResult) -> None:
    doc = clean_doc(cleaned, "ai-development")
    install = [e for e in doc.elements if e.text == "uvx library-skills"]
    assert [e.heading_path for e in install] == [["Develop with AI", "Install the skill"]]


def test_cleaning_strips_terminal_markup_only(cleaned: CleanResult) -> None:
    console = [e for e in clean_doc(cleaned, "fastapi-cli").elements if e.language == "console"]
    assert console and all("<span" not in e.text and "<font" not in e.text for e in console)
    assert any(e.text.startswith("$ fastapi dev") for e in console)


def test_landing_page_kept_with_its_content(cleaned: CleanResult) -> None:
    doc = clean_doc(cleaned, "about")
    assert [(e.type, e.text) for e in doc.elements] == [
        (H, "About"),
        (P, "About FastAPI, its design, inspiration and more. 🤓"),
    ]
