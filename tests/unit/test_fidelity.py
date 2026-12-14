from ragingest.config.site import ExtractionConfig
from ragingest.ids import bytes_hash
from ragingest.models import ElementType, RawPage
from ragingest.parse.fidelity import measure
from ragingest.parse.html_parser import parse_html

EXTRACTION = ExtractionConfig(content_selectors=["article"])
HTML = """<article><h1>Title</h1><p>Alpha beta gamma.</p>
<div class="admonition tip"><p class="admonition-title">Tip</p><p>Delta.</p>
<pre><code>inside_callout()</code></pre></div>
<table><tr><th>A</th></tr><tr><td><pre><code>in_cell()</code></pre></td></tr></table>
<details><summary>More</summary><p>Epsilon.</p><p>Zeta.</p></details>
<p><img src="x.png" alt="Diagram"></p></article>"""


def page(html: str = HTML) -> RawPage:
    return RawPage(
        site_id="ex",
        url="https://ex.com/",
        final_url="https://ex.com/",
        status_code=200,
        content_type="text/html",
        html=html,
        html_hash=bytes_hash(html.encode()),
        elapsed_ms=1.0,
    )


def test_faithful_parse_scores_perfectly() -> None:
    p = page()
    q = measure(p, parse_html(p, EXTRACTION), EXTRACTION)
    assert (q.recall, q.precision) == (1.0, 1.0)
    assert q.structure == {}  # code in callout / table cell is not a missing CODE element


def test_lost_content_lowers_recall_and_shows_in_structure() -> None:
    p = page()
    doc = parse_html(p, EXTRACTION)
    lossy = doc.model_copy(
        update={"elements": [e for e in doc.elements if e.type is not ElementType.TABLE]}
    )
    q = measure(p, lossy, EXTRACTION)
    assert q.recall < 1.0 and q.precision == 1.0
    assert q.structure == {"tables": (1, 0)}


def test_leaked_text_lowers_precision() -> None:
    p = page()
    doc = parse_html(p, EXTRACTION)
    extra = doc.elements[0].model_copy(update={"text": "cookie banner accept all"})
    q = measure(p, doc.model_copy(update={"elements": [*doc.elements, extra]}), EXTRACTION)
    assert q.recall == 1.0 and q.precision < 1.0
