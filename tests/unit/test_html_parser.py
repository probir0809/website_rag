from ragingest.config.site import ExtractionConfig
from ragingest.ids import bytes_hash
from ragingest.models import ElementType, RawPage
from ragingest.parse.html_parser import parse_html

EXTRACTION = ExtractionConfig(content_selectors=["article"], remove_selectors=["a.headerlink"])

HTML = """<!doctype html><html lang="en"><head><title>Tab title</title>
<meta name="description" content="Docs page"></head><body>
<nav>Site nav <a href="/elsewhere">nav link</a></nav>
<article>
  <h1 id="security">Security<a class="headerlink" href="#security">¶</a></h1>
  <p>Use <code>OAuth2</code> with <a href="/tutorial/">the tutorial</a>.</p>
  <details class="note"><summary>AI coding agents</summary><p>Install the skill.</p></details>
  <h2 id="scopes">Scopes</h2>
  <div class="highlight"><pre><span></span><code>app = FastAPI()
@app.get("/")</code></pre></div>
  <div class="termy"><div class="highlight"><pre><code>$ fastapi dev</code></pre></div></div>
  <div class="admonition warning"><p class="admonition-title">Careful</p>
    <p>Never log tokens.</p><div class="highlight"><pre><code>print(token)</code></pre></div></div>
  <h3 id="table">Table</h3>
  <table><thead><tr><th>Name</th><th>Type</th></tr></thead>
    <tbody><tr><td><code>a|b</code></td><td>str</td></tr></tbody></table>
  <h2 id="lists">Lists</h2>
  <ul><li>One <strong>bold</strong><ul><li>Nested</li></ul></li><li>Two</li></ul>
  <ol><li>First</li><li>Second</li></ol>
  <div class="tabbed-set"><div class="tabbed-labels"><label>Python 3.10+</label>
    <label>Python 3.9+</label></div><div class="tabbed-content">
    <div class="tabbed-block"><p>new</p></div><div class="tabbed-block"><p>old</p></div></div></div>
  <blockquote><p>Quoted</p></blockquote>
  <p><img src="/d.png" alt="Diagram of flow"></p>
  <pre class="mermaid"><code>graph LR; A--&gt;B</code></pre>
  <script>ignored()</script>
</article></body></html>"""


def parse(html: str = HTML, extraction: ExtractionConfig = EXTRACTION):  # type: ignore[no-untyped-def]
    page = RawPage(
        site_id="ex",
        url="https://ex.com/docs/security/",
        final_url="https://ex.com/docs/security/",
        status_code=200,
        content_type="text/html",
        html=html,
        html_hash=bytes_hash(html.encode()),
        elapsed_ms=1.0,
    )
    return parse_html(page, extraction)


def find(doc, type_: ElementType, contains: str):  # type: ignore[no-untyped-def]
    return next(e for e in doc.elements if e.type is type_ and contains in e.text)


def test_document_metadata() -> None:
    doc = parse()
    assert doc.title == "Security"  # h1 wins over <title>; permalink "¶" removed
    assert doc.description == "Docs page"
    assert doc.language == "en"
    assert doc.parser == "html-dom/1"
    # Only links inside the content area, resolved to absolute URLs.
    assert [(link.url, link.text) for link in doc.links] == [
        ("https://ex.com/tutorial/", "the tutorial")
    ]


def test_headings_build_paths_and_anchors() -> None:
    doc = parse()
    table = find(doc, ElementType.TABLE, "Name")
    assert table.heading_path == ["Security", "Scopes", "Table"]
    assert table.attrs["anchor"] == "table"
    # h2 after h3 pops back to the right level.
    lists = find(doc, ElementType.LIST, "One")
    assert lists.heading_path == ["Security", "Lists"]
    assert [e.level for e in doc.elements if e.type is ElementType.HEADING] == [1, 2, 3, 2]


def test_inline_code_and_no_noise() -> None:
    doc = parse()
    assert find(doc, ElementType.PARAGRAPH, "Use").text == "Use `OAuth2` with the tutorial."
    assert not any("ignored()" in e.text or "Site nav" in e.text for e in doc.elements)


def test_code_blocks_keep_formatting_and_known_languages() -> None:
    doc = parse()
    assert find(doc, ElementType.CODE, "app =").text == 'app = FastAPI()\n@app.get("/")'
    assert find(doc, ElementType.CODE, "app =").language is None  # unknown: don't guess
    assert find(doc, ElementType.CODE, "fastapi dev").language == "console"
    assert find(doc, ElementType.CODE, "graph LR").language == "mermaid"


def test_callout_is_one_element_with_markdown_body() -> None:
    callout = find(parse(), ElementType.CALLOUT, "Never log")
    assert callout.attrs["kind"] == "warning" and callout.attrs["title"] == "Careful"
    assert callout.text == "Never log tokens.\n\n```\nprint(token)\n```"


def test_table_as_markdown_with_escaped_pipes() -> None:
    assert find(parse(), ElementType.TABLE, "Name").text == (
        "| Name | Type |\n| --- | --- |\n| `a\\|b` | str |"
    )


def test_lists_nested_and_ordered() -> None:
    doc = parse()
    assert find(doc, ElementType.LIST, "One").text == "- One bold\n  - Nested\n- Two"
    assert find(doc, ElementType.LIST, "First").text == "1. First\n2. Second"


def test_context_labels_details_and_tabs() -> None:
    doc = parse()
    assert find(doc, ElementType.PARAGRAPH, "Install").attrs["details"] == "AI coding agents"
    assert find(doc, ElementType.PARAGRAPH, "new").attrs["tab"] == "Python 3.10+"
    assert find(doc, ElementType.PARAGRAPH, "old").attrs["tab"] == "Python 3.9+"
    assert "details" not in find(doc, ElementType.PARAGRAPH, "Use").attrs


def test_quote_and_image_alt() -> None:
    doc = parse()
    assert find(doc, ElementType.QUOTE, "Quoted").text == "Quoted"
    image = find(doc, ElementType.IMAGE, "Diagram")
    assert image.attrs["src"] == "/d.png"


def test_fallback_without_matching_selector_strips_page_chrome() -> None:
    html = (
        "<html><body><header>Logo</header><nav>Menu</nav>"
        "<p>Body text</p><footer>©</footer></body></html>"
    )
    doc = parse(html, ExtractionConfig(content_selectors=["main"]))
    assert [e.text for e in doc.elements] == ["Body text"]
    assert doc.title == "https://ex.com/docs/security/"  # no h1, no <title>
