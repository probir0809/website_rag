from ragingest.clean.cleaner import clean_documents, normalize_text
from ragingest.config.site import CleaningConfig, DropRule
from ragingest.ids import doc_id_for
from ragingest.models import Element, ElementType, ParsedDocument

P = ElementType.PARAGRAPH


def el(text: str, type_: ElementType = P, **kw: object) -> Element:
    return Element(type=type_, text=text, **kw)  # type: ignore[arg-type]


def doc(path: str, *elements: Element) -> ParsedDocument:
    url = f"https://ex.com/{path}"
    return ParsedDocument(
        doc_id=doc_id_for("ex", url),
        site_id="ex",
        url=url,
        title=path,
        elements=list(elements),
        html_hash="h",
        parser="test",
    )


def unique(n: int) -> str:
    return f"Page {n} explains topic number {n} in depth with its own wording {n}."


NO_RULES = CleaningConfig()


def test_normalize_text_prose_and_code() -> None:
    assert normalize_text("a\u200b  b\u00a0 c \n  d  ", code=False) == "a b c\nd"
    assert normalize_text("\n\n    indented()   \nnext\n\n", code=True) == "    indented()\nnext"
    assert normalize_text("cafe\u0301", code=False) == "café"  # NFC composes accents


def test_console_markup_stripped_but_real_code_untouched() -> None:
    console = el(
        '<span style="color: green;">INFO</span>: running', ElementType.CODE, language="console"
    )
    python = el('return HTMLResponse("<html><body>Hi</body></html>")', ElementType.CODE)
    out = clean_documents([doc("a", console, python)], NO_RULES).documents[0].elements
    assert out[0].text == "INFO: running"
    assert out[1].text == 'return HTMLResponse("<html><body>Hi</body></html>")'


def test_site_rule_drops_by_details_label_and_is_counted() -> None:
    rules = CleaningConfig(drop_elements=[DropRule(details="^Other versions")])
    d = doc("a", el("keep"), el("old py3.9 code", attrs={"details": "Other versions and variants"}))
    result = clean_documents([d], rules)
    assert [e.text for e in result.documents[0].elements] == ["keep"]
    assert result.elements_dropped == {"site rule: details ~ ^Other versions": 1}


def test_repeated_blocks_removed_only_above_threshold() -> None:
    banner = "Join our newsletter for weekly tips!"
    common = "Shared on two pages only."
    docs = [doc(f"p{i}", el(unique(i)), el(banner)) for i in range(10)]
    docs[0] = doc("p0", el(unique(0)), el(banner), el(common))
    docs[1] = doc("p1", el(unique(1)), el(banner), el(common))
    result = clean_documents(docs, NO_RULES)
    texts = {t for d in result.documents for t in (e.text for e in d.elements)}
    assert banner not in texts  # on 10/10 pages
    assert common in texts  # on 2/10 pages: below threshold
    assert result.elements_dropped["repeated on >=30% of pages"] == 10


def test_tiny_site_does_not_treat_everything_as_repeated() -> None:
    result = clean_documents(
        [doc("a", el("Same intro"), el(unique(1))), doc("b", el("Same intro"), el(unique(2)))],
        NO_RULES,
    )
    assert all(d.elements[0].text == "Same intro" for d in result.documents)


def test_exact_and_near_duplicate_pages_first_url_wins() -> None:
    long = " ".join(f"word{i}" for i in range(200))
    docs = [
        doc("b-copy", el(long)),
        doc("a-original", el(long)),
        doc("c-near", el(long + " plus one extra sentence")),
        doc("d-different", el(unique(4))),
    ]
    result = clean_documents(docs, NO_RULES)
    assert [d.url.rsplit("/", 1)[1] for d in result.documents] == ["a-original", "d-different"]
    assert result.documents_dropped == {
        "https://ex.com/b-copy": "duplicate of https://ex.com/a-original",
        "https://ex.com/c-near": "near-duplicate of https://ex.com/a-original",
    }


def test_clean_document_keeps_metadata_and_records_stats() -> None:
    d = doc("a", el("  hello  "), el("   "))
    out = clean_documents([d], NO_RULES).documents[0]
    assert (out.url, out.title, out.doc_id) == (d.url, d.title, d.doc_id)
    assert out.cleaning_stats == {"elements_in": 2, "elements_out": 1}
    assert len(out.content_hash) == 64


def test_joiners_kept_so_emoji_and_scripts_stay_intact() -> None:
    cook = "\U0001f468‍\U0001f373"  # man + ZWJ + cooking = "man cook" emoji
    persian = "می‌خواهم"  # needs ZWNJ
    assert normalize_text(f"The {cook} works", code=False) == f"The {cook} works"
    assert normalize_text(persian, code=False) == persian


def test_repeated_text_in_boilerplate_box_dropped_but_same_text_elsewhere_kept() -> None:
    box = {"details": "AI coding agents"}
    docs = [
        doc(f"p{i}", el(unique(i)), el("uvx skills", ElementType.CODE, attrs=box))
        for i in range(10)
    ]
    docs.append(doc("install", el(unique(99)), el("uvx skills", ElementType.CODE)))  # real use
    result = clean_documents(docs, NO_RULES)
    install = next(d for d in result.documents if d.url.endswith("/install"))
    assert [e.text for e in install.elements] == [unique(99), "uvx skills"]
    assert result.elements_dropped["repeated on >=30% of pages"] == 10


def test_images_without_alt_survive_cleaning_and_are_not_repeated_blocks() -> None:
    def img(src: str) -> Element:
        return el("", ElementType.IMAGE, attrs={"src": src})

    docs = [doc(f"p{i}", el(unique(i)), img(f"https://ex.com/img/{i}.png")) for i in range(10)]
    result = clean_documents(docs, NO_RULES)
    assert all(any(e.type is ElementType.IMAGE for e in d.elements) for d in result.documents)
    assert "repeated on >=30% of pages" not in result.elements_dropped
