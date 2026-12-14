from ragingest.chunk.chunker import chunk_document
from ragingest.models import CleanDocument, Element, ElementType, Link

H, P, C, T, IMG = (
    ElementType.HEADING,
    ElementType.PARAGRAPH,
    ElementType.CODE,
    ElementType.TABLE,
    ElementType.IMAGE,
)


class WordTokenizer:
    """1 token per whitespace-separated word: makes budgets exact in tests."""

    def count(self, text: str) -> int:
        return len(text.split())


TOK = WordTokenizer()


def words(n: int, tag: str = "w") -> str:
    return " ".join(f"{tag}{i}" for i in range(n))


def heading(text: str, path: list[str], level: int) -> Element:
    return Element(
        type=H, text=text, heading_path=path, level=level, attrs={"anchor": text.lower()}
    )


def el(type_: ElementType, text: str, path: list[str], **kw: object) -> Element:
    return Element(type=type_, text=text, heading_path=path, **kw)  # type: ignore[arg-type]


def doc(*elements: Element) -> CleanDocument:
    return CleanDocument(
        doc_id="d",
        site_id="s",
        url="https://ex.com/page/",
        title="Page",
        elements=list(elements),
        html_hash="h",
        parser="t",
        content_hash="c",
    )


def chunk(d: CleanDocument, target: int = 50, hard: int = 80):  # type: ignore[no-untyped-def]
    return chunk_document(d, TOK, target=target, hard=hard)


def test_small_sections_are_merged_up_to_target() -> None:
    a, b, c = ["Page", "A"], ["Page", "B"], ["Page", "C"]
    d = doc(
        heading("A", a, 2), el(P, words(15, "a"), a),
        heading("B", b, 2), el(P, words(15, "b"), b),
        heading("C", c, 2), el(P, words(30, "c"), c),
    )  # fmt: skip
    chunks = chunk(d)
    assert len(chunks) == 2  # A+B fit in 50 words; C would overflow
    assert "a0" in chunks[0].text and "b0" in chunks[0].text
    assert chunks[0].heading_path == ["Page"]  # common parent of A and B
    assert chunks[0].anchor == "a"  # deep link to where the chunk starts
    assert chunks[1].heading_path == c and chunks[1].anchor == "c"


def test_long_section_split_at_element_boundaries() -> None:
    s = ["Page", "Long"]
    d = doc(heading("Long", s, 2), *[el(P, words(20, f"p{i}x"), s) for i in range(5)])
    chunks = chunk(d)
    assert len(chunks) == 3
    for c in chunks:
        assert c.heading_path == s and c.anchor == "long"
        assert TOK.count(c.text) <= 50
    assert "p4x19" in chunks[-1].text


def test_heading_and_lead_in_never_end_a_chunk() -> None:
    s = ["Page", "Code"]
    d = doc(
        el(P, words(40, "intro"), ["Page"]),
        heading("Code", s, 2),
        el(P, "Like this:", s),
        el(C, words(60, "code"), s, language="python"),
    )
    chunks = chunk(d)
    assert len(chunks) == 2
    assert chunks[0].text.strip().endswith("intro39")
    # heading + lead-in travel with the code (allowed up to the hard cap)
    assert chunks[1].text.startswith("## Code") and "Like this:" in chunks[1].text
    assert "```python" in chunks[1].text


def test_code_up_to_hard_cap_is_never_split() -> None:
    s = ["Page"]
    d = doc(el(C, "\n".join(words(7, f"l{i}x") for i in range(10)), s, language="py"))
    chunks = chunk(d)  # 70 words: over target, under hard
    assert len(chunks) == 1 and chunks[0].text.count("```") == 2


def test_oversize_code_split_by_lines_into_valid_fences() -> None:
    s = ["Page"]
    lines = [words(10, f"l{i}x") for i in range(12)]  # 120 words > hard 80
    lines.insert(2, "")  # blank lines inside code must survive the split
    chunks = chunk(doc(el(C, "\n".join(lines), s, language="py")))
    assert len(chunks) == 3
    for c in chunks:
        assert c.text.startswith("```py\n") and c.text.endswith("\n```")
    assert "l0x0" in chunks[0].text and "l11x9" in chunks[-1].text
    assert "l1x9\n\nl2x0" in chunks[0].text


def test_single_huge_line_is_still_split_under_the_cap() -> None:
    # e.g. a base64-encoded image literal inside a code example
    blob = 'data = "' + words(200, "b") + '"'
    chunks = chunk(doc(el(C, blob, ["Page"], language="py")))
    assert len(chunks) > 1
    assert all(TOK.count(c.text) <= 80 for c in chunks)
    assert "".join(c.text.removeprefix("```py\n").removesuffix("\n```") for c in chunks).replace(
        " ", ""
    ) == blob.replace(" ", "")  # nothing lost (word spacing may move to a boundary)


def test_oversize_table_repeats_header_in_every_piece() -> None:
    s = ["Page"]
    header = "| name | description |\n| --- | --- |"
    rows = "\n".join(f"| r{i} | {words(8, f'r{i}d')} |" for i in range(12))
    many_links = [Link(url=f"https://ex.com/{i}", text=f"r{i}") for i in range(30)]
    chunks = chunk(doc(el(T, f"{header}\n{rows}", s, links=many_links)))  # links > target
    assert len(chunks) > 1
    for c in chunks:
        assert c.text.startswith(header)
    rows_out = [ln for c in chunks for ln in c.text.splitlines() if ln.startswith("| r")]
    assert len(rows_out) == 12  # every row exactly once


def test_every_element_lands_in_exactly_one_chunk() -> None:
    sections = [["Page", f"S{i}"] for i in range(6)]
    elements: list[Element] = []
    for i, s in enumerate(sections):
        elements += [heading(f"S{i}", s, 2), el(P, words(7 * i + 3, f"s{i}p"), s)]
    chunks = chunk(doc(*elements))
    joined = "\n".join(c.text for c in chunks)
    for i in range(6):
        assert joined.count(f"s{i}p0 ") + joined.count(f"s{i}p0\n") == 1


def test_embed_text_has_context_header_and_no_urls() -> None:
    s = ["Page", "Links"]
    d = doc(
        heading("Links", s, 2),
        el(P, "See the guide.", s, links=[Link(url="https://ex.com/guide/", text="guide")]),
        el(IMG, "A diagram of DNS.", s, attrs={"src": "https://ex.com/img/dns.svg"}),
    )
    [c] = chunk(d)
    assert c.embed_text.startswith("Page > Links\n\n")
    assert "https://" not in c.embed_text and "Image: A diagram of DNS." in c.embed_text
    assert "https://ex.com/guide/" in c.text and "https://ex.com/img/dns.svg" in c.text
    assert c.token_count == TOK.count(c.embed_text)
    assert c.element_types == [H, P, IMG]
    assert c.section_url == "https://ex.com/page/#links"


def test_chunk_ids_are_deterministic_and_unique() -> None:
    s = ["Page"]
    d = doc(*[el(P, words(30, f"p{i}x"), s) for i in range(4)])
    first, again = chunk(d), chunk(d)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in again]
    assert len({c.chunk_id for c in first}) == len(first)
    assert [c.chunk_index for c in first] == list(range(len(first)))
