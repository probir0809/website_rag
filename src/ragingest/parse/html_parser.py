"""Layout-aware HTML parsing: DOM → ordered, typed elements.

On the web the layout is already in the DOM, so no vision model is needed:
headings, paragraphs, lists, tables, code, callouts, quotes and images are
read from their tags, and each element remembers the heading path above it
(``["Security", "OAuth2 scopes"]``) plus the nearest heading anchor for deep
links.

This stage is faithful: it keeps everything inside the content area and only
*labels* context (``details`` summary, code-tab label). Deciding what to drop
is the cleaning stage's job.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any
from urllib.parse import urljoin, urlsplit

from selectolax.lexbor import LexborHTMLParser, LexborNode

from ragingest.config.site import ExtractionConfig
from ragingest.ids import doc_id_for
from ragingest.models import Element, ElementType, Link, ParsedDocument, RawPage

PARSER_VERSION = "html-dom/1"

_NOISE_TAGS = [
    "script",
    "style",
    "noscript",
    "template",
    "svg",
    "button",
    "input",
    "form",
    "iframe",
    "canvas",
]
_FALLBACK_NOISE = "header, nav, footer, aside"  # only stripped when no content selector matches
_HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
_CALLOUT_KINDS = (
    "note",
    "tip",
    "info",
    "warning",
    "danger",
    "caution",
    "important",
    "abstract",
    "example",
    "question",
    "success",
    "failure",
    "bug",
    "quote",
)
_WS = re.compile(r"\s+")
# Block-level tags: when flattened into inline text, separate them by a space.
_BLOCK_TAGS = frozenset(
    {"p", "div", "li", "ul", "ol", "table", "tr", "td", "th", "pre", "blockquote", "details"}
)


def _classes(node: LexborNode) -> set[str]:
    return set((node.attributes.get("class") or "").split())


def inline_text(node: LexborNode) -> str:
    """Text of an inline subtree; ``<code>`` kept as `backticks`, whitespace collapsed."""
    parts: list[str] = []
    for child in node.iter(include_text=True):
        if child.tag == "-text":
            parts.append(child.text_content or "")
        elif child.tag == "code":
            code = _WS.sub(" ", child.text(deep=True)).strip()
            parts.append(f"`{code}`" if code else "")
        elif child.tag == "br":
            parts.append(" ")
        elif child.tag in _BLOCK_TAGS:
            parts.append(f" {inline_text(child)} ")
        elif child.tag != "img":
            parts.append(inline_text(child))
    return _WS.sub(" ", "".join(parts)).strip()


@dataclass(frozen=True)
class _Context:
    """Labels inherited from enclosing containers."""

    attrs: dict[str, Any] = field(default_factory=dict)
    code_language: str | None = None

    def with_attr(self, key: str, value: Any) -> _Context:
        return replace(self, attrs={**self.attrs, key: value})


class _Walker:
    def __init__(self, base_url: str) -> None:
        self._base_url = base_url
        self.elements: list[Element] = []
        self._headings: list[tuple[int, str]] = []  # (level, text) stack
        self._anchor: str | None = None

    # -- emit -------------------------------------------------------------------
    def _emit(
        self,
        type_: ElementType,
        text: str,
        ctx: _Context,
        source: LexborNode | None = None,  # node whose <a> links belong to this element
        **extra: Any,
    ) -> None:
        if not text.strip() and type_ is not ElementType.IMAGE:  # images may lack alt text
            return
        attrs = dict(ctx.attrs)
        if self._anchor:
            attrs["anchor"] = self._anchor
        attrs.update(extra.pop("attrs", {}))
        self.elements.append(
            Element(
                type=type_,
                text=text,
                heading_path=[t for _, t in self._headings],
                attrs=attrs,
                links=_links(source, self._base_url) if source is not None else [],
                **extra,
            )
        )

    # -- walk -------------------------------------------------------------------
    def walk(self, node: LexborNode, ctx: _Context) -> None:
        for child in node.iter(include_text=True):
            self._block(child, ctx)

    def _block(self, node: LexborNode, ctx: _Context) -> None:
        tag, classes = node.tag, _classes(node)
        if tag == "-text":
            self._emit(ElementType.PARAGRAPH, _WS.sub(" ", node.text_content or "").strip(), ctx)
        elif tag in _HEADINGS:
            self._heading(node, _HEADINGS[tag], ctx)
        elif tag == "p":
            self._paragraph(node, ctx)
        elif tag in {"ul", "ol"}:
            self._emit(ElementType.LIST, "\n".join(render_list(node)), ctx, source=node)
        elif tag == "table":
            self._emit(ElementType.TABLE, render_table(node), ctx, source=node)
        elif tag == "pre" or "highlight" in classes:
            self._code(node, ctx)
        elif "termy" in classes:
            self.walk(node, replace(ctx, code_language="console"))
        elif "admonition" in classes or (tag == "aside" and classes & set(_CALLOUT_KINDS)):
            self._callout(node, classes, ctx)
        elif tag == "details":
            summary = node.css_first("summary")
            label = inline_text(summary) if summary else "details"
            if summary:
                summary.decompose()
            self.walk(node, ctx.with_attr("details", label))
        elif "tabbed-set" in classes:
            self._tabs(node, ctx)
        elif tag == "blockquote":
            self._emit(ElementType.QUOTE, inline_text(node), ctx, source=node)
        elif tag == "img":
            self._image(node, ctx)
        elif tag in {"hr", "br", "-comment"}:
            return
        else:  # generic container (div, section, figure, span ...)
            self.walk(node, ctx)

    def _heading(self, node: LexborNode, level: int, ctx: _Context) -> None:
        text = inline_text(node)
        if not text:
            return
        while self._headings and self._headings[-1][0] >= level:
            self._headings.pop()
        self._headings.append((level, text))
        self._anchor = node.attributes.get("id") or self._anchor
        self._emit(ElementType.HEADING, text, ctx, source=node, level=level)

    def _paragraph(self, node: LexborNode, ctx: _Context) -> None:
        text = inline_text(node)
        if text:
            self._emit(ElementType.PARAGRAPH, text, ctx, source=node)
        else:  # image-only paragraph
            for img in node.css("img"):
                self._image(img, ctx)

    def _code(self, node: LexborNode, ctx: _Context) -> None:
        pre = node if node.tag == "pre" else node.css_first("pre")
        if pre is None:
            return
        language = "mermaid" if "mermaid" in _classes(pre) else ctx.code_language
        caption = node.css_first(".filename") if node.tag != "pre" else None
        self._emit(
            ElementType.CODE,
            pre.text(deep=True).strip("\n"),
            ctx,
            language=language,
            attrs={"filename": inline_text(caption)} if caption else {},
        )

    def _callout(self, node: LexborNode, classes: set[str], ctx: _Context) -> None:
        kind = next((k for k in _CALLOUT_KINDS if k in classes), "note")
        title_node = node.css_first(".admonition-title")
        title = inline_text(title_node) if title_node else kind.title()
        if title_node:
            title_node.decompose()
        self._emit(
            ElementType.CALLOUT,
            render_markdown(node),
            ctx,
            source=node,
            attrs={"kind": kind, "title": title},
        )

    def _tabs(self, node: LexborNode, ctx: _Context) -> None:
        labels = [inline_text(lbl) for lbl in node.css(".tabbed-labels > label")]
        blocks = node.css(".tabbed-content > .tabbed-block")
        for i, block in enumerate(blocks):
            label = labels[i] if i < len(labels) else f"tab {i + 1}"
            self.walk(block, ctx.with_attr("tab", label))

    def _image(self, node: LexborNode, ctx: _Context) -> None:
        src = (node.attributes.get("src") or "").strip()
        if not src:
            return
        alt = (node.attributes.get("alt") or "").strip()
        self._emit(ElementType.IMAGE, alt, ctx, attrs={"src": urljoin(self._base_url, src)})


# -- markdown renderers (for blocks that are kept as one element) ---------------


def render_list(node: LexborNode, depth: int = 0) -> list[str]:
    lines: list[str] = []
    ordered = node.tag == "ol"
    items = [li for li in node.iter() if li.tag == "li"]
    for i, li in enumerate(items, start=1):
        nested: list[LexborNode] = []
        parts: list[str] = []
        for child in li.iter(include_text=True):
            if child.tag in {"ul", "ol"}:
                nested.append(child)
            elif child.tag == "-text":
                parts.append(child.text_content or "")
            else:
                parts.append(" " + inline_text(child) + " ")
        bullet = f"{i}." if ordered else "-"
        lines.append(f"{'  ' * depth}{bullet} {_WS.sub(' ', ''.join(parts)).strip()}")
        for sub in nested:
            lines.extend(render_list(sub, depth + 1))
    return lines


def render_table(node: LexborNode) -> str:
    rows = [
        [inline_text(cell).replace("|", "\\|") for cell in tr.iter() if cell.tag in {"th", "td"}]
        for tr in node.css("tr")
        if _owning_table(tr) == node.mem_id  # skip rows of tables nested in a cell
    ]
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _owning_table(tr: LexborNode) -> int | None:
    parent = tr.parent
    while parent is not None and parent.tag != "table":
        parent = parent.parent
    return parent.mem_id if parent is not None else None


def render_markdown(node: LexborNode) -> str:
    """Markdown for a mixed container (callout body): paragraphs, lists, code."""
    out: list[str] = []
    for child in node.iter(include_text=True):
        classes = _classes(child) if child.tag != "-text" else set()
        if child.tag in {"ul", "ol"}:
            out.append("\n".join(render_list(child)))
        elif child.tag == "pre" or "highlight" in classes:
            pre = child if child.tag == "pre" else child.css_first("pre")
            if pre is not None:
                out.append("```\n" + pre.text(deep=True).strip("\n") + "\n```")
        elif child.tag == "table":
            out.append(render_table(child))
        elif child.tag == "-text":
            out.append(_WS.sub(" ", child.text_content or "").strip())
        else:
            out.append(inline_text(child))
    return "\n\n".join(p for p in out if p)


# -- document -------------------------------------------------------------------


def _content_root(tree: LexborHTMLParser, extraction: ExtractionConfig) -> LexborNode | None:
    for selector in extraction.content_selectors:
        node = tree.css_first(selector)
        if node is not None:
            return node
    for noise in tree.css(_FALLBACK_NOISE):
        noise.decompose()
    return tree.body


def _links(root: LexborNode, base_url: str) -> list[Link]:
    links: dict[str, Link] = {}
    for a in root.css("a[href]"):
        href = (a.attributes.get("href") or "").strip()
        if href.startswith("#"):  # in-page anchor: not a reference to share
            continue
        url = urljoin(base_url, href)
        if urlsplit(url).scheme in {"http", "https"} and url not in links:
            links[url] = Link(url=url, text=inline_text(a))
    return list(links.values())


def content_area(tree: LexborHTMLParser, extraction: ExtractionConfig) -> LexborNode:
    """The DOM subtree the parser reads: noise stripped, configured removals applied."""
    tree.strip_tags(_NOISE_TAGS)
    root = _content_root(tree, extraction)
    if root is None:
        raise ValueError("no <body> to parse")
    for selector in extraction.remove_selectors:
        for node in root.css(selector):
            node.decompose()
    return root


def parse_html(page: RawPage, extraction: ExtractionConfig) -> ParsedDocument:
    tree = LexborHTMLParser(page.html)
    head_title = tree.css_first("title")
    meta_desc = tree.css_first('meta[name="description"]')
    html_node = tree.css_first("html")
    root = content_area(tree, extraction)

    walker = _Walker(base_url=page.final_url)
    walker.walk(root, _Context())

    h1 = next((e.text for e in walker.elements if e.level == 1), None)
    title = h1 or (inline_text(head_title) if head_title else "") or page.url
    return ParsedDocument(
        doc_id=doc_id_for(page.site_id, page.url),
        site_id=page.site_id,
        url=page.url,
        title=title,
        description=(meta_desc.attributes.get("content") or None) if meta_desc else None,
        language=html_node.attributes.get("lang") if html_node else None,
        elements=walker.elements,
        html_hash=page.html_hash,
        parser=PARSER_VERSION,
    )
