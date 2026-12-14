"""Outgoing-link extraction for crawl discovery."""

from __future__ import annotations

from urllib.parse import urljoin, urlsplit

from selectolax.lexbor import LexborHTMLParser

_SKIP_SCHEMES = ("javascript:", "mailto:", "tel:", "data:", "#")


def extract_links(html: str, page_url: str) -> list[str]:
    """Absolute http(s) URLs of every ``<a href>``, in document order, de-duplicated.

    Honours ``<base href>``. ``rel=nofollow`` links are skipped.
    """
    tree = LexborHTMLParser(html)
    base_node = tree.css_first("base[href]")
    base = urljoin(page_url, base_node.attributes.get("href") or "") if base_node else page_url

    links: dict[str, None] = {}
    for a in tree.css("a[href]"):
        href = (a.attributes.get("href") or "").strip()
        if not href or href.lower().startswith(_SKIP_SCHEMES):
            continue
        if "nofollow" in (a.attributes.get("rel") or "").lower():
            continue
        absolute = urljoin(base, href)
        if urlsplit(absolute).scheme in {"http", "https"}:
            links[absolute] = None
    return list(links)
