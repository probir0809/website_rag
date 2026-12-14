"""Sitemap discovery: urlsets, sitemap indexes (recursive) and .xml.gz.

XML from the web is untrusted, so it is parsed with ``defusedxml`` (blocks
entity-expansion "billion laughs" and external-entity attacks).
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass

import httpx
import logfire
from defusedxml import ElementTree

MAX_SITEMAPS = 50  # guards against runaway / cyclic sitemap indexes
MAX_SITEMAP_BYTES = 50 * 1024 * 1024  # sitemaps.org limit (uncompressed)


@dataclass(frozen=True, slots=True)
class SitemapEntry:
    url: str
    lastmod: str | None = None


def _local(tag: str) -> str:
    """'{http://www.sitemaps.org/schemas/sitemap/0.9}loc' → 'loc'."""
    return tag.rsplit("}", 1)[-1]


def parse_sitemap(xml_bytes: bytes) -> tuple[list[SitemapEntry], list[str]]:
    """Return (page entries, child sitemap URLs) from one sitemap document."""
    if xml_bytes[:2] == b"\x1f\x8b":
        xml_bytes = gzip.decompress(xml_bytes)
    if len(xml_bytes) > MAX_SITEMAP_BYTES:
        raise ValueError("sitemap exceeds 50 MiB")

    root = ElementTree.fromstring(xml_bytes)
    kind = _local(root.tag)
    pages: list[SitemapEntry] = []
    children: list[str] = []

    for node in root:
        fields = {_local(child.tag): (child.text or "").strip() for child in node}
        loc = fields.get("loc")
        if not loc:
            continue
        if kind == "sitemapindex":
            children.append(loc)
        elif kind == "urlset":
            pages.append(SitemapEntry(url=loc, lastmod=fields.get("lastmod") or None))
    return pages, children


async def collect_sitemap_urls(
    client: httpx.AsyncClient, sitemap_urls: list[str], user_agent: str
) -> list[SitemapEntry]:
    """Breadth-first over sitemap indexes; returns de-duplicated page entries."""
    queue = list(dict.fromkeys(sitemap_urls))
    seen: set[str] = set()
    entries: dict[str, SitemapEntry] = {}

    with logfire.span("sitemap.collect", roots=len(queue)) as span:
        while queue and len(seen) < MAX_SITEMAPS:
            url = queue.pop(0)
            if url in seen:
                continue
            seen.add(url)
            try:
                resp = await client.get(url, headers={"User-Agent": user_agent})
                resp.raise_for_status()
                pages, children = parse_sitemap(resp.content)
            except (httpx.HTTPError, ValueError, ElementTree.ParseError) as exc:
                # A broken sitemap shouldn't kill the crawl; link-following still works.
                logfire.warn("Sitemap {url} unusable: {error}", url=url, error=str(exc))
                continue
            for entry in pages:
                entries.setdefault(entry.url, entry)
            queue.extend(c for c in children if c not in seen)
            logfire.info(
                "Sitemap {url}: {pages} pages, {children} child sitemaps",
                url=url,
                pages=len(pages),
                children=len(children),
            )

        span.set_attributes({"sitemaps_read": len(seen), "urls": len(entries)})
    return list(entries.values())
