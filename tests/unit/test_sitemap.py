import gzip

import httpx
import pytest

from ragingest.discovery.sitemap import collect_sitemap_urls, parse_sitemap

NS = 'xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"'
URLSET = (
    f"<urlset {NS}><url><loc>https://ex.com/a</loc><lastmod>2026-01-01</lastmod></url>"
    "<url><loc>https://ex.com/b</loc></url></urlset>"
).encode()
INDEX = (
    f"<sitemapindex {NS}><sitemap><loc>https://ex.com/s1.xml.gz</loc></sitemap>"
    "<sitemap><loc>https://ex.com/broken.xml</loc></sitemap></sitemapindex>"
).encode()


def test_parse_urlset() -> None:
    pages, children = parse_sitemap(URLSET)
    assert [(p.url, p.lastmod) for p in pages] == [
        ("https://ex.com/a", "2026-01-01"),
        ("https://ex.com/b", None),
    ]
    assert children == []


def test_parse_gzipped_index() -> None:
    pages, children = parse_sitemap(gzip.compress(INDEX))
    assert pages == []
    assert children == ["https://ex.com/s1.xml.gz", "https://ex.com/broken.xml"]


def test_entity_expansion_attack_rejected() -> None:
    evil = b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><urlset>&a;</urlset>'
    with pytest.raises(ValueError):  # defusedxml raises a ValueError subclass
        parse_sitemap(evil)


async def test_collect_follows_index_and_survives_broken_child() -> None:
    routes = {
        "/sitemap.xml": httpx.Response(200, content=INDEX),
        "/s1.xml.gz": httpx.Response(200, content=gzip.compress(URLSET)),
        "/broken.xml": httpx.Response(200, content=b"<not-xml"),
    }
    transport = httpx.MockTransport(lambda req: routes.get(req.url.path, httpx.Response(404)))
    async with httpx.AsyncClient(transport=transport) as client:
        entries = await collect_sitemap_urls(client, ["https://ex.com/sitemap.xml"], "ua")
    assert [e.url for e in entries] == ["https://ex.com/a", "https://ex.com/b"]
