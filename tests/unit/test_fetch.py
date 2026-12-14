import time

import httpx
import pytest

from ragingest.config.site import CrawlConfig, SiteConfig
from ragingest.discovery.frontier import Frontier
from ragingest.fetch.http import FetchError, HttpFetcher, RateLimiter, parse_retry_after
from ragingest.fetch.links import extract_links

FAST = CrawlConfig(requests_per_second=1000, max_retries=2)


def fetcher(handler: httpx.MockTransport, crawl: CrawlConfig = FAST) -> HttpFetcher:
    return HttpFetcher(httpx.AsyncClient(transport=handler), crawl)


async def test_retries_429_honouring_retry_after_then_succeeds() -> None:
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, html="<p>ok</p>")

    res = await fetcher(httpx.MockTransport(handler)).fetch("https://ex.com/")
    assert res.status_code == 200 and res.attempts == 2 and res.text == "<p>ok</p>"


async def test_gives_up_after_max_retries() -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(503, headers={"Retry-After": "0"}))
    with pytest.raises(FetchError, match="HTTP 503 after 3 attempts"):
        await fetcher(transport).fetch("https://ex.com/")


async def test_404_is_returned_not_retried() -> None:
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        return httpx.Response(404)

    res = await fetcher(httpx.MockTransport(handler)).fetch("https://ex.com/missing")
    assert res.status_code == 404 and len(calls) == 1


async def test_non_html_body_not_downloaded() -> None:
    transport = httpx.MockTransport(
        lambda r: httpx.Response(
            200, content=b"%PDF-1.7...", headers={"content-type": "application/pdf"}
        )
    )
    res = await fetcher(transport).fetch("https://ex.com/file")
    assert not res.is_html and res.body == b""


async def test_rate_limiter_spaces_requests() -> None:
    limiter = RateLimiter(interval=0.05)
    start = time.monotonic()
    for _ in range(4):
        await limiter.wait()
    assert time.monotonic() - start >= 0.15  # 3 gaps of 50 ms


def test_robots_crawl_delay_slows_us_down_but_never_speeds_up() -> None:
    client = httpx.AsyncClient()
    assert (
        HttpFetcher(client, CrawlConfig(requests_per_second=2), crawl_delay=5).rate_limiter.interval
        == 5
    )
    assert (
        HttpFetcher(
            client, CrawlConfig(requests_per_second=2), crawl_delay=0.1
        ).rate_limiter.interval
        == 0.5
    )


def test_parse_retry_after() -> None:
    assert parse_retry_after("7") == 7.0
    assert parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT") == 0.0  # in the past
    assert parse_retry_after("garbage") is None
    assert parse_retry_after(None) is None


def test_extract_links() -> None:
    html = """<base href="/docs/">
      <a href="intro">rel</a> <a href="/abs">abs</a> <a href="https://other.com/x">ext</a>
      <a href="#top">frag</a> <a href="mailto:a@b.c">mail</a> <a href="javascript:void(0)">js</a>
      <a href="/skip" rel="nofollow">nf</a> <a href="intro">dup</a>"""
    assert extract_links(html, "https://ex.com/page") == [
        "https://ex.com/docs/intro",
        "https://ex.com/abs",
        "https://other.com/x",
    ]


def test_frontier_rules_and_rejection_reasons() -> None:
    site = SiteConfig.model_validate(
        {
            "site_id": "ex",
            "name": "Ex",
            "base_url": "https://ex.com/",
            "exclude_patterns": ["/private/"],
            "crawl": {"max_pages": 3, "max_depth": 1},
        }
    )
    frontier = Frontier(site, can_fetch=lambda url: "/blocked" not in url)
    assert frontier.add("https://ex.com/a#frag", depth=0, source="start")
    assert not frontier.add("https://EX.com/a", depth=0, source="link")  # same canonical URL
    assert not frontier.add("https://other.com/", depth=0, source="link")
    assert not frontier.add("https://ex.com/private/x", depth=0, source="link")
    assert not frontier.add("https://ex.com/blocked", depth=0, source="link")
    assert not frontier.add("https://ex.com/deep", depth=2, source="link")
    assert frontier.add("https://ex.com/b", depth=1, source="link")
    assert frontier.claim("https://ex.com/redirect-target")  # must not use up max_pages
    assert not frontier.claim("https://ex.com/b")  # already queued → not claimable
    assert frontier.add("https://ex.com/c", depth=1, source="link")
    assert not frontier.add("https://ex.com/d", depth=1, source="link")
    assert frontier.rejected == {
        "duplicate": 1,
        "out_of_scope": 2,
        "robots_disallow": 1,
        "max_depth": 1,
        "max_pages": 1,
    }
