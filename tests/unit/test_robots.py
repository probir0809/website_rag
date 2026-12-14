import httpx
import pytest

from ragingest.discovery.robots import (
    ContentSignalRefusedError,
    RobotsUnavailableError,
    load_robots,
    parse_content_signals,
)

UA = "ragingest/0.1 (+https://example.com)"


def test_content_signals_star_group() -> None:
    txt = "User-agent: *\nContent-Signal: search=yes, ai-input=no, ai-train=no\nAllow: /\n"
    assert parse_content_signals(txt, UA) == {"search": True, "ai-input": False, "ai-train": False}


def test_own_user_agent_group_overrides_star() -> None:
    txt = (
        "User-agent: *\nContent-Signal: ai-input=no\n\n"
        "User-agent: ragingest\nContent-Signal: ai-input=yes\n"
    )
    assert parse_content_signals(txt, UA)["ai-input"] is True


def test_other_bots_signals_ignored_and_comments_stripped() -> None:
    txt = "# Content-Signal: ai-input=no\nUser-agent: OtherBot\nContent-Signal: ai-input=no\n"
    assert parse_content_signals(txt, UA) == {}


def _client(status: int, body: str = "") -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(status, text=body))
    )


async def test_missing_robots_allows_everything() -> None:
    async with _client(404) as client:
        policy = await load_robots(client, "https://example.com/", UA)
    assert not policy.exists
    assert policy.can_fetch("https://example.com/anything")
    assert policy.rag_allowed is None


async def test_server_error_means_do_not_crawl() -> None:
    async with _client(503) as client:
        with pytest.raises(RobotsUnavailableError):
            await load_robots(client, "https://example.com/", UA)


async def test_rules_delay_sitemaps_and_rag_refusal() -> None:
    body = (
        "User-agent: *\nDisallow: /private/\nCrawl-delay: 3\n"
        "Content-Signal: ai-input=no\nSitemap: https://example.com/sitemap.xml\n"
    )
    async with _client(200, body) as client:
        policy = await load_robots(client, "https://example.com/", UA)
    assert not policy.can_fetch("https://example.com/private/x")
    assert policy.can_fetch("https://example.com/public")
    assert policy.crawl_delay == 3.0
    assert policy.sitemaps == ["https://example.com/sitemap.xml"]
    with pytest.raises(ContentSignalRefusedError):
        policy.assert_rag_allowed()
