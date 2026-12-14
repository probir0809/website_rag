"""End-to-end crawl over a fake website (no network, no real browser)."""

from pathlib import Path
from types import TracebackType

import httpx
import pytest

from ragingest.config.settings import Settings
from ragingest.config.site import SiteConfig
from ragingest.discovery.robots import ContentSignalRefusedError
from ragingest.fetch.browser import RenderResult
from ragingest.stages.crawl import SiteCrawler
from ragingest.storage.store import raw_store

PROSE = "<p>" + "Real documentation content about path parameters. " * 20 + "</p>"
SITEMAP = (
    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
    "<url><loc>https://ex.com/</loc></url><url><loc>https://ex.com/spa</loc></url>"
    "</urlset>"
)
PAGES: dict[str, httpx.Response] = {
    "/robots.txt": httpx.Response(200, text="User-agent: *\nDisallow: /admin/\n"),
    "/sitemap.xml": httpx.Response(200, text=SITEMAP),
    "/": httpx.Response(
        200,
        html=f"""<main>{PROSE}
        <a href="/guide">guide</a> <a href="/admin/x">admin</a> <a href="/file.pdf">pdf</a>
        <a href="/gone">gone</a> <a href="/leave">leave</a> <a href="https://other.com/">ext</a>
        <a href="/old-guide">old</a> <a href="/moved">moved</a>
        </main><script>analytics()</script>""",
    ),
    "/guide": httpx.Response(200, html=f"<main>{PROSE}<a href='/'>home</a></main>"),
    "/spa": httpx.Response(200, html='<div id="root"></div><script src="/app.js"></script>'),
    "/file.pdf": httpx.Response(200, content=b"%PDF", headers={"content-type": "application/pdf"}),
    "/leave": httpx.Response(301, headers={"location": "https://other.com/landing"}),
    # Redirect to a page that is already queued: must not be saved twice.
    "/old-guide": httpx.Response(301, headers={"location": "/guide"}),
    # Redirect to a page reachable no other way: saved under its final URL.
    "/moved": httpx.Response(301, headers={"location": "/new-home"}),
    "/new-home": httpx.Response(200, html=f"<main>{PROSE}</main>"),
}


def handler(req: httpx.Request) -> httpx.Response:
    if req.url.host == "other.com":
        return httpx.Response(200, html="<p>elsewhere</p>")
    return PAGES.get(req.url.path, httpx.Response(404))


class FakeRenderer:
    def __init__(self) -> None:
        self.rendered: list[str] = []

    async def __aenter__(self) -> "FakeRenderer":
        return self

    async def __aexit__(
        self, t: type[BaseException] | None, e: BaseException | None, tb: TracebackType | None
    ) -> None:
        return None

    async def render(self, url: str) -> RenderResult:
        self.rendered.append(url)
        return RenderResult(
            html=f'<div id="root"><main>{PROSE}</main></div>',
            final_url=url,
            status_code=200,
            elapsed_ms=5.0,
        )


def make_site(**crawl: object) -> SiteConfig:
    return SiteConfig.model_validate(
        {
            "site_id": "ex",
            "name": "Ex",
            "base_url": "https://ex.com/",
            "sitemap_urls": ["https://ex.com/sitemap.xml"],
            "crawl": {"requests_per_second": 1000, "max_retries": 0, **crawl},
            "extraction": {"content_selectors": ["main"]},
        }
    )


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings.model_validate(
        {
            "GEMINI_API_KEY": "x",
            "QDRANT_CLUSTER_ENDPOINT": "http://q",
            "QDRANT_API_KEY": "x",
            "DATA_DIR": tmp_path,
        }
    )


async def test_full_crawl(settings: Settings) -> None:
    renderer = FakeRenderer()
    crawler = SiteCrawler(
        make_site(), settings, transport=httpx.MockTransport(handler), renderer=renderer
    )
    report = await crawler.run()

    saved = {p.url: p for p in raw_store(settings.data_dir, "ex")}
    assert set(saved) == {
        "https://ex.com/",
        "https://ex.com/guide",
        "https://ex.com/spa",
        "https://ex.com/new-home",
    }

    # Only the SPA shell was rendered, despite every page carrying <script> tags.
    assert renderer.rendered == ["https://ex.com/spa"]
    assert saved["https://ex.com/spa"].rendered
    assert saved["https://ex.com/spa"].render_reason == "empty SPA mount point '#root'"
    assert not saved["https://ex.com/"].rendered

    assert report.pages_saved == 4 and report.pages_rendered == 1
    assert report.skipped_urls == {
        "https://ex.com/gone": "HTTP 404",
        "https://ex.com/file.pdf": "non-HTML (application/pdf)",
        "https://ex.com/leave": "redirected out of scope",
        "https://ex.com/old-guide": "redirect to already-queued URL",
    }
    assert report.frontier_rejected["robots_disallow"] == 1
    assert report.frontier_rejected["out_of_scope"] == 1
    assert report.failures == []


async def test_render_that_adds_nothing_keeps_static_html(settings: Settings) -> None:
    class UselessRenderer(FakeRenderer):
        async def render(self, url: str) -> RenderResult:
            return RenderResult(
                html='<div id="root"></div>', final_url=url, status_code=200, elapsed_ms=1.0
            )

    crawler = SiteCrawler(
        make_site(follow_links=False),
        settings,
        transport=httpx.MockTransport(handler),
        renderer=UselessRenderer(),
    )
    report = await crawler.run()
    assert report.pages_rendered == 0
    spa = next(p for p in raw_store(settings.data_dir, "ex") if p.url.endswith("/spa"))
    assert "render added no text, kept static" in (spa.render_reason or "")


async def test_content_signal_opt_out_stops_before_fetching(settings: Settings) -> None:
    fetched: list[str] = []

    def opt_out(req: httpx.Request) -> httpx.Response:
        fetched.append(req.url.path)
        return httpx.Response(200, text="User-agent: *\nContent-Signal: ai-input=no\n")

    crawler = SiteCrawler(
        make_site(), settings, transport=httpx.MockTransport(opt_out), renderer=FakeRenderer()
    )
    with pytest.raises(ContentSignalRefusedError):
        await crawler.run()
    assert fetched == ["/robots.txt"]


# ---------------------------------------------------------- incremental re-crawl ---


def site_handler(pages: dict[str, str | int]) -> httpx.MockTransport:
    """``pages``: path → HTML body, or an HTTP status code."""
    urls = "".join(f"<url><loc>https://ex.com{p}</loc></url>" for p in pages)
    sitemap = f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>'

    def handle(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\n")
        if req.url.path == "/sitemap.xml":
            return httpx.Response(200, text=sitemap)
        body = pages.get(req.url.path, 404)
        if isinstance(body, int):
            return httpx.Response(body)
        return httpx.Response(200, html=f"<main>{PROSE}{body}</main>")

    return httpx.MockTransport(handle)


async def crawl(settings: Settings, pages: dict[str, str | int], **crawl_cfg: object):  # type: ignore[no-untyped-def]
    site = make_site(follow_links=False, **crawl_cfg)
    crawler = SiteCrawler(site, settings, transport=site_handler(pages), renderer=FakeRenderer())
    return await crawler.run()


def stored(settings: Settings) -> set[str]:
    return {p.url.removeprefix("https://ex.com") for p in raw_store(settings.data_dir, "ex")}


BASE: dict[str, str | int] = {"/a": "a", "/b": "b", "/c": "c", "/d": "d"}


async def test_recrawl_reports_new_updated_unchanged(settings: Settings) -> None:
    first = await crawl(settings, BASE)
    assert first.page_status == {"new": 4}

    second = await crawl(settings, {**BASE, "/b": "b edited", "/e": "e"})
    assert second.page_status == {"unchanged": 3, "updated": 1, "new": 1}
    assert second.changed_urls == {"https://ex.com/b": "updated", "https://ex.com/e": "new"}


async def test_pages_removed_from_the_site_are_deleted(settings: Settings) -> None:
    await crawl(settings, BASE)
    pages = {**BASE, "/c": 404}  # gone (404)
    del pages["/d"]  # no longer in the sitemap at all
    report = await crawl(settings, pages)
    assert stored(settings) == {"/a", "/b"}
    assert report.page_status["deleted"] == 2
    assert report.changed_urls["https://ex.com/d"] == "deleted"


async def test_failed_fetch_keeps_the_previous_copy(settings: Settings) -> None:
    await crawl(settings, BASE)
    report = await crawl(settings, {**BASE, "/c": 503})  # site hiccup, not a removal
    assert stored(settings) == {"/a", "/b", "/c", "/d"}
    assert report.page_status["failed"] == 1 and "deleted" not in report.page_status


async def test_no_deletion_when_crawl_was_cut_short_by_max_pages(settings: Settings) -> None:
    await crawl(settings, BASE)
    report = await crawl(settings, BASE, max_pages=2)
    assert stored(settings) == {"/a", "/b", "/c", "/d"}
    assert report.deletion_skipped and "max_pages" in report.deletion_skipped


async def test_no_mass_deletion_when_most_pages_vanish(settings: Settings) -> None:
    await crawl(settings, BASE)
    report = await crawl(settings, {"/a": "a"})  # e.g. a broken sitemap
    assert stored(settings) == {"/a", "/b", "/c", "/d"}
    assert report.deletion_skipped and "3 of 4" in report.deletion_skipped
