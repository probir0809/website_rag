"""Stage 1+2: discover and fetch every in-scope page of a site.

    robots.txt (+ Content-Signal gate) → sitemap(s) + start URLs → frontier
      → N async workers: fetch → render decision → [browser] → save RawPage
      → follow links (if enabled) → back into the frontier

Produces ``data/raw/<site_id>/*.json.gz`` and a ``CrawlReport`` that explains
every page outcome (fetched / rendered / skipped / failed, and why).
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import httpx
import logfire
from pydantic import BaseModel, Field

from ragingest.config.settings import Settings
from ragingest.config.site import SiteConfig
from ragingest.discovery.frontier import Frontier, FrontierItem
from ragingest.discovery.robots import RobotsPolicy, load_robots
from ragingest.discovery.sitemap import collect_sitemap_urls
from ragingest.fetch.browser import BrowserRenderer, BrowserUnavailableError, Renderer
from ragingest.fetch.http import FetchError, HttpFetcher, HttpResult
from ragingest.fetch.links import extract_links
from ragingest.fetch.render_detect import RenderDecision, decide_render, visible_text_chars
from ragingest.ids import bytes_hash, normalize_url
from ragingest.models import PageStatus, RawPage, utcnow
from ragingest.storage.store import raw_store


class PageFailure(BaseModel):
    url: str
    error: str


class CrawlReport(BaseModel):
    site_id: str
    started_at: datetime = Field(default_factory=utcnow)
    finished_at: datetime | None = None
    duration_s: float = 0.0
    robots_found: bool = False
    content_signals: dict[str, bool] = Field(default_factory=dict)
    sitemap_urls: int = 0
    pages_saved: int = 0
    pages_static: int = 0
    pages_rendered: int = 0
    html_bytes: int = 0
    render_reasons: Counter[str] = Field(default_factory=Counter)
    skipped_urls: dict[str, str] = Field(default_factory=dict)  # url → reason
    frontier_rejected: Counter[str] = Field(default_factory=Counter)
    failures: list[PageFailure] = Field(default_factory=list)
    # Compared with the previous crawl: new / updated / unchanged / failed / deleted.
    page_status: Counter[str] = Field(default_factory=Counter)
    changed_urls: dict[str, str] = Field(default_factory=dict)  # url → new/updated/deleted
    deletion_skipped: str | None = None  # why missing pages were *not* deleted

    def save(self, data_dir: Path) -> Path:
        folder = data_dir / "reports" / self.site_id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"crawl-{self.started_at:%Y%m%dT%H%M%SZ}.json"
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path


class SiteCrawler:
    def __init__(
        self,
        site: SiteConfig,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        renderer: Renderer | None = None,
    ) -> None:
        self.site = site
        self.settings = settings
        self._transport = transport  # injectable for offline tests
        self._renderer = renderer
        self.store = raw_store(settings.data_dir, site.site_id)
        self.report = CrawlReport(site_id=site.site_id)
        self._queue: asyncio.Queue[FrontierItem] = asyncio.Queue()
        self._browser_warned = False
        self._previous: dict[str, str] = {}  # url → html_hash from the last crawl
        self._saved: set[str] = set()

    # ------------------------------------------------------------------ run ---
    async def run(self) -> CrawlReport:
        start = time.perf_counter()
        crawl = self.site.crawl
        limits = httpx.Limits(max_connections=crawl.concurrency * 2)
        with logfire.span("stage.crawl {site_id}", site_id=self.site.site_id) as span:
            self._previous = {page.url: page.html_hash for page in self.store}
            async with (
                httpx.AsyncClient(
                    limits=limits, timeout=crawl.timeout_seconds, transport=self._transport
                ) as client,
                self._renderer
                or BrowserRenderer(crawl.user_agent, crawl.timeout_seconds) as renderer,
            ):
                robots = await self._robots(client)
                fetcher = HttpFetcher(client, crawl, crawl_delay=robots.crawl_delay)
                frontier = Frontier(self.site, robots.can_fetch)
                await self._seed(client, frontier, robots)

                workers = [
                    asyncio.create_task(self._worker(fetcher, renderer, frontier))
                    for _ in range(crawl.concurrency)
                ]
                await self._queue.join()
                for w in workers:
                    w.cancel()
                await asyncio.gather(*workers, return_exceptions=True)
                self.report.frontier_rejected = frontier.rejected
            if self.report.failures:
                self.report.page_status[PageStatus.FAILED] = len(self.report.failures)
            self._delete_missing(frontier)

            self.report.finished_at = utcnow()
            self.report.duration_s = round(time.perf_counter() - start, 2)
            span.set_attributes(
                {
                    "pages_saved": self.report.pages_saved,
                    "pages_rendered": self.report.pages_rendered,
                    "failures": len(self.report.failures),
                    **{f"pages_{k}": v for k, v in self.report.page_status.items()},
                    "duration_s": self.report.duration_s,
                }
            )
        return self.report

    async def _robots(self, client: httpx.AsyncClient) -> RobotsPolicy:
        if not self.site.respect_robots_txt:
            return RobotsPolicy(user_agent=self.site.crawl.user_agent, exists=False)
        robots = await load_robots(client, str(self.site.base_url), self.site.crawl.user_agent)
        robots.assert_rag_allowed()  # Content-Signal ai-input=no → stop here
        self.report.robots_found = robots.exists
        self.report.content_signals = robots.content_signals
        return robots

    async def _seed(
        self, client: httpx.AsyncClient, frontier: Frontier, robots: RobotsPolicy
    ) -> None:
        # Configured sitemaps win; otherwise use those advertised in robots.txt.
        sitemaps = [str(u) for u in self.site.sitemap_urls] or robots.sitemaps
        entries = await collect_sitemap_urls(client, sitemaps, self.site.crawl.user_agent)
        self.report.sitemap_urls = len(entries)
        for entry in entries:
            self._enqueue(frontier, entry.url, depth=0, source="sitemap")
        for url in self.site.start_urls:
            self._enqueue(frontier, str(url), depth=0, source="start")
        logfire.info(
            "Seeded {count} URLs ({sitemap} from sitemaps)",
            count=frontier.accepted,
            sitemap=len(entries),
        )

    def _enqueue(self, frontier: Frontier, url: str, *, depth: int, source: str) -> None:
        item = frontier.add(url, depth=depth, source=source)
        if item is not None:
            self._queue.put_nowait(item)

    # -------------------------------------------------------------- workers ---
    async def _worker(self, fetcher: HttpFetcher, renderer: Renderer, frontier: Frontier) -> None:
        while True:
            item = await self._queue.get()
            try:
                await self._process(item, fetcher, renderer, frontier)
            except Exception as exc:  # one bad page must never kill the crawl
                logfire.exception("Unexpected error on {url}", url=item.url)
                self.report.failures.append(PageFailure(url=item.url, error=repr(exc)))
            finally:
                self._queue.task_done()

    async def _process(
        self,
        item: FrontierItem,
        fetcher: HttpFetcher,
        renderer: Renderer,
        frontier: Frontier,
    ) -> None:
        with logfire.span("page {url}", url=item.url, depth=item.depth, source=item.source) as span:
            try:
                res = await fetcher.fetch(item.url)
            except FetchError as exc:
                span.set_attribute("outcome", "failed")
                self.report.failures.append(PageFailure(url=item.url, error=str(exc)))
                return

            skip = self._skip_reason(res, frontier)
            if skip:
                span.set_attribute("outcome", f"skipped: {skip}")
                self.report.skipped_urls[item.url] = skip
                return

            html, decision, rendered = await self._maybe_render(item.url, res, renderer)
            page = RawPage(
                site_id=self.site.site_id,
                url=normalize_url(res.final_url),  # after redirects: one key per real page
                final_url=res.final_url,
                status_code=res.status_code,
                content_type=res.content_type,
                html=html,
                html_hash=bytes_hash(html.encode("utf-8")),
                elapsed_ms=round(res.elapsed_ms, 1),
                rendered=rendered,
                render_reason=decision.reason,
                render_metrics=decision.metrics,
            )
            self.store.save(page)
            self._saved.add(page.url)
            self._record_status(page)
            self.report.pages_saved += 1
            self.report.html_bytes += len(html)
            if rendered:
                self.report.pages_rendered += 1
            else:
                self.report.pages_static += 1
            self.report.render_reasons[decision.reason] += 1
            span.set_attributes(
                {
                    "outcome": "rendered" if rendered else "static",
                    "render_reason": decision.reason,
                    "status_code": res.status_code,
                    "html_bytes": len(html),
                    "attempts": res.attempts,
                }
            )

            if self.site.crawl.follow_links and item.depth < self.site.crawl.max_depth:
                for link in extract_links(html, res.final_url):
                    self._enqueue(frontier, link, depth=item.depth + 1, source="link")

    # --------------------------------------------------------- change tracking ---
    def _record_status(self, page: RawPage) -> None:
        old = self._previous.get(page.url)
        if old is None:
            status = PageStatus.NEW
        elif old == page.html_hash:
            status = PageStatus.UNCHANGED
        else:
            status = PageStatus.UPDATED
        self.report.page_status[status] += 1
        if status is not PageStatus.UNCHANGED:
            self.report.changed_urls[page.url] = status

    def _delete_missing(self, frontier: Frontier) -> None:
        """Drop stored pages the site no longer has; keep those that merely failed."""
        failed = {f.url for f in self.report.failures}
        missing = [u for u in self._previous if u not in self._saved and u not in failed]
        if not missing:
            return
        if frontier.rejected["max_pages"]:
            skip = "crawl stopped at max_pages; unreached pages may still exist"
        elif len(missing) * 2 > len(self._previous):
            skip = (
                f"{len(missing)} of {len(self._previous)} known pages would be deleted; "
                "looks like a broken crawl, not a site change"
            )
        else:
            skip = None
        if skip:
            self.report.deletion_skipped = skip
            logfire.warn("Not deleting {n} missing pages: {reason}", n=len(missing), reason=skip)
            return
        for url in missing:
            self.store.path_for(url).unlink(missing_ok=True)
            self.report.changed_urls[url] = PageStatus.DELETED
            self.report.page_status[PageStatus.DELETED] += 1
            logfire.info("Deleted {url}: no longer on the site", url=url)

    def _skip_reason(self, res: HttpResult, frontier: Frontier) -> str | None:
        final = normalize_url(res.final_url)
        if final != res.url:
            if not self.site.is_in_scope(final):
                return "redirected out of scope"
            if not frontier.claim(final):
                return "redirect to already-queued URL"
        if res.status_code >= 400:
            return f"HTTP {res.status_code}"
        if not res.is_html:
            return f"non-HTML ({res.content_type or 'unknown'})"
        return None

    async def _maybe_render(
        self, url: str, res: HttpResult, renderer: Renderer
    ) -> tuple[str, RenderDecision, bool]:
        static_html = res.text
        decision = decide_render(
            self.site.crawl.render, static_html, self.site.extraction.content_selectors
        )
        if not decision.render:
            return static_html, decision, False

        try:
            result = await renderer.render(url)
        except BrowserUnavailableError as exc:
            if not self._browser_warned:
                logfire.warn("Rendering needed but browser unavailable: {error}", error=str(exc))
                self._browser_warned = True
            return static_html, _amend(decision, "browser unavailable; kept static HTML"), False
        except Exception as exc:
            logfire.warn("Render failed for {url}: {error}", url=url, error=repr(exc))
            return static_html, _amend(decision, "render failed; kept static HTML"), False

        static_chars = visible_text_chars(static_html)
        rendered_chars = visible_text_chars(result.html)
        metrics = {
            **decision.metrics,
            "rendered_text_chars": rendered_chars,
            "render_ms": round(result.elapsed_ms, 1),
        }
        if rendered_chars <= static_chars:
            # JS added nothing: keep the (cheaper, deterministic) static HTML.
            return (
                static_html,
                RenderDecision(
                    False, f"{decision.reason}; render added no text, kept static", metrics
                ),
                False,
            )
        return result.html, RenderDecision(True, decision.reason, metrics), True


def _amend(decision: RenderDecision, note: str) -> RenderDecision:
    return RenderDecision(False, f"{decision.reason}; {note}", decision.metrics)


async def crawl_site(site: SiteConfig, settings: Settings) -> CrawlReport:
    report = await SiteCrawler(site, settings).run()
    path = report.save(settings.data_dir)
    logfire.info("Crawl report written to {path}", path=str(path))
    return report
