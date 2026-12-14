"""Headless-browser rendering (Playwright / Chromium), used only when needed.

The browser is launched lazily on the first page that needs it, so static
sites never pay the startup cost. Images, fonts and media are blocked: we only
need the DOM after scripts run.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from types import TracebackType
from typing import TYPE_CHECKING, Protocol

import logfire

if TYPE_CHECKING:
    from playwright.async_api import Browser, BrowserContext, Playwright, Route

_BLOCKED_RESOURCES = frozenset({"image", "media", "font"})
MAX_CONCURRENT_RENDERS = 2  # each Chromium page costs ~100+ MB


class Renderer(Protocol):
    """Anything that can render a URL to HTML (real browser, or a test fake)."""

    async def __aenter__(self) -> Renderer: ...
    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None: ...
    async def render(self, url: str) -> RenderResult: ...


class BrowserUnavailableError(RuntimeError):
    """Playwright or its Chromium build is not installed."""


@dataclass(frozen=True, slots=True)
class RenderResult:
    html: str
    final_url: str
    status_code: int
    elapsed_ms: float


class BrowserRenderer:
    def __init__(self, user_agent: str, timeout_seconds: float) -> None:
        self._user_agent = user_agent
        self._timeout_ms = timeout_seconds * 1000
        self._semaphore = asyncio.Semaphore(MAX_CONCURRENT_RENDERS)
        self._start_lock = asyncio.Lock()
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None

    async def __aenter__(self) -> BrowserRenderer:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def _ensure_started(self) -> BrowserContext:
        async with self._start_lock:
            if self._context is not None:
                return self._context
            try:
                from playwright.async_api import async_playwright
            except ImportError as exc:  # pragma: no cover - dependency is declared
                raise BrowserUnavailableError("playwright is not installed") from exc
            with logfire.span("browser.launch"):
                self._playwright = await async_playwright().start()
                try:
                    self._browser = await self._playwright.chromium.launch(headless=True)
                except Exception as exc:
                    await self._playwright.stop()
                    self._playwright = None
                    raise BrowserUnavailableError(
                        "Chromium missing; run: uv run playwright install chromium-headless-shell"
                    ) from exc
                self._context = await self._browser.new_context(
                    user_agent=self._user_agent, java_script_enabled=True
                )
                await self._context.route("**/*", _block_heavy_resources)
            return self._context

    async def render(self, url: str) -> RenderResult:
        context = await self._ensure_started()
        async with self._semaphore:
            start = time.perf_counter()
            page = await context.new_page()
            try:
                response = await page.goto(
                    url, wait_until="domcontentloaded", timeout=self._timeout_ms
                )
                # Let client-side fetches settle; many SPAs never go fully idle,
                # so a timeout here is expected and not an error.
                try:
                    await page.wait_for_load_state(
                        "networkidle", timeout=min(self._timeout_ms, 10_000)
                    )
                except Exception:
                    logfire.debug("networkidle not reached for {url}; using current DOM", url=url)
                html = await page.content()
                return RenderResult(
                    html=html,
                    final_url=page.url,
                    status_code=response.status if response else 0,
                    elapsed_ms=(time.perf_counter() - start) * 1000,
                )
            finally:
                await page.close()

    async def close(self) -> None:
        if self._context is not None:
            await self._context.close()
        if self._browser is not None:
            await self._browser.close()
        if self._playwright is not None:
            await self._playwright.stop()
        self._context = self._browser = self._playwright = None


async def _block_heavy_resources(route: Route) -> None:
    if route.request.resource_type in _BLOCKED_RESOURCES:
        await route.abort()
    else:
        await route.continue_()
