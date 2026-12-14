"""Polite async HTTP fetching.

- Global rate limit (requests/second, or the site's robots Crawl-delay if slower)
- Bounded concurrency is enforced by the caller's worker pool
- Retries with exponential backoff + jitter on timeouts, 429 and 5xx,
  honouring ``Retry-After``
- Response-size cap, so one huge file can't exhaust memory
"""

from __future__ import annotations

import asyncio
import email.utils
import random
import time
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx
import logfire

from ragingest.config.site import CrawlConfig

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_BODY_BYTES = 15 * 1024 * 1024
MAX_BACKOFF_SECONDS = 60.0


class FetchError(RuntimeError):
    """A URL could not be fetched after all retries."""


@dataclass(frozen=True, slots=True)
class HttpResult:
    url: str
    final_url: str
    status_code: int
    content_type: str
    body: bytes
    encoding: str
    elapsed_ms: float
    attempts: int
    retry_after: float | None = None  # parsed Retry-After on 429/5xx

    @property
    def is_html(self) -> bool:
        return self.content_type in {"text/html", "application/xhtml+xml"}

    @property
    def text(self) -> str:
        return self.body.decode(self.encoding, errors="replace")


class RateLimiter:
    """Spaces request starts at least ``interval`` seconds apart (process-wide)."""

    def __init__(self, interval: float) -> None:
        self.interval = interval
        self._lock = asyncio.Lock()
        self._next_at = 0.0

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            delay = self._next_at - now
            if delay > 0:
                await asyncio.sleep(delay)
            self._next_at = max(now, self._next_at) + self.interval


def parse_retry_after(value: str | None) -> float | None:
    """``Retry-After`` is either delta-seconds or an HTTP-date."""
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


def backoff_delay(attempt: int, retry_after: float | None = None) -> float:
    if retry_after is not None:
        return min(retry_after, MAX_BACKOFF_SECONDS)
    return min(2.0**attempt + random.uniform(0, 1), MAX_BACKOFF_SECONDS)


class HttpFetcher:
    def __init__(
        self,
        client: httpx.AsyncClient,
        crawl: CrawlConfig,
        crawl_delay: float | None = None,
    ) -> None:
        self._client = client
        self._crawl = crawl
        interval = 1.0 / crawl.requests_per_second
        if crawl_delay and crawl_delay > interval:
            interval = crawl_delay  # robots.txt asks us to be slower: obey
        self.rate_limiter = RateLimiter(interval)

    async def fetch(self, url: str) -> HttpResult:
        last_error = "unknown"
        for attempt in range(self._crawl.max_retries + 1):
            await self.rate_limiter.wait()
            start = time.perf_counter()
            retry_after: float | None = None
            try:
                result = await self._get_once(url, attempt + 1, start)
            except httpx.TransportError as exc:  # timeouts, DNS, connection resets
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                if result.status_code not in RETRYABLE_STATUS:
                    return result
                last_error = f"HTTP {result.status_code}"
                retry_after = result.retry_after

            if attempt < self._crawl.max_retries:
                delay = backoff_delay(attempt, retry_after)
                logfire.warn(
                    "Retrying {url} in {delay:.1f}s after {error} (attempt {attempt})",
                    url=url,
                    delay=delay,
                    error=last_error,
                    attempt=attempt + 1,
                )
                await asyncio.sleep(delay)

        raise FetchError(f"{url}: {last_error} after {self._crawl.max_retries + 1} attempts")

    async def _get_once(self, url: str, attempt: int, start: float) -> HttpResult:
        async with self._client.stream(
            "GET",
            url,
            headers={"User-Agent": self._crawl.user_agent, "Accept": "text/html,*/*;q=0.8"},
            follow_redirects=True,
            timeout=self._crawl.timeout_seconds,
        ) as resp:
            content_type = resp.headers.get("content-type", "").split(";")[0].strip().lower()
            body = bytearray()
            # Only HTML bodies are needed now; other types are recorded, not downloaded.
            if resp.status_code < 400 and content_type in {"text/html", "application/xhtml+xml"}:
                async for part in resp.aiter_bytes():
                    body.extend(part)
                    if len(body) > MAX_BODY_BYTES:
                        raise FetchError(f"{url}: body exceeds {MAX_BODY_BYTES} bytes")
            return HttpResult(
                url=url,
                final_url=str(resp.url),
                status_code=resp.status_code,
                content_type=content_type,
                body=bytes(body),
                encoding=resp.encoding or "utf-8",
                elapsed_ms=(time.perf_counter() - start) * 1000,
                attempts=attempt,
                retry_after=(
                    parse_retry_after(resp.headers.get("retry-after"))
                    if resp.status_code in RETRYABLE_STATUS
                    else None
                ),
            )
