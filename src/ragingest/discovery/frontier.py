"""URL frontier: the single gate every candidate URL passes through.

Canonicalises, de-duplicates, applies site scope + robots rules, and enforces
``max_pages`` / ``max_depth``. Every rejection is counted by reason so the run
report can explain exactly why a URL was not crawled.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from ragingest.config.site import SiteConfig
from ragingest.ids import normalize_url


@dataclass(frozen=True, slots=True)
class FrontierItem:
    url: str  # canonical
    depth: int
    source: str  # "sitemap" | "start" | "link"


class Frontier:
    def __init__(self, site: SiteConfig, can_fetch: Callable[[str], bool]) -> None:
        self._site = site
        self._can_fetch = can_fetch
        self._seen: set[str] = set()
        self._accepted = 0
        self.rejected: Counter[str] = Counter()

    @property
    def accepted(self) -> int:
        return self._accepted

    def add(self, url: str, *, depth: int, source: str) -> FrontierItem | None:
        """Accept ``url`` if it passes every rule; returns the item to crawl, else None."""
        canonical = normalize_url(url)
        reason = self._reject_reason(canonical, depth)
        if reason:
            self.rejected[reason] += 1
            return None
        self._seen.add(canonical)
        self._accepted += 1
        return FrontierItem(url=canonical, depth=depth, source=source)

    def claim(self, url: str) -> bool:
        """Claim a redirect target. False if it was already queued or claimed."""
        canonical = normalize_url(url)
        if canonical in self._seen:
            return False
        self._seen.add(canonical)
        return True

    def _reject_reason(self, url: str, depth: int) -> str | None:
        if url in self._seen:
            return "duplicate"
        if not self._site.is_in_scope(url):
            return "out_of_scope"
        if depth > self._site.crawl.max_depth:
            return "max_depth"
        if self._site.respect_robots_txt and not self._can_fetch(url):
            return "robots_disallow"
        if self._accepted >= self._site.crawl.max_pages:
            return "max_pages"
        return None
