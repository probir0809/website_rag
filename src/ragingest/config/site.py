"""Per-website configuration.

Adding a new website to the chatbot = adding one YAML file under
``configs/sites/``. No code changes. Everything is validated up front so a
typo fails fast at load time, not 200 pages into a crawl.
"""

from __future__ import annotations

import re
from enum import StrEnum
from functools import cached_property
from pathlib import Path
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator


class RenderMode(StrEnum):
    """When to execute JavaScript (headless browser) for a page."""

    AUTO = "auto"  # heuristics decide per page (default)
    ALWAYS = "always"  # render every page (known SPA sites)
    NEVER = "never"  # static HTML only (fastest)


class CrawlConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_pages: int = Field(default=500, gt=0)
    max_depth: int = Field(default=5, ge=0)
    concurrency: int = Field(default=4, ge=1, le=32)
    requests_per_second: float = Field(default=2.0, gt=0)
    timeout_seconds: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    follow_links: bool = True  # also discover pages by following in-page links
    render: RenderMode = RenderMode.AUTO
    user_agent: str = "ragingest/0.1 (+https://github.com/; RAG ingestion bot)"


class ExtractionConfig(BaseModel):
    """CSS selectors describing where the real content lives."""

    model_config = ConfigDict(extra="forbid")

    # First selector that matches wins; falls back to heuristic main-content detection.
    content_selectors: list[str] = Field(default_factory=lambda: ["main", "article"])
    # Removed from the content root before parsing (nav, permalinks, banners ...).
    remove_selectors: list[str] = Field(default_factory=list)


class DropRule(BaseModel):
    """Drop every element whose ``<details>`` summary matches this regex."""

    model_config = ConfigDict(extra="forbid")

    details: str

    @field_validator("details")
    @classmethod
    def _must_compile(cls, pattern: str) -> str:
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
        return pattern


class CleaningConfig(BaseModel):
    """Site-specific cleaning; generic cleaning always runs regardless."""

    model_config = ConfigDict(extra="forbid")

    drop_elements: list[DropRule] = Field(default_factory=list)


class SiteConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    site_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{1,62}$")
    name: str
    base_url: HttpUrl
    start_urls: list[HttpUrl] = Field(default_factory=list)
    sitemap_urls: list[HttpUrl] = Field(default_factory=list)
    allowed_domains: list[str] = Field(default_factory=list)
    include_patterns: list[str] = Field(default_factory=list)  # regex on full URL
    exclude_patterns: list[str] = Field(default_factory=list)  # regex on full URL
    respect_robots_txt: bool = True
    crawl: CrawlConfig = Field(default_factory=CrawlConfig)
    extraction: ExtractionConfig = Field(default_factory=ExtractionConfig)
    cleaning: CleaningConfig = Field(default_factory=CleaningConfig)

    @field_validator("include_patterns", "exclude_patterns")
    @classmethod
    def _patterns_must_compile(cls, patterns: list[str]) -> list[str]:
        for p in patterns:
            try:
                re.compile(p)
            except re.error as exc:
                raise ValueError(f"invalid regex {p!r}: {exc}") from exc
        return patterns

    @model_validator(mode="after")
    def _defaults_from_base_url(self) -> SiteConfig:
        host = urlparse(str(self.base_url)).hostname
        if not self.allowed_domains and host:
            self.allowed_domains = [host]
        if not self.start_urls and not self.sitemap_urls:
            self.start_urls = [self.base_url]
        return self

    # --- URL scoping -----------------------------------------------------------
    @cached_property
    def _include_re(self) -> list[re.Pattern[str]]:
        return [re.compile(p) for p in self.include_patterns]

    @cached_property
    def _exclude_re(self) -> list[re.Pattern[str]]:
        return [re.compile(p) for p in self.exclude_patterns]

    def is_in_scope(self, url: str) -> bool:
        """True if ``url`` belongs to this site and passes include/exclude rules."""
        if not self.is_own_host(url):
            return False
        if any(r.search(url) for r in self._exclude_re):
            return False
        return not self._include_re or any(r.search(url) for r in self._include_re)

    def is_own_host(self, url: str) -> bool:
        """True if ``url`` is http(s) on one of the site's allowed domains."""
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            return False
        host = parsed.hostname or ""
        return any(host == d or host.endswith("." + d) for d in self.allowed_domains)


def load_site_config(path: Path) -> SiteConfig:
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at top level")
    return SiteConfig.model_validate(raw)


def resolve_site(site: str, sites_dir: Path) -> SiteConfig:
    """Accept either a site id (``fastapi_docs``) or a path to a YAML file."""
    candidate = Path(site)
    if candidate.suffix in {".yaml", ".yml"} and candidate.exists():
        return load_site_config(candidate)
    path = sites_dir / f"{site}.yaml"
    if not path.exists():
        available = sorted(p.stem for p in sites_dir.glob("*.yaml"))
        raise FileNotFoundError(f"no site config {path}; available: {available}")
    cfg = load_site_config(path)
    if cfg.site_id != path.stem:
        raise ValueError(f"{path}: site_id {cfg.site_id!r} must match file name {path.stem!r}")
    return cfg
