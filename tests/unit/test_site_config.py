from pathlib import Path

import pytest
from pydantic import ValidationError

from ragingest.config.site import RenderMode, SiteConfig, resolve_site

SITES_DIR = Path(__file__).parents[2] / "configs" / "sites"


def make(**overrides: object) -> SiteConfig:
    base: dict[str, object] = {
        "site_id": "example",
        "name": "Example",
        "base_url": "https://docs.example.com/",
    }
    return SiteConfig.model_validate(base | overrides)


def test_defaults_derived_from_base_url() -> None:
    cfg = make()
    assert cfg.allowed_domains == ["docs.example.com"]
    assert [str(u) for u in cfg.start_urls] == ["https://docs.example.com/"]
    assert cfg.crawl.render is RenderMode.AUTO


def test_scope_rules() -> None:
    cfg = make(
        allowed_domains=["example.com"],
        include_patterns=[r"/docs/"],
        exclude_patterns=[r"/docs/private/", r"\.pdf$"],
    )
    assert cfg.is_in_scope("https://example.com/docs/intro")
    assert cfg.is_in_scope("https://api.example.com/docs/intro")  # subdomain allowed
    assert not cfg.is_in_scope("https://example.com/blog/post")  # not included
    assert not cfg.is_in_scope("https://example.com/docs/private/x")  # excluded
    assert not cfg.is_in_scope("https://example.com/docs/file.pdf")
    assert not cfg.is_in_scope("https://evil-example.com/docs/intro")  # suffix trick
    assert not cfg.is_in_scope("mailto:hi@example.com")


@pytest.mark.parametrize(
    "bad",
    [
        {"site_id": "Has Spaces"},
        {"include_patterns": ["([unclosed"]},
        {"crawl": {"concurrency": 0}},
        {"crawl": {"render": "sometimes"}},
        {"unknown_key": True},  # typos fail fast
    ],
)
def test_invalid_configs_rejected(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        make(**bad)


def test_fastapi_config_loads_and_scopes_correctly() -> None:
    cfg = resolve_site("fastapi_docs", SITES_DIR)
    assert cfg.site_id == "fastapi_docs"
    assert cfg.is_in_scope("https://fastapi.tiangolo.com/tutorial/first-steps/")
    assert cfg.is_in_scope("https://fastapi.tiangolo.com/advanced/security/oauth2-scopes/")
    # translations, internal pages and assets are out of scope
    assert not cfg.is_in_scope("https://fastapi.tiangolo.com/es/tutorial/first-steps/")
    assert not cfg.is_in_scope("https://fastapi.tiangolo.com/zh-hant/")
    assert not cfg.is_in_scope("https://fastapi.tiangolo.com/hi/")
    assert not cfg.is_in_scope("https://fastapi.tiangolo.com/_llm-test/")
    assert not cfg.is_in_scope("https://fastapi.tiangolo.com/img/logo.png")
    # English pages whose first path segment happens to be short are kept
    assert cfg.is_in_scope("https://fastapi.tiangolo.com/async/")
    # Images are not crawl targets but are the site's own (enrichment may fetch them)
    assert cfg.is_own_host("https://fastapi.tiangolo.com/img/logo.png")
    assert not cfg.is_own_host("https://img.shields.io/badge/x.svg")
    assert not cfg.is_own_host("data:image/png;base64,AAAA")


def test_resolve_site_unknown_lists_available() -> None:
    with pytest.raises(FileNotFoundError, match="fastapi_docs"):
        resolve_site("does_not_exist", SITES_DIR)
