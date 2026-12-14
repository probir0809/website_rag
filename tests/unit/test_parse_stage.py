from pathlib import Path

from ragingest.config.settings import Settings
from ragingest.config.site import SiteConfig
from ragingest.ids import bytes_hash
from ragingest.models import RawPage
from ragingest.stages.parse import parse_site
from ragingest.storage.store import parsed_store, raw_store

SITE = SiteConfig.model_validate(
    {
        "site_id": "ex",
        "name": "Ex",
        "base_url": "https://ex.com/",
        "start_urls": ["https://ex.com/"],
    }
)


def raw(url: str) -> RawPage:
    html = f"<main><h1>Page</h1><p>Content of {url}</p></main>"
    return RawPage(
        site_id="ex",
        url=url,
        final_url=url,
        status_code=200,
        content_type="text/html",
        html=html,
        html_hash=bytes_hash(html.encode()),
        elapsed_ms=1.0,
    )


def test_page_deleted_from_raw_disappears_from_parsed(tmp_path: Path) -> None:
    settings = Settings.model_validate(
        {
            "GEMINI_API_KEY": "x",
            "QDRANT_CLUSTER_ENDPOINT": "http://q",
            "QDRANT_API_KEY": "x",
            "DATA_DIR": tmp_path,
        }
    )
    raws = raw_store(tmp_path, "ex")
    raws.save(raw("https://ex.com/a"))
    raws.save(raw("https://ex.com/b"))
    parse_site(SITE, settings)
    assert {d.url for d in parsed_store(tmp_path, "ex")} == {"https://ex.com/a", "https://ex.com/b"}

    raws.path_for("https://ex.com/b").unlink()  # the crawl deleted it: gone from the site
    parse_site(SITE, settings)
    assert {d.url for d in parsed_store(tmp_path, "ex")} == {"https://ex.com/a"}
