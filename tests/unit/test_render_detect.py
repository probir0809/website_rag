import pytest

from ragingest.config.site import RenderMode
from ragingest.fetch.render_detect import decide_render

PROSE = "FastAPI is a modern web framework for building APIs with Python. " * 20
ANALYTICS = "<script>window.dataLayer=[];function gtag(){dataLayer.push(arguments)}</script>"


def page(body: str, head: str = "") -> str:
    return f"<html><head>{head}</head><body>{body}</body></html>"


@pytest.mark.parametrize(
    ("html", "selectors", "expected_render", "reason_fragment"),
    [
        # Static docs page with analytics scripts: has JS, but content is in HTML.
        (
            page(f"<nav>Home</nav><article>{PROSE}</article>{ANALYTICS}"),
            ["article"],
            False,
            "static HTML has content",
        ),
        # React SPA shell: empty mount point + bundle.
        (
            page('<div id="root"></div><script src="/static/js/main.js"></script>'),
            [],
            True,
            "empty SPA mount point '#root'",
        ),
        # Next.js with SSR: mount point is full of server-rendered content → no render.
        (
            page(f'<div id="__next"><main>{PROSE}</main></div>'),
            ["main"],
            False,
            "static HTML has content",
        ),
        # Configured content area exists but JS fills it later.
        (
            page('<header>Site</header><article class="doc"></article>'),
            ["article.doc"],
            True,
            "content area 'article.doc' is empty",
        ),
        # noscript warning on a thin page.
        (
            page("<noscript>You need to enable JavaScript to run this app.</noscript>"),
            [],
            True,
            "noscript says JavaScript is required",
        ),
        # Script-heavy page with little visible text.
        (
            page("<p>Loading…</p><script>" + "x=1;" * 5000 + "</script>"),
            [],
            True,
            "script-heavy page with little text",
        ),
    ],
)
def test_auto_mode_heuristics(
    html: str, selectors: list[str], expected_render: bool, reason_fragment: str
) -> None:
    decision = decide_render(RenderMode.AUTO, html, selectors)
    assert decision.render is expected_render
    assert reason_fragment in decision.reason
    assert "visible_text_chars" in decision.metrics


def test_script_text_is_not_counted_as_visible_text() -> None:
    html = page("<script>" + "var long_identifier = 1;" * 100 + "</script>")
    assert decide_render(RenderMode.AUTO, html, []).metrics["visible_text_chars"] == 0


def test_explicit_modes_override_heuristics() -> None:
    spa = page('<div id="root"></div>')
    assert decide_render(RenderMode.NEVER, spa, []).render is False
    assert decide_render(RenderMode.ALWAYS, page(PROSE), []).render is True
