"""Decide whether a statically fetched page needs JavaScript rendering.

"Contains <script>" is NOT the test: almost every page ships analytics, theme
toggles or search widgets, yet serves its content in the HTML. Rendering those
would cost ~1-3 s and hundreds of MB per page for identical text.

The real question is whether the *content* depends on JS. We measure the
static HTML and render only when a concrete signal says the content is missing.
Every decision carries a human-readable reason and the raw metrics, which are
stored with the page and sent to Logfire, so the choice is auditable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from selectolax.lexbor import LexborHTMLParser

from ragingest.config.site import RenderMode

# Containers that client-side frameworks mount into.
SPA_ROOT_SELECTORS = (
    "#root",
    "#app",
    "#__next",
    "#__nuxt",
    "#___gatsby",
    "#svelte",
    "[ng-version]",
    "[data-reactroot]",
)
_NOSCRIPT_JS_REQUIRED = re.compile(
    r"(enable|requires?|need|turn on)\s+javascript|javascript\s+(is\s+)?(required|disabled)",
    re.IGNORECASE,
)
_NON_VISIBLE_TAGS = ["script", "style", "noscript", "template", "svg"]

# Thresholds (characters of visible text). Deliberately conservative: a false
# "render" only costs time, a false "static" loses content.
MIN_PAGE_TEXT = 500  # a real content page has at least this much text
MIN_CONTAINER_TEXT = 200  # an SPA root / content area with less is a stub
SCRIPT_HEAVY_RATIO = 0.5  # inline script bytes / html bytes


@dataclass(frozen=True, slots=True)
class RenderDecision:
    render: bool
    reason: str
    metrics: dict[str, float | int | str] = field(default_factory=dict)


def _visible_text_len(tree: LexborHTMLParser, selector: str | None = None) -> int | None:
    node = tree.css_first(selector) if selector else tree.body
    if node is None:
        return None
    return len(node.text(separator=" ", strip=True))


def visible_text_chars(html: str) -> int:
    """Length of human-visible text in ``html`` (scripts, styles etc. excluded)."""
    tree = LexborHTMLParser(html)
    tree.strip_tags(_NON_VISIBLE_TAGS)
    return _visible_text_len(tree) or 0


def analyze_html(html: str, content_selectors: list[str]) -> RenderDecision:
    """Apply the heuristics to static HTML (``RenderMode.AUTO``)."""
    raw = LexborHTMLParser(html)
    script_bytes = sum(len(s.text() or "") for s in raw.css("script"))
    noscript_text = " ".join(n.text(strip=True) for n in raw.css("noscript"))

    tree = LexborHTMLParser(html)
    tree.strip_tags(_NON_VISIBLE_TAGS)
    page_text = _visible_text_len(tree) or 0
    script_ratio = script_bytes / max(len(html), 1)

    metrics: dict[str, float | int | str] = {
        "html_bytes": len(html),
        "visible_text_chars": page_text,
        "script_ratio": round(script_ratio, 3),
    }

    # 1. Configured content area exists but is (nearly) empty → filled in by JS.
    for selector in content_selectors:
        content_len = _visible_text_len(tree, selector)
        if content_len is not None:
            metrics["content_selector"] = selector
            metrics["content_text_chars"] = content_len
            if content_len < MIN_CONTAINER_TEXT:
                return RenderDecision(True, f"content area '{selector}' is empty", metrics)
            break

    # 2. Framework mount point with no server-rendered content.
    for selector in SPA_ROOT_SELECTORS:
        root_len = _visible_text_len(tree, selector)
        if root_len is not None and root_len < MIN_CONTAINER_TEXT and page_text < MIN_PAGE_TEXT:
            metrics["spa_root"] = selector
            return RenderDecision(True, f"empty SPA mount point '{selector}'", metrics)

    # 3. Explicit "please enable JavaScript" and little else on the page.
    if _NOSCRIPT_JS_REQUIRED.search(noscript_text) and page_text < MIN_PAGE_TEXT:
        return RenderDecision(True, "noscript says JavaScript is required", metrics)

    # 4. Mostly script, almost no text.
    if script_ratio > SCRIPT_HEAVY_RATIO and page_text < MIN_PAGE_TEXT:
        return RenderDecision(True, "script-heavy page with little text", metrics)

    # 5. Nothing matched the content selectors and the page is nearly empty.
    if "content_selector" not in metrics and page_text < MIN_PAGE_TEXT:
        return RenderDecision(True, "no content area found and page text is thin", metrics)

    return RenderDecision(False, "static HTML has content", metrics)


def decide_render(mode: RenderMode, html: str, content_selectors: list[str]) -> RenderDecision:
    if mode is RenderMode.NEVER:
        return RenderDecision(False, "render: never (site config)")
    if mode is RenderMode.ALWAYS:
        return RenderDecision(True, "render: always (site config)")
    return analyze_html(html, content_selectors)
