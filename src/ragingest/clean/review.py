"""Human review files: one markdown file per page, to compare with the live site.

``data/review/<site_id>/<url-path>.md`` shows the live URL, the cleaned content
rendered as markdown, and every block cleaning removed (with the reason), so a
person can check both "was anything important lost?" and "is junk still left?".
"""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlsplit

from ragingest.models import CleanDocument, Element, ElementType

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def review_filename(url: str) -> str:
    """``https://x.com/tutorial/path-params/`` → ``tutorial__path-params.md``."""
    parts = urlsplit(url)
    path = parts.path.strip("/").replace("/", "__") or "index"
    if parts.query:
        path += "__" + parts.query
    return _UNSAFE.sub("-", path)[:150] + ".md"


def _context(e: Element) -> str:
    notes = [f"{k}: {e.attrs[k]}" for k in ("details", "tab", "filename") if k in e.attrs]
    return f"*({'; '.join(notes)})*\n\n" if notes else ""


def render_element(e: Element, *, for_embedding: bool = False) -> str:
    """Markdown for one element. ``for_embedding`` leaves out every URL (links, image src)."""
    if e.type is ElementType.HEADING:
        body = f"{'#' * (e.level or 2)} {e.text}"
    elif e.type is ElementType.CODE:
        body = f"```{e.language or ''}\n{e.text}\n```"
    elif e.type is ElementType.CALLOUT:
        quoted = "\n".join(f"> {line}" if line else ">" for line in e.text.splitlines())
        body = f"> **{e.attrs.get('title', 'Note')}** ({e.attrs.get('kind', 'note')})\n>\n{quoted}"
    elif e.type is ElementType.QUOTE:
        body = f"> {e.text}"
    elif e.type is ElementType.IMAGE and for_embedding:
        body = f"Image: {e.text}"
    elif e.type is ElementType.IMAGE:
        body = f"![{e.text}]({e.attrs.get('src', '')})"
    else:  # paragraph, list, table are already markdown
        body = e.text
    if e.links and not for_embedding:
        body += "\n\n🔗 " + " · ".join(f"[{lnk.text or lnk.url}]({lnk.url})" for lnk in e.links)
    return _context(e) + body


def render_review(doc: CleanDocument, removed: list[tuple[str, Element]]) -> str:
    stats = doc.cleaning_stats
    lines = [
        f"# Review: {doc.title}",
        "",
        f"**Live page:** <{doc.url}>  ",
        f"**Elements:** {stats.get('elements_in', '?')} parsed → "
        f"{stats.get('elements_out', '?')} kept, {len(removed)} removed",
        "",
        "---",
        "",
        "## Cleaned content (what the chatbot will use)",
        "",
    ]
    lines += [render_element(e) + "\n" for e in doc.elements]
    lines += ["---", "", f"## Removed by cleaning ({len(removed)})", ""]
    if not removed:
        lines.append("Nothing removed.")
    for reason, e in removed:
        snippet = " ".join(e.text.split())[:160]
        lines.append(f"- **{reason}** · `{e.type.value}` · {snippet}")
    return "\n".join(lines) + "\n"


def write_reviews(
    review_dir: Path, documents: list[CleanDocument], removed: dict[str, list[tuple[str, Element]]]
) -> int:
    review_dir.mkdir(parents=True, exist_ok=True)
    for old in review_dir.glob("*.md"):  # fully regenerated each run
        old.unlink()
    for doc in documents:
        text = render_review(doc, removed.get(doc.url, []))
        (review_dir / review_filename(doc.url)).write_text(text, encoding="utf-8")
    return len(documents)
