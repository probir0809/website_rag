"""Parse-quality metrics that need no labelled data.

1. Word fidelity: compare the multiset of words in the page's content area with
   the words in the parsed output.
   - recall    = share of source words that reached the output   (lost content?)
   - precision = share of output words that exist in the source  (leaked junk?)
   Text the parser stores as attributes (callout titles, tab labels, details
   summaries, code filenames) counts as output, since nothing is lost.

2. Structure: headings / code blocks / tables found in the DOM vs. elements
   emitted. Code and tables nested in a callout or a table cell are rendered
   into that callout / table element, so they are excluded from the DOM side.
"""

from __future__ import annotations

import re
from collections import Counter

from pydantic import BaseModel
from selectolax.lexbor import LexborHTMLParser, LexborNode

from ragingest.config.site import ExtractionConfig
from ragingest.models import ElementType, ParsedDocument, RawPage
from ragingest.parse.html_parser import content_area

_WORD = re.compile(r"\w+")
_PER_ELEMENT_KEYS = ("title", "filename")  # one callout title / code caption per element
_PER_RUN_KEYS = ("details", "tab")  # one label shared by a run of consecutive elements
_HEADING_TAGS = "h1, h2, h3, h4, h5, h6"


class PageQuality(BaseModel):
    url: str
    recall: float
    precision: float
    structure: dict[str, tuple[int, int]]  # name → (in DOM, in output); only mismatches


def _words(text: str) -> Counter[str]:
    return Counter(w.lower() for w in _WORD.findall(text))


def _nested(node: LexborNode) -> bool:
    """Inside a callout or table cell (rendered as part of that element)."""
    parent = node.parent
    while parent is not None:
        if parent.tag in {"td", "th"}:
            return True
        if "admonition" in (parent.attributes.get("class") or "").split():
            return True
        parent = parent.parent
    return False


def measure(page: RawPage, doc: ParsedDocument, extraction: ExtractionConfig) -> PageQuality:
    root = content_area(LexborHTMLParser(page.html), extraction)

    alt_text = " ".join(img.attributes.get("alt") or "" for img in root.css("img"))
    source = _words(root.text(separator=" ") + " " + alt_text)  # alt text is kept as IMAGE
    output: Counter[str] = Counter()
    previous: dict[str, object] = {}
    for e in doc.elements:
        output += _words(e.text)
        for key in _PER_ELEMENT_KEYS:
            if key in e.attrs:
                output += _words(str(e.attrs[key]))
        for key in _PER_RUN_KEYS:
            if key in e.attrs and e.attrs[key] != previous.get(key):
                output += _words(str(e.attrs[key]))
        previous = e.attrs
    common = sum((source & output).values())

    dom = {
        "headings": sum(1 for h in root.css(_HEADING_TAGS) if h.text(strip=True)),
        "code": sum(1 for n in root.css("pre") if not _nested(n)),
        "tables": sum(1 for n in root.css("table") if not _nested(n)),
    }
    out = {
        "headings": sum(e.type is ElementType.HEADING for e in doc.elements),
        "code": sum(e.type is ElementType.CODE for e in doc.elements),
        "tables": sum(e.type is ElementType.TABLE for e in doc.elements),
    }
    return PageQuality(
        url=page.url,
        recall=round(common / max(sum(source.values()), 1), 4),
        precision=round(common / max(sum(output.values()), 1), 4),
        structure={k: (dom[k], out[k]) for k in dom if dom[k] != out[k]},
    )
