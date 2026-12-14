"""Cleaning: generic rules for every site + site-specific rules from YAML.

Order:
1. site rules        drop elements whose <details> label matches a configured regex
2. normalise         unicode (NFC), zero-width chars, whitespace; markup in console output
3. empty elements    dropped
4. repeated blocks   identical text in the same container on >= 30% of pages
                     (banners, CTAs, boilerplate boxes)
5. duplicate pages   identical cleaned content, or near-identical (word-shingle Jaccard)

Every removal is counted by reason, so the report shows exactly what each rule did.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ragingest.config.site import CleaningConfig
from ragingest.ids import content_hash
from ragingest.models import CleanDocument, Element, ElementType, ParsedDocument

REPEATED_BLOCK_SHARE = 0.3  # of pages
REPEATED_BLOCK_MIN_PAGES = 3  # so tiny sites don't treat 1-of-2 pages as "repeated"
NEAR_DUPLICATE_JACCARD = 0.9
SHINGLE_WORDS = 5

# Zero-width space, word joiner, BOM. NOT U+200C/U+200D (ZWNJ/ZWJ): those are
# meaningful in emoji sequences and Persian/Indic scripts.
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u2060\ufeff"))
_TAG = re.compile(r"</?[a-zA-Z][^<>]*>")
_SPACES = re.compile(r"[ \t\u00a0]+")


@dataclass
class CleanResult:
    documents: list[CleanDocument] = field(default_factory=list)
    elements_dropped: Counter[str] = field(default_factory=Counter)  # reason → count
    documents_dropped: dict[str, str] = field(default_factory=dict)  # url → reason
    # url → [(reason, element)]: exactly what was removed from each page, for review
    removed: defaultdict[str, list[tuple[str, Element]]] = field(
        default_factory=lambda: defaultdict(list)
    )

    def drop(self, url: str, reason: str, element: Element) -> None:
        self.elements_dropped[reason] += 1
        self.removed[url].append((reason, element))


def normalize_text(text: str, *, code: bool) -> str:
    text = unicodedata.normalize("NFC", text).translate(_ZERO_WIDTH)
    if code:  # keep indentation; only trailing whitespace and blank edges go
        return "\n".join(line.rstrip() for line in text.splitlines()).strip("\n")
    return "\n".join(_SPACES.sub(" ", line).strip() for line in text.splitlines()).strip()


def strip_console_markup(text: str) -> str:
    """Terminal transcripts sometimes embed colour markup as text (<span style=...>).

    Only applied to ``console`` blocks: real code (e.g. Python returning HTML)
    must keep its tags.
    """
    return _TAG.sub("", text)


def _clean_element(element: Element) -> Element:
    is_code = element.type is ElementType.CODE
    text = element.text
    if is_code and element.language == "console":
        text = strip_console_markup(text)
    return element.model_copy(update={"text": normalize_text(text, code=is_code)})


def _block_key(element: Element) -> str:
    """Text + enclosing container: boilerplate repeats in the same box on every page,
    while the same text used for real elsewhere (outside the box) is kept. Images are
    keyed by src too, since many have no alt text."""
    src = element.attrs.get("src", "") if element.type is ElementType.IMAGE else ""
    return content_hash(f"{element.attrs.get('details', '')}\x00{src}\x00{element.text}")


def _shingles(text: str) -> set[int]:
    words = text.lower().split()
    if len(words) < SHINGLE_WORDS:
        return {hash(" ".join(words))}
    return {
        hash(" ".join(words[i : i + SHINGLE_WORDS])) for i in range(len(words) - SHINGLE_WORDS + 1)
    }


def _jaccard(a: set[int], b: set[int]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def clean_documents(docs: list[ParsedDocument], config: CleaningConfig) -> CleanResult:
    result = CleanResult()
    rules = [(r.details, re.compile(r.details)) for r in config.drop_elements]

    # 1-3: per-element rules.
    kept: dict[str, list[Element]] = {}
    for doc in sorted(docs, key=lambda d: d.url):
        elements: list[Element] = []
        for element in doc.elements:
            label = element.attrs.get("details")
            rule = next((p for p, rx in rules if label and rx.search(label)), None)
            if rule:
                result.drop(doc.url, f"site rule: details ~ {rule}", element)
                continue
            cleaned = _clean_element(element)
            if not cleaned.text and cleaned.type is not ElementType.IMAGE:
                result.drop(doc.url, "empty after normalisation", element)
                continue
            element = cleaned
            elements.append(element)
        kept[doc.url] = elements

    # 4: blocks repeated across many pages.
    pages_with: defaultdict[str, set[str]] = defaultdict(set)
    for url, elements in kept.items():
        for element in elements:
            pages_with[_block_key(element)].add(url)
    threshold = max(REPEATED_BLOCK_MIN_PAGES, REPEATED_BLOCK_SHARE * len(kept))
    repeated = {h for h, urls in pages_with.items() if len(urls) >= threshold}
    for url, elements in kept.items():
        for e in elements:
            if _block_key(e) in repeated:
                result.drop(url, "repeated on >=30% of pages", e)
        kept[url] = [e for e in elements if _block_key(e) not in repeated]

    # 5: duplicate / near-duplicate pages (first URL in sort order wins).
    by_url = {d.url: d for d in docs}
    seen_hashes: dict[str, str] = {}
    shingles_of: dict[str, set[int]] = {}
    for url, elements in kept.items():
        if not elements:
            result.documents_dropped[url] = "empty after cleaning"
            continue
        body = "\n\n".join(e.text for e in elements)
        digest = content_hash(body)
        if digest in seen_hashes:
            result.documents_dropped[url] = f"duplicate of {seen_hashes[digest]}"
            continue
        shingles = _shingles(body)
        # O(n²) over pages: fine for hundreds of pages; use MinHash/LSH beyond that.
        twin = next(
            (u for u, s in shingles_of.items() if _jaccard(shingles, s) >= NEAR_DUPLICATE_JACCARD),
            None,
        )
        if twin:
            result.documents_dropped[url] = f"near-duplicate of {twin}"
            continue
        seen_hashes[digest] = url
        shingles_of[url] = shingles

        doc = by_url[url]
        stats = Counter({"elements_in": len(doc.elements), "elements_out": len(elements)})
        result.documents.append(
            CleanDocument(
                **doc.model_dump(exclude={"elements", "schema_version"}),
                elements=elements,
                content_hash=digest,
                cleaning_stats=dict(stats),
            )
        )
    return result
