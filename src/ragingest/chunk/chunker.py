"""Structure-first chunking of an enriched page.

1. Elements over the hard cap (huge tables / code listings) are split by lines;
   table pieces repeat the header row so each piece is still a valid table.
2. The page is cut into sections at headings.
3. Long sections are packed into units at element boundaries (never inside a
   paragraph, code block or table).
4. Neighbouring small units are merged, so chunks approach the target size.

Steps 3 and 4 share one greedy rule: fill up to ``target`` tokens, but never
end a chunk on a "lead-in" (a heading or a sentence ending in ``:``), which
instead travels with what it introduces, up to the ``hard`` cap.

Each chunk carries two texts: ``text`` (markdown with links, for the LLM) and
``embed_text`` (heading-path header + content without URLs, for embedding).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ragingest.chunk.tokens import Tokenizer
from ragingest.clean.review import render_element
from ragingest.ids import chunk_id_for, content_hash
from ragingest.models import Chunk, CleanDocument, Element, ElementType

CHUNKER_VERSION = "structure/1"
TARGET_TOKENS = 500
HARD_TOKENS = 800

_TABLE_RULE = re.compile(r"^\|?\s*:?-{3,}")


@dataclass
class _Unit:
    elements: list[Element]
    tokens: int
    heading_path: list[str]
    anchor: str | None


def _is_lead_in(e: Element) -> bool:
    return e.type is ElementType.HEADING or e.text.rstrip().endswith(":")


def _greedy[X](
    items: Sequence[X],
    size: Callable[[X], int],
    lead: Callable[[X], bool],
    target: int,
    hard: int,
) -> list[list[X]]:
    groups: list[list[X]] = []
    cur: list[X] = []
    for item in items:
        total = sum(map(size, cur)) + size(item)
        only_leads = bool(cur) and all(map(lead, cur))
        if cur and total > target and not (only_leads and total <= hard):
            carry: list[X] = []
            while len(cur) > 1 and lead(cur[-1]):  # don't end on a lead-in
                carry.insert(0, cur.pop())
            groups.append(cur)
            cur = carry
            if cur and sum(map(size, cur)) + size(item) > hard:
                groups.append(cur)
                cur = []
        cur.append(item)
    if cur:
        groups.append(cur)
    return groups


def _split_oversize(e: Element, tokenizer: Tokenizer, target: int) -> list[Element]:
    """Split one element into pieces of about ``target`` tokens, by lines."""
    lines = e.text.splitlines()
    header: list[str] = []
    if e.type is ElementType.TABLE and len(lines) > 2 and _TABLE_RULE.match(lines[1]):
        header, lines = lines[:2], lines[2:]
    # fences / header rows only; each piece keeps just its own links, counted afterwards
    bare = e.model_copy(update={"text": "\n".join(header), "links": []})
    overhead = tokenizer.count(render_element(bare))
    budget = target - overhead
    groups: list[list[str]] = []
    pending: list[str] = []
    for line in lines:
        if tokenizer.count(line) <= budget:
            pending.append(line)
            continue
        # one line over budget (e.g. a base64 literal) becomes its own pieces
        groups += _greedy(pending, tokenizer.count, lambda _: False, budget, budget)
        groups += [[part] for part in _halves(line, tokenizer, budget)]
        pending = []
    groups += _greedy(pending, tokenizer.count, lambda _: False, budget, budget)
    pieces = []
    for group in groups:
        text = "\n".join(header + group)
        links = [lnk for lnk in e.links if lnk.text and lnk.text in text]
        pieces.append(e.model_copy(update={"text": text, "links": links}))
    return pieces


def _halves(line: str, tokenizer: Tokenizer, budget: int) -> list[str]:
    if tokenizer.count(line) <= budget or len(line) < 2:
        return [line]
    mid = len(line) // 2
    return _halves(line[:mid], tokenizer, budget) + _halves(line[mid:], tokenizer, budget)


def _sections(elements: list[tuple[Element, int]]) -> list[list[tuple[Element, int]]]:
    sections: list[list[tuple[Element, int]]] = []
    for pair in elements:
        if not sections or pair[0].type is ElementType.HEADING:
            sections.append([])
        sections[-1].append(pair)
    return sections


def _common_prefix(paths: list[list[str]]) -> list[str]:
    prefix = paths[0]
    for p in paths[1:]:
        n = 0
        while n < min(len(prefix), len(p)) and prefix[n] == p[n]:
            n += 1
        prefix = prefix[:n]
    return prefix


def chunk_document(
    doc: CleanDocument,
    tokenizer: Tokenizer,
    *,
    target: int = TARGET_TOKENS,
    hard: int = HARD_TOKENS,
) -> list[Chunk]:
    def size(e: Element) -> int:
        return tokenizer.count(render_element(e))

    sized: list[tuple[Element, int]] = []
    for e in doc.elements:
        n = size(e)
        sized += (
            [(e, n)] if n <= hard else [(p, size(p)) for p in _split_oversize(e, tokenizer, target)]
        )

    units: list[_Unit] = []
    for section in _sections(sized):
        first = section[0][0]
        for group in _greedy(section, lambda p: p[1], lambda p: _is_lead_in(p[0]), target, hard):
            units.append(
                _Unit(
                    elements=[e for e, _ in group],
                    tokens=sum(n for _, n in group),
                    heading_path=first.heading_path,
                    anchor=first.attrs.get("anchor"),
                )
            )

    def unit_is_lead(u: _Unit) -> bool:
        return all(map(_is_lead_in, u.elements))

    groups = _greedy(units, lambda u: u.tokens, unit_is_lead, target, hard)
    return [_make_chunk(doc, i, group, tokenizer) for i, group in enumerate(groups)]


def _make_chunk(doc: CleanDocument, index: int, units: list[_Unit], tokenizer: Tokenizer) -> Chunk:
    elements = [e for u in units for e in u.elements]
    path = _common_prefix([u.heading_path for u in units])
    text = "\n\n".join(render_element(e) for e in elements)
    header = " > ".join(path) or doc.title
    embed_text = (
        header + "\n\n" + "\n\n".join(render_element(e, for_embedding=True) for e in elements)
    )
    return Chunk(
        chunk_id=chunk_id_for(doc.doc_id, index, text),
        doc_id=doc.doc_id,
        site_id=doc.site_id,
        url=doc.url,
        title=doc.title,
        chunk_index=index,
        heading_path=path,
        text=text,
        embed_text=embed_text,
        element_types=list(dict.fromkeys(e.type for e in elements)),
        token_count=tokenizer.count(embed_text),
        content_hash=content_hash(embed_text + "\x00" + text),
        anchor=units[0].anchor,
    )
