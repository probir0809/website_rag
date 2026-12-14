"""Replace IMAGE elements' text with layout-aware captions (clean → enriched)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import logfire

from ragingest.enrich.images import (
    Caption,
    CaptionCache,
    Captioner,
    image_context,
)
from ragingest.models import CleanDocument, Element, ElementType

Fetch = Callable[[str], Awaitable[tuple[bytes, str]]]  # url → (bytes, mime type)
Rasterize = Callable[[bytes], Awaitable[bytes]]  # svg → png


@dataclass
class ImageRecord:
    """One image's outcome, for the review file and the report."""

    page_url: str
    section: str
    src: str
    status: str  # captioned | cached | decorative | external | failed
    context: str = ""
    caption: str = ""
    visible_text: str = ""
    error: str = ""


@dataclass
class EnrichResult:
    documents: list[CleanDocument] = field(default_factory=list)
    records: list[ImageRecord] = field(default_factory=list)
    status_counts: Counter[str] = field(default_factory=Counter)


def caption_text(caption: Caption) -> str:
    text = caption.caption.strip()
    if caption.visible_text.strip():
        text += f"\n\nVisible text: {caption.visible_text.strip()}"
    return text


async def enrich_documents(
    docs: list[CleanDocument],
    *,
    captioner: Captioner,
    cache: CaptionCache,
    fetch: Fetch,
    rasterize: Rasterize,
    in_scope: Callable[[str], bool],
) -> EnrichResult:
    result = EnrichResult()
    for doc in docs:
        elements: list[Element] = []
        for i, element in enumerate(doc.elements):
            if element.type is not ElementType.IMAGE:
                elements.append(element)
                continue
            new, record = await _enrich_image(doc, i, captioner, cache, fetch, rasterize, in_scope)
            result.records.append(record)
            result.status_counts[record.status] += 1
            if new is not None:
                elements.append(new)
        result.documents.append(doc.model_copy(update={"elements": elements}))
    return result


async def _enrich_image(
    doc: CleanDocument,
    index: int,
    captioner: Captioner,
    cache: CaptionCache,
    fetch: Fetch,
    rasterize: Rasterize,
    in_scope: Callable[[str], bool],
) -> tuple[Element | None, ImageRecord]:
    element = doc.elements[index]
    src = str(element.attrs.get("src", ""))
    context = image_context(doc, index)
    record = ImageRecord(
        page_url=doc.url,
        section=" > ".join(element.heading_path),
        src=src,
        status="",
        context=context.render(),
    )
    keep_alt = element if element.text else None  # fallback when no caption is possible

    if not in_scope(src):  # never download from third-party hosts
        record.status = "external"
        return keep_alt, record

    with logfire.span("caption {src}", src=src, page=doc.url) as span:
        try:
            image, mime = await fetch(src)
            if mime == "image/svg+xml":
                image, mime = await rasterize(image), "image/png"
            key = cache.key(image, context, captioner.model)
            caption = cache.get(key)
            record.status = "cached" if caption else "captioned"
            if caption is None:
                caption = await captioner.caption(image, mime, context)
                cache.put(key, caption)
        except Exception as exc:  # one image must never stop the stage
            record.status, record.error = "failed", f"{type(exc).__name__}: {exc}"
            span.set_attribute("error", record.error)
            return keep_alt, record
        span.set_attributes({"status": record.status, "decorative": caption.decorative})

    record.caption, record.visible_text = caption.caption, caption.visible_text
    if caption.decorative:
        record.status = "decorative"
        return None, record
    attrs = {**element.attrs, "caption_source": f"gemini/{captioner.model}"}
    if element.text:
        attrs["alt"] = element.text
    return element.model_copy(update={"text": caption_text(caption), "attrs": attrs}), record
