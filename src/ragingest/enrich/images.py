"""Layout-aware image captioning with Gemini.

An image is captioned *in its place on the page*: the model receives the image
plus its layout context (page title, heading path, text just before and after,
alt text), so the caption explains what the image shows for that section, and
transcribes any text in it (error messages, UI labels, diagram labels) that
exists nowhere else on the page.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import httpx
import logfire
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel

from ragingest.gemini import GeminiKeys, key_unusable
from ragingest.models import CleanDocument, ElementType

PROMPT_VERSION = 1  # bump to invalidate cached captions when the prompt changes
CONTEXT_CHARS = 600
MAX_IMAGE_BYTES = 8 * 1024 * 1024
RETRYABLE_STATUS = frozenset({429, 500, 503, 504})
MAX_ATTEMPTS = 5

PROMPT = """You caption images from a documentation website for a retrieval system.
Use the layout context to explain what the image shows for this specific section,
in 1-3 sentences, so someone searching the docs can find it.
Set decorative=true for logos, badges, icons, avatars or purely decorative images.
Transcribe all readable text in the image into visible_text (empty if none).

{context}"""


class Caption(BaseModel):
    decorative: bool
    caption: str
    visible_text: str


@dataclass(frozen=True, slots=True)
class ImageContext:
    page_title: str
    heading_path: list[str]
    before: str
    after: str
    alt: str

    def render(self) -> str:
        return "\n".join(
            [
                f"Page: {self.page_title}",
                f"Section: {' > '.join(self.heading_path) or '(top of page)'}",
                f"Alt text: {self.alt or '(none)'}",
                f"Text before the image: {self.before or '(none)'}",
                f"Text after the image: {self.after or '(none)'}",
            ]
        )


def image_context(doc: CleanDocument, index: int) -> ImageContext:
    """Nearest non-image text before/after the image, in reading order."""

    def nearest(indices: range) -> str:
        for i in indices:
            e = doc.elements[i]
            if e.type is not ElementType.IMAGE and e.text:
                return " ".join(e.text.split())[:CONTEXT_CHARS]
        return ""

    image = doc.elements[index]
    return ImageContext(
        page_title=doc.title,
        heading_path=image.heading_path,
        before=nearest(range(index - 1, -1, -1)),
        after=nearest(range(index + 1, len(doc.elements))),
        alt=image.text,
    )


class Captioner(Protocol):
    model: str

    async def caption(self, image: bytes, mime_type: str, context: ImageContext) -> Caption: ...


class GeminiCaptioner:
    def __init__(self, api_keys: list[str], model: str, min_interval_s: float = 6.0) -> None:
        self.model = model
        self._keys = GeminiKeys(api_keys, timeout_ms=60_000)
        self._interval = min_interval_s  # free-tier friendly pacing (~10 requests/min)
        self._last = 0.0

    async def caption(self, image: bytes, mime_type: str, context: ImageContext) -> Caption:
        config = genai_types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=Caption,
            temperature=0,
            thinking_config=genai_types.ThinkingConfig(thinking_level="low"),
        )
        contents: list[genai_types.ContentUnion] = [
            genai_types.Part.from_bytes(data=image, mime_type=mime_type),
            PROMPT.format(context=context.render()),
        ]
        for attempt in range(1, MAX_ATTEMPTS + 1):
            await self._pace()
            try:
                resp = await self._keys.client.aio.models.generate_content(
                    model=self.model, contents=contents, config=config
                )
            except genai_errors.APIError as exc:
                if key_unusable(exc):
                    if self._keys.failover():
                        continue
                    raise
                if exc.code not in RETRYABLE_STATUS or attempt == MAX_ATTEMPTS:
                    raise
                delay = min(2.0**attempt * 2, 60.0)
                logfire.warn(
                    "Gemini {code}; retry {attempt} in {delay}s",
                    code=exc.code,
                    attempt=attempt,
                    delay=delay,
                )
                await asyncio.sleep(delay)
                continue
            if not isinstance(resp.parsed, Caption):
                reason = resp.candidates[0].finish_reason if resp.candidates else None
                raise ValueError(f"no caption (finish_reason={reason}): {resp.text!r:.200}")
            return resp.parsed
        raise AssertionError("unreachable")

    async def _pace(self) -> None:
        loop = asyncio.get_running_loop()
        wait = self._last + self._interval - loop.time()
        if wait > 0:
            await asyncio.sleep(wait)
        self._last = loop.time()


class CaptionCache:
    """Caption per (image bytes, layout context, model, prompt version), as JSON files."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def key(self, image: bytes, context: ImageContext, model: str) -> str:
        h = hashlib.sha256()
        for part in (
            image,
            json.dumps(asdict(context)).encode(),
            model.encode(),
            str(PROMPT_VERSION).encode(),
        ):
            h.update(hashlib.sha256(part).digest())
        return h.hexdigest()

    def get(self, key: str) -> Caption | None:
        path = self.root / f"{key}.json"
        return Caption.model_validate_json(path.read_text()) if path.exists() else None

    def put(self, key: str, caption: Caption) -> None:
        (self.root / f"{key}.json").write_text(caption.model_dump_json(indent=2))


async def download_image(client: httpx.AsyncClient, url: str, user_agent: str) -> tuple[bytes, str]:
    resp = await client.get(url, headers={"User-Agent": user_agent}, follow_redirects=True)
    resp.raise_for_status()
    if len(resp.content) > MAX_IMAGE_BYTES:
        raise ValueError(f"image larger than {MAX_IMAGE_BYTES} bytes")
    mime = resp.headers.get("content-type", "").split(";")[0].strip().lower()
    if not mime.startswith("image/"):
        raise ValueError(f"not an image: {mime or 'unknown content type'}")
    return resp.content, mime


async def rasterize_svg(svg: bytes) -> bytes:
    """Gemini doesn't accept SVG: render it to PNG with headless Chromium."""
    from playwright.async_api import async_playwright

    data_url = "data:image/svg+xml;base64," + base64.b64encode(svg).decode()
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        try:
            page = await browser.new_page(viewport={"width": 1600, "height": 1200})
            await page.set_content(
                f'<body style="margin:0;background:white"><img id="i" src="{data_url}"></body>'
            )
            await page.wait_for_function("document.getElementById('i').complete")
            return await page.locator("#i").screenshot(type="png")
        finally:
            await browser.close()
