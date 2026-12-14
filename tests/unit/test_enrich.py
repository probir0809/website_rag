from pathlib import Path

from ragingest.enrich.enricher import enrich_documents
from ragingest.enrich.images import Caption, CaptionCache, ImageContext, image_context
from ragingest.models import CleanDocument, Element, ElementType

P, IMG = ElementType.PARAGRAPH, ElementType.IMAGE
SITE = "https://ex.com/"


class FakeCaptioner:
    model = "fake-vision"

    def __init__(self, decorative: set[str] | None = None) -> None:
        self.calls: list[tuple[bytes, str, ImageContext]] = []
        self.decorative = decorative or set()

    async def caption(self, image: bytes, mime_type: str, context: ImageContext) -> Caption:
        self.calls.append((image, mime_type, context))
        name = image.decode()
        return Caption(
            decorative=name in self.decorative,
            caption=f"caption of {name}",
            visible_text="Failed to load API definition" if name == "shot" else "",
        )


async def fetch(url: str) -> tuple[bytes, str]:
    name = url.rsplit("/", 1)[1]
    if name == "broken.png":
        raise OSError("connection reset")
    if name.endswith(".svg"):
        return b"<svg/>", "image/svg+xml"
    return name.removesuffix(".png").encode(), "image/png"


async def rasterize(svg: bytes) -> bytes:
    return b"rasterized"


def doc(*elements: Element) -> CleanDocument:
    return CleanDocument(
        doc_id="d",
        site_id="s",
        url=SITE + "proxy/",
        title="Behind a Proxy",
        elements=list(elements),
        html_hash="h",
        parser="t",
        content_hash="c",
    )


def img(name: str, alt: str = "", src: str | None = None) -> Element:
    return Element(
        type=IMG,
        text=alt,
        heading_path=["Behind a Proxy", "Stripped prefix"],
        attrs={"src": src or f"{SITE}img/{name}"},
    )


async def run(docs: list[CleanDocument], tmp_path: Path, captioner: FakeCaptioner):  # type: ignore[no-untyped-def]
    return await enrich_documents(
        docs,
        captioner=captioner,
        cache=CaptionCache(tmp_path),
        fetch=fetch,
        rasterize=rasterize,
        in_scope=lambda u: u.startswith(SITE),
    )


def test_image_context_uses_surrounding_layout() -> None:
    d = doc(
        Element(type=P, text="Open the docs UI; it will fail."),
        img("shot.png"),
        Element(type=P, text="Fix it with root_path."),
    )
    ctx = image_context(d, 1)
    assert ctx.heading_path == ["Behind a Proxy", "Stripped prefix"]
    assert (ctx.before, ctx.after) == ("Open the docs UI; it will fail.", "Fix it with root_path.")
    assert "Section: Behind a Proxy > Stripped prefix" in ctx.render()


async def test_caption_replaces_text_and_is_marked_generated(tmp_path: Path) -> None:
    cap = FakeCaptioner()
    result = await run(
        [doc(Element(type=P, text="before"), img("shot.png", alt="Swagger"))], tmp_path, cap
    )
    image = result.documents[0].elements[1]
    assert image.text == "caption of shot\n\nVisible text: Failed to load API definition"
    assert image.attrs["caption_source"] == "gemini/fake-vision"
    assert image.attrs["alt"] == "Swagger"
    assert cap.calls[0][2].before == "before"  # layout context was sent to the model


async def test_cache_prevents_second_call(tmp_path: Path) -> None:
    d = doc(img("shot.png"))
    first, second = FakeCaptioner(), FakeCaptioner()
    await run([d], tmp_path, first)
    result = await run([d], tmp_path, second)
    assert len(first.calls) == 1 and second.calls == []
    assert result.status_counts == {"cached": 1}


async def test_decorative_dropped_external_kept_with_alt_failures_fall_back(tmp_path: Path) -> None:
    d = doc(
        img("logo.png"),
        img("badge.svg", alt="coverage 100%", src="https://shields.io/badge.svg"),
        img("broken.png", alt="diagram of flow"),
        img("broken.png"),
    )
    cap = FakeCaptioner(decorative={"logo"})
    result = await run([d], tmp_path, cap)
    assert [e.text for e in result.documents[0].elements] == ["coverage 100%", "diagram of flow"]
    assert result.status_counts == {"decorative": 1, "external": 1, "failed": 2}
    assert all("shields.io" not in c[2].render() for c in cap.calls)  # external never fetched
    failed = [r for r in result.records if r.status == "failed"]
    assert failed[0].error == "OSError: connection reset"


async def test_svg_rasterized_before_captioning(tmp_path: Path) -> None:
    cap = FakeCaptioner()
    await run([doc(img("https.drawio.svg"))], tmp_path, cap)
    assert cap.calls[0][:2] == (b"rasterized", "image/png")
