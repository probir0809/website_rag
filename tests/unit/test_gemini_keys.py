import pytest
from google.genai import errors
from google.genai import types as genai_types

from ragingest.gemini import GeminiKeys, key_unusable

DAILY_QUOTA = {
    "error": {
        "code": 429,
        "message": "Embed content requests per day limit exceeded. Please retry in 20h47m47.66s.",
        "details": [{"retryDelay": "74867s"}],
    }
}
PER_MINUTE = {"error": {"code": 429, "message": "per minute. Please retry in 30.7s."}}
BAD_KEY = {"error": {"code": 400, "message": "API key not valid. Please pass a valid API key."}}


def test_which_errors_mean_switch_key() -> None:
    assert key_unusable(errors.APIError(429, DAILY_QUOTA))
    assert key_unusable(errors.APIError(400, BAD_KEY))
    assert key_unusable(errors.APIError(403, {"error": {"message": "permission denied"}}))
    assert not key_unusable(errors.APIError(429, PER_MINUTE))  # just wait 30 s
    assert not key_unusable(errors.APIError(503, {"error": {"message": "overloaded"}}))


def test_failover_moves_to_next_key_once() -> None:
    keys = GeminiKeys(["k1", "k2"])
    first = keys.client
    assert keys.failover() and keys.client is not first
    assert not keys.failover()  # no third key


def test_empty_keys_are_ignored() -> None:
    assert len(GeminiKeys(["k1", "", "  "])) == 1


def test_embeddings_fail_over_to_second_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from ragingest.index.embedder import GeminiEmbeddings

    emb = GeminiEmbeddings(api_keys=["k1", "k2"], model="m", dim=2)
    calls: list[str] = []

    def exhausted(**_: object) -> None:
        calls.append("k1")
        raise errors.APIError(429, DAILY_QUOTA)

    def works(**_: object) -> genai_types.EmbedContentResponse:
        calls.append("k2")
        return genai_types.EmbedContentResponse(
            embeddings=[genai_types.ContentEmbedding(values=[1.0, 2.0])]
        )

    monkeypatch.setattr(emb._keys._clients[0].models, "embed_content", exhausted)
    monkeypatch.setattr(emb._keys._clients[1].models, "embed_content", works)
    assert emb.documents(["a"]) == [[1.0, 2.0]]
    assert emb.documents(["b"]) == [[1.0, 2.0]]
    assert calls == ["k1", "k2", "k2"]  # stays on the working key


async def test_captioner_fails_over_to_second_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from ragingest.enrich.images import Caption, GeminiCaptioner, ImageContext

    cap = GeminiCaptioner(api_keys=["k1", "k2"], model="m", min_interval_s=0)

    async def bad_key(**_: object) -> None:
        raise errors.APIError(400, BAD_KEY)

    async def works(**_: object) -> genai_types.GenerateContentResponse:
        resp = genai_types.GenerateContentResponse()
        resp.parsed = Caption(decorative=False, caption="a diagram", visible_text="")
        return resp

    monkeypatch.setattr(cap._keys._clients[0].aio.models, "generate_content", bad_key)
    monkeypatch.setattr(cap._keys._clients[1].aio.models, "generate_content", works)
    ctx = ImageContext(page_title="P", heading_path=[], before="", after="", alt="")
    assert (await cap.caption(b"png", "image/png", ctx)).caption == "a diagram"
