from pathlib import Path

import pytest

from ragingest.index.embedder import EmbeddingCache, PacedEmbedder


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


class FakeApi:
    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def __call__(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(texts)
        return [[float(len(t)), 1.0] for t in texts]


def words(n: int) -> str:
    return " ".join(["w"] * n)


def make(tmp_path: Path, api: FakeApi, clock: FakeClock, **kw: int) -> PacedEmbedder:
    return PacedEmbedder(
        send=api,
        count=lambda t: len(t.split()),
        cache=EmbeddingCache(tmp_path, namespace="fake-2"),
        clock=clock.time,
        sleep=clock.sleep,
        **kw,
    )


def test_batches_respect_text_and_token_limits(tmp_path: Path) -> None:
    api, clock = FakeApi(), FakeClock()
    emb = make(tmp_path, api, clock, max_batch=3, tokens_per_minute=1000)
    texts = [words(10 + i) for i in range(7)]
    vectors = emb.embed(texts)
    assert [len(b) for b in api.batches] == [3, 3, 1]
    assert vectors == [[float(len(t)), 1.0] for t in texts]  # order preserved


def test_paces_to_stay_under_tokens_per_minute(tmp_path: Path) -> None:
    api, clock = FakeApi(), FakeClock()
    emb = make(tmp_path, api, clock, max_batch=1, tokens_per_minute=100)
    emb.embed([f"{words(60)} {i}" for i in range(3)])  # distinct texts, 61 tokens each
    assert len(api.batches) == 3
    assert clock.slept and sum(clock.slept) >= 120  # 183 tokens at 100/min ≥ 2 windows


def test_cache_means_unchanged_texts_are_never_resent(tmp_path: Path) -> None:
    api, clock = FakeApi(), FakeClock()
    first = make(tmp_path, api, clock).embed(["a b", "c d"])
    api2 = FakeApi()
    again = make(tmp_path, api2, clock).embed(["a b", "c d", "new text"])
    assert api2.batches == [["new text"]]
    assert again[:2] == first


def test_duplicate_texts_are_sent_once(tmp_path: Path) -> None:
    api, clock = FakeApi(), FakeClock()
    out = make(tmp_path, api, clock).embed(["same", "same", "other"])
    assert sorted(t for b in api.batches for t in b) == ["other", "same"]
    assert out[0] == out[1]


def test_text_over_the_per_minute_budget_is_rejected(tmp_path: Path) -> None:
    api, clock = FakeApi(), FakeClock()
    with pytest.raises(ValueError, match="tokens"):
        make(tmp_path, api, clock, tokens_per_minute=10).embed([words(50)])


def test_server_retry_delay_is_honoured() -> None:
    from google.genai import errors

    from ragingest.gemini import retry_delay

    body = {
        "error": {
            "code": 429,
            "message": "Quota exceeded ... Please retry in 30.786171167s.",
            "status": "RESOURCE_EXHAUSTED",
            "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "30s"}],
        }
    }
    assert retry_delay(errors.APIError(429, body)) == pytest.approx(30.786171167)
    assert retry_delay(errors.APIError(503, {"error": {"message": "overloaded"}})) is None


def test_daily_quota_fails_fast_instead_of_sleeping_for_hours(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.genai import errors

    from ragingest.index.embedder import GeminiEmbeddings, QuotaExhaustedError

    body = {
        "error": {
            "code": 429,
            "message": "Embed content requests per day limit exceeded on Free Tier."
            " Please retry in 20h47m47.66s.",
            "details": [{"retryDelay": "74867s"}],
        }
    }

    def exhausted(**_: object) -> None:
        raise errors.APIError(429, body)

    slept: list[float] = []
    monkeypatch.setattr("ragingest.index.embedder.time.sleep", slept.append)
    emb = GeminiEmbeddings(api_keys=["k"], model="m", dim=2)
    monkeypatch.setattr(emb._keys.client.models, "embed_content", exhausted)
    with pytest.raises(QuotaExhaustedError, match="per day"):
        emb.documents(["a"])
    assert slept == []
