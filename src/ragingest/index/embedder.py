"""Gemini embeddings under the free-tier quota, with a resumable local cache.

Measured free-tier limits for gemini-embedding-001: 30,000 tokens per minute,
at most 100 texts per request, and 1,000 texts per day (each text in a batch
counts as one request). A full index of the FastAPI docs is ~1,000 chunks and
~370k tokens (~13 min), so every vector is cached on disk: a crash, a quota
stop or a re-run resumes without spending quota again, and unchanged chunks
are never re-embedded.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

import logfire
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from ragingest.gemini import GeminiKeys, key_unusable, retry_delay

Vector = list[float]

MAX_BATCH = 100  # API limit per batchEmbedContents request
FREE_TIER_TPM = 30_000
RETRYABLE_STATUS = {429, 500, 503, 504}
MAX_ATTEMPTS = 6


class QuotaExhaustedError(RuntimeError):
    pass


class EmbeddingCache:
    """One JSON file per vector, keyed by text hash inside a model/dim/task namespace."""

    def __init__(self, root: Path, namespace: str) -> None:
        self.dir = root / namespace
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, text: str) -> Path:
        return self.dir / f"{hashlib.sha256(text.encode()).hexdigest()}.json"

    def get(self, text: str) -> Vector | None:
        path = self._path(text)
        return json.loads(path.read_text()) if path.exists() else None

    def put(self, text: str, vector: Vector) -> None:
        path = self._path(text)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(vector))
        tmp.replace(path)


class PacedEmbedder:
    """Batches texts and paces requests to stay under a tokens-per-minute quota."""

    def __init__(
        self,
        send: Callable[[list[str]], list[Vector]],
        count: Callable[[str], int],
        cache: EmbeddingCache,
        *,
        max_batch: int = MAX_BATCH,
        tokens_per_minute: int = int(FREE_TIER_TPM * 0.9),  # margin: local counts are ±2.5%
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._send, self._count, self.cache = send, count, cache
        self._max_batch, self._tpm = max_batch, tokens_per_minute
        self._clock, self._sleep = clock, sleep
        self._window: list[tuple[float, int]] = []  # (sent at, tokens) in the last minute
        self.cached = self.sent = self.tokens_sent = 0

    def embed(self, texts: list[str]) -> list[Vector]:
        found: dict[str, Vector] = {}
        missing: list[str] = []
        for text in dict.fromkeys(texts):  # each distinct text once
            vector = self.cache.get(text)
            if vector is None:
                missing.append(text)
            else:
                found[text] = vector
        self.cached += len(found)

        for batch, tokens in self._batches(missing):
            self._wait_for_budget(tokens)
            vectors = self._send(batch)
            self._window.append((self._clock(), tokens))
            for text, vector in zip(batch, vectors, strict=True):
                self.cache.put(text, vector)
                found[text] = vector
            self.sent += len(batch)
            self.tokens_sent += tokens
            logfire.info("embedded {n} texts ({tokens} tokens)", n=len(batch), tokens=tokens)
        return [found[t] for t in texts]

    def _batches(self, texts: list[str]) -> list[tuple[list[str], int]]:
        batches: list[tuple[list[str], int]] = []
        cur: list[str] = []
        cur_tokens = 0
        for text in texts:
            n = self._count(text)
            if n > self._tpm:
                raise ValueError(f"text of {n} tokens exceeds the {self._tpm} tokens/minute budget")
            if cur and (len(cur) == self._max_batch or cur_tokens + n > self._tpm):
                batches.append((cur, cur_tokens))
                cur, cur_tokens = [], 0
            cur.append(text)
            cur_tokens += n
        if cur:
            batches.append((cur, cur_tokens))
        return batches

    def _wait_for_budget(self, tokens: int) -> None:
        while True:
            now = self._clock()
            self._window = [(t, n) for t, n in self._window if now - t < 60]
            if sum(n for _, n in self._window) + tokens <= self._tpm:
                return
            self._sleep(max(self._window[0][0] + 60 - now, 0.1))


class GeminiEmbeddings:
    def __init__(self, api_keys: list[str], model: str, dim: int) -> None:
        self.model, self.dim = model, dim
        self._keys = GeminiKeys(api_keys)

    def _embed(self, texts: list[str], task: str) -> list[Vector]:
        config = genai_types.EmbedContentConfig(task_type=task, output_dimensionality=self.dim)
        contents: list[genai_types.ContentUnion] = list(texts)
        attempt = 0
        while True:
            attempt += 1
            try:
                resp = self._keys.client.models.embed_content(
                    model=self.model, contents=contents, config=config
                )
            except genai_errors.APIError as exc:
                if key_unusable(exc):
                    if self._keys.failover():
                        attempt = 0
                        continue
                    raise QuotaExhaustedError(
                        f"no usable Gemini key: {exc.message}. "
                        "Embeddings so far are cached; re-run later."
                    ) from exc
                if exc.code not in RETRYABLE_STATUS or attempt == MAX_ATTEMPTS:
                    raise
                delay = retry_delay(exc) or min(2.0**attempt * 2, 60.0)
                logfire.warn("Gemini embed {code}; retry in {delay}s", code=exc.code, delay=delay)
                time.sleep(delay + 1)
                continue
            vectors = [list(e.values or []) for e in resp.embeddings or []]
            if len(vectors) != len(texts) or any(len(v) != self.dim for v in vectors):
                raise ValueError(f"expected {len(texts)} vectors of {self.dim} dims")
            return vectors

    def documents(self, texts: list[str]) -> list[Vector]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def query(self, text: str) -> Vector:
        return self._embed([text], "RETRIEVAL_QUERY")[0]
