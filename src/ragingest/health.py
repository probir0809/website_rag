"""Pre-flight checks for external dependencies.

Fail fast with an actionable message *before* a long crawl, instead of
discovering a bad API key after 300 pages of work.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import logfire
from google import genai
from google.genai import types as genai_types
from qdrant_client import QdrantClient

from ragingest.config.settings import Settings


@dataclass(frozen=True, slots=True)
class CheckResult:
    name: str
    ok: bool
    detail: str
    latency_ms: float


def _timed(name: str, fn: Callable[[], str]) -> CheckResult:
    start = time.perf_counter()
    with logfire.span("health.{name}", name=name) as span:
        try:
            detail = fn()
            ok = True
        except Exception as exc:  # surfaced to the user, not swallowed
            detail = f"{type(exc).__name__}: {exc}"
            ok = False
        latency = (time.perf_counter() - start) * 1000
        span.set_attributes({"ok": ok, "latency_ms": round(latency, 1)})
    return CheckResult(name=name, ok=ok, detail=detail, latency_ms=latency)


def check_qdrant(settings: Settings) -> CheckResult:
    def probe() -> str:
        client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key.get_secret_value(),
            timeout=15,
        )
        names = [c.name for c in client.get_collections().collections]
        aliases = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}
        target = aliases.get(settings.qdrant_collection_alias)
        state = f"alias → {target}" if target else "alias not created yet"
        return f"{len(names)} collection(s); '{settings.qdrant_collection_alias}' {state}"

    return _timed("qdrant", probe)


def check_gemini(settings: Settings, key_index: int) -> CheckResult:
    def probe() -> str:
        client = genai.Client(api_key=settings.gemini_api_keys[key_index])
        resp = client.models.embed_content(
            model=settings.embedding_model,
            contents="health check",
            config=genai_types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=settings.embedding_dim,
            ),
        )
        dim = len(resp.embeddings[0].values or []) if resp.embeddings else 0
        if dim != settings.embedding_dim:
            raise ValueError(f"expected {settings.embedding_dim}-dim vector, got {dim}")
        return f"{settings.embedding_model} → {dim}-dim"

    return _timed(f"gemini key {key_index + 1}", probe)


def check_logfire(settings: Settings) -> CheckResult:
    def probe() -> str:
        if not settings.logfire_token:
            raise ValueError("LOGFIRE_TOKEN not set (logs go to console only)")
        return "token present; traces are exported"

    return _timed("logfire", probe)


def run_all(settings: Settings) -> list[CheckResult]:
    with logfire.span("health.run_all"):
        gemini = [check_gemini(settings, i) for i in range(len(settings.gemini_api_keys))]
        return [check_qdrant(settings), *gemini, check_logfire(settings)]
