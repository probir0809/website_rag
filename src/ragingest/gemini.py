"""Gemini clients for one or more API keys, with failover to the next key.

A key is switched only when it cannot be used now: invalid / revoked
(400 "API key", 401, 403) or a quota whose suggested wait is longer than
``MAX_RETRY_WAIT_S`` (a daily limit). Short waits (per-minute quota, 5xx) are
retried on the same key by the caller.
"""

from __future__ import annotations

import re

import logfire
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

MAX_RETRY_WAIT_S = 120  # longer waits mean a daily quota: switch key or stop


def retry_delay(exc: genai_errors.APIError) -> float | None:
    """The server's suggested wait ("retry in 30.7s" / "retryDelay": "30s"), if any."""
    match = re.search(r"retry in ([\d.]+)s", str(exc)) or re.search(
        r"'retryDelay': '([\d.]+)s'", str(exc.details)
    )
    return float(match.group(1)) if match else None


def key_unusable(exc: genai_errors.APIError) -> bool:
    if exc.code in {401, 403} or (exc.code == 400 and "API key" in str(exc)):
        return True
    return exc.code == 429 and (retry_delay(exc) or 0) > MAX_RETRY_WAIT_S


class GeminiKeys:
    def __init__(self, api_keys: list[str], timeout_ms: int = 120_000) -> None:
        options = genai_types.HttpOptions(timeout=timeout_ms)
        self._clients = [
            genai.Client(api_key=k.strip(), http_options=options) for k in api_keys if k.strip()
        ]
        if not self._clients:
            raise ValueError("no Gemini API key configured (GEMINI_API_KEY)")
        self._current = 0

    def __len__(self) -> int:
        return len(self._clients)

    @property
    def client(self) -> genai.Client:
        return self._clients[self._current]

    def failover(self) -> bool:
        """Move to the next key; False if there is none left."""
        if self._current + 1 >= len(self._clients):
            return False
        self._current += 1
        logfire.warn(
            "Gemini key {n} unusable; switching to key {m}", n=self._current, m=self._current + 1
        )
        return True
