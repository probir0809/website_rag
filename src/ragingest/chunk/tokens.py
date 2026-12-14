"""Token counting for chunk budgets.

gemini-embedding-001 has no published local tokenizer. The Gemma3 vocabulary
used by Gemini 2.x (``google.genai.local_tokenizer``) matched the API's
``count_tokens`` for the embedding model within ~2.5% on this project's prose,
code and tables (characters/4 was off by up to 23%). It runs offline after a
one-time download of the vocabulary file, so counting 10k elements is free.
"""

from __future__ import annotations

import warnings
from typing import Protocol

from google.genai.local_tokenizer import LocalTokenizer


class Tokenizer(Protocol):
    def count(self, text: str) -> int: ...


class GemmaTokenizer:
    def __init__(self) -> None:
        # emitted on first use; we pinned and measured this tokenizer ourselves
        warnings.filterwarnings(
            "ignore", message=r".*local tokenizer implementation is experimental"
        )
        self._tok = LocalTokenizer(model_name="gemini-2.5-flash")

    def count(self, text: str) -> int:
        return self._tok.count_tokens(text).total_tokens or 0
