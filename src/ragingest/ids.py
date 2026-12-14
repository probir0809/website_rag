"""Deterministic identifiers and URL canonicalisation.

Every ID is derived from content, never random, so re-running the pipeline is
idempotent: the same page always maps to the same ``doc_id`` and the same chunk
text always maps to the same ``chunk_id``. Re-ingesting never duplicates points.
"""

from __future__ import annotations

import hashlib
import unicodedata
import uuid
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

# Fixed namespace for this project's UUIDv5 ids. Never change it: doing so would
# re-key every point in the vector store.
RAGINGEST_NAMESPACE = uuid.UUID("6f1c2a4e-9b7d-5e3a-8c21-4d0b7e9a1f35")

_TRACKING_PARAMS = frozenset(
    {"gclid", "fbclid", "mc_cid", "mc_eid", "ref", "ref_src", "_ga", "yclid", "msclkid"}
)
_DEFAULT_PORTS = {"http": 80, "https": 443}
_INDEX_FILES = ("index.html", "index.htm", "index.php")


def normalize_url(url: str) -> str:
    """Canonical form of a URL, so one page is never ingested twice.

    - lowercases scheme and host, drops default ports and ``#fragments``
    - removes tracking params (``utm_*``, ``gclid`` ...) and sorts the rest
    - collapses ``/index.html`` to ``/`` and ensures a non-empty path
    """
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    if parts.port and parts.port != _DEFAULT_PORTS.get(scheme):
        host = f"{host}:{parts.port}"

    path = parts.path or "/"
    for index_file in _INDEX_FILES:
        if path.endswith("/" + index_file):
            path = path[: -len(index_file)]
            break

    query = urlencode(
        sorted(
            (k, v)
            for k, v in parse_qsl(parts.query, keep_blank_values=True)
            if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_PARAMS
        )
    )
    return urlunsplit((scheme, host, path, query, ""))


def normalize_text_for_hash(text: str) -> str:
    """Whitespace- and unicode-insensitive form used only for hashing."""
    return " ".join(unicodedata.normalize("NFKC", text).split())


def content_hash(text: str) -> str:
    """Stable SHA-256 of text; insensitive to whitespace-only changes."""
    return hashlib.sha256(normalize_text_for_hash(text).encode("utf-8")).hexdigest()


def bytes_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def doc_id_for(site_id: str, url: str) -> str:
    """One document per (site, canonical URL)."""
    return str(uuid.uuid5(RAGINGEST_NAMESPACE, f"doc|{site_id}|{normalize_url(url)}"))


def chunk_id_for(doc_id: str, chunk_index: int, chunk_text: str) -> str:
    """Qdrant point id: changes iff the chunk's position or content changes."""
    return str(
        uuid.uuid5(RAGINGEST_NAMESPACE, f"chunk|{doc_id}|{chunk_index}|{content_hash(chunk_text)}")
    )
