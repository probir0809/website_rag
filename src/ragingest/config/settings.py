"""Process-wide settings, loaded from environment variables / `.env`.

Secrets are typed as ``SecretStr`` so they never leak into logs, reprs or
Logfire spans. Everything site-specific lives in ``SiteConfig`` instead.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # .env is shared with other tools (Groq, Langfuse, ...)
        case_sensitive=True,
    )

    # --- Environment ---------------------------------------------------------
    environment: Literal["dev", "staging", "prod"] = Field(default="dev", alias="APP_ENV")

    # --- Gemini embeddings ---------------------------------------------------
    gemini_api_key: SecretStr = Field(alias="GEMINI_API_KEY")
    # Optional fallback key, used when the first is invalid or out of daily quota.
    gemini_api_key_2: SecretStr | None = Field(default=None, alias="GEMINI_API_KEY2")
    embedding_model: str = Field(default="gemini-embedding-001", alias="EMBEDDING_MODEL")
    # Matryoshka truncation: 768 keeps quality high and the free Qdrant tier roomy.
    embedding_dim: int = Field(default=768, alias="EMBEDDING_DIM", gt=0)

    # Vision model for layout-aware image captioning (enrich stage).
    caption_model: str = Field(default="gemini-3.5-flash-lite", alias="CAPTION_MODEL")

    # --- Qdrant --------------------------------------------------------------
    qdrant_url: str = Field(alias="QDRANT_CLUSTER_ENDPOINT")
    qdrant_api_key: SecretStr = Field(alias="QDRANT_API_KEY")
    # Readers always go through this alias; physical collections are versioned
    # (``<alias>_v1``, ``<alias>_v2`` ...) to allow zero-downtime re-indexing.
    qdrant_collection_alias: str = Field(default="website_rag", alias="QDRANT_COLLECTION")

    # --- Observability -------------------------------------------------------
    logfire_token: SecretStr | None = Field(default=None, alias="LOGFIRE_TOKEN")
    log_level: Literal["debug", "info", "warn", "error"] = Field(default="info", alias="LOG_LEVEL")

    # --- Local storage -------------------------------------------------------
    data_dir: Path = Field(default=Path("data"), alias="DATA_DIR")
    sites_dir: Path = Field(default=Path("configs/sites"), alias="SITES_DIR")

    @field_validator("qdrant_url")
    @classmethod
    def _strip_trailing_slash(cls, v: str) -> str:
        return v.rstrip("/")

    @property
    def gemini_api_keys(self) -> list[str]:
        """Keys in failover order (GEMINI_API_KEY, then GEMINI_API_KEY2 if set)."""
        keys = [self.gemini_api_key, self.gemini_api_key_2]
        return [k.get_secret_value() for k in keys if k and k.get_secret_value().strip()]

    @property
    def state_db_path(self) -> Path:
        return self.data_dir / "state.sqlite3"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached accessor so settings are parsed once per process."""
    return Settings()  # values come from env / .env
