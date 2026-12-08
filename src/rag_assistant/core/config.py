"""Application settings, read from environment variables prefixed with ``RAG_``."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

FAKE_MIN_SIMILARITY = 0.2


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    environment: Literal["development", "test", "production"] = "development"

    # --- storage -----------------------------------------------------------------
    database_url: str
    data_dir: Path = Path("./data")

    # --- language models -----------------------------------------------------------
    llm_provider: Literal["ollama", "fake"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "llama3.2:3b"
    embedding_model: str = "nomic-embed-text"
    embedding_dim: int = Field(default=768, ge=8, le=8192)
    llm_timeout_seconds: float = Field(default=120.0, gt=0, le=600)
    llm_temperature: float = Field(default=0.1, ge=0, le=2)

    # --- retrieval -----------------------------------------------------------------
    chunk_size: int = Field(default=1000, ge=200, le=4000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    # Calibrated for nomic-embed-text (docs/architecture.md). The lexical "fake" embedder
    # scores lower, so it gets FAKE_MIN_SIMILARITY unless a value is set explicitly.
    min_similarity: float = Field(default=0.5, ge=0, le=1)
    history_turns: int = Field(default=3, ge=0, le=20)

    # --- limits & API ----------------------------------------------------------------
    max_upload_mb: int = Field(default=20, ge=1, le=200)
    max_pages: int = Field(default=500, ge=1, le=5000)
    api_key: SecretStr | None = None
    cors_origins: list[str] = Field(default_factory=list)
    log_level: str = "INFO"
    log_json: bool = True

    @field_validator("database_url")
    @classmethod
    def _require_asyncpg(cls, value: str) -> str:
        if not value.startswith("postgresql+asyncpg://"):
            raise ValueError("database_url must use the postgresql+asyncpg:// driver")
        return value

    @field_validator("ollama_base_url")
    @classmethod
    def _http_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("ollama_base_url must be an http(s) URL")
        return value.rstrip("/")

    @field_validator("api_key", mode="before")
    @classmethod
    def _blank_api_key_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("api_key")
    @classmethod
    def _api_key_length(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and len(value.get_secret_value()) < 16:
            raise ValueError("api_key must be at least 16 characters")
        return value

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

    @model_validator(mode="after")
    def _fake_provider_threshold(self) -> Self:
        if self.llm_provider == "fake" and "min_similarity" not in self.model_fields_set:
            self.min_similarity = FAKE_MIN_SIMILARITY
        return self

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def vector_dir(self) -> Path:
        return self.data_dir / "vectors"


@lru_cache
def get_settings() -> Settings:
    return Settings()  # values come from the environment
