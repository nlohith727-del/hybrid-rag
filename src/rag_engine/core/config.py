"""Application configuration loaded safely from environment variables."""

from __future__ import annotations

import secrets
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings backed by environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = Field(
        default="Enterprise Hybrid RAG & Document Verification Engine"
    )
    app_version: str = Field(default="0.1.0")
    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")
    log_format: Literal["text", "json"] = Field(default="text")

    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000, ge=1, le=65535)

    qdrant_host: str = Field(default="localhost")
    qdrant_port: int = Field(default=6333, ge=1, le=65535)
    qdrant_collection: str = Field(default="enterprise_documents")
    qdrant_api_key: SecretStr | None = Field(default=None)

    openai_api_key: SecretStr | None = Field(default=None)

    upload_dir: Path = Field(default=Path("data/uploads"))
    registry_db_path: Path | None = Field(default=None)
    auth_db_path: Path | None = Field(default=None)
    audit_db_path: Path | None = Field(default=None)
    max_upload_size_mb: int = Field(default=10, ge=1, le=100)

    chunk_size: int = Field(default=800, ge=50, le=10000)
    chunk_overlap: int = Field(default=150, ge=0, le=5000)

    embedding_model_name: str = Field(default="BAAI/bge-small-en-v1.5")
    embedding_dimension: int = Field(default=384, ge=1)
    embedding_batch_size: int = Field(default=16, ge=1, le=512)
    embedding_cache_size: int = Field(default=512, ge=0, le=10000)

    hybrid_rrf_k: int = Field(default=60, ge=1, le=1000)
    retrieval_candidate_multiplier: int = Field(default=2, ge=1, le=10)

    llm_provider: Literal["ollama", "openai"] = Field(default="ollama")
    llm_model: str = Field(default="llama3.2:3b")
    llm_base_url: str = Field(default="http://localhost:11434")
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    llm_timeout_seconds: int = Field(default=60, ge=1, le=300)

    rag_min_dense_score: float = Field(default=0.55, ge=-1.0, le=1.0)
    rag_min_bm25_score: float = Field(default=0.1, ge=0.0)
    rag_max_context_chars: int = Field(default=6000, ge=500, le=50000)

    # Enterprise security & rate limiting (never hardcode secrets!)
    auth_secret_key: SecretStr | None = Field(default=None)
    auth_token_expire_minutes: int = Field(default=60, ge=5, le=10080)
    require_auth: bool = Field(default=False)
    allow_dev_header_auth: bool = Field(default=True)

    rate_limit_enabled: bool = Field(default=True)
    rate_limit_requests: int = Field(default=120, ge=1, le=10000)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)

    @model_validator(mode="after")
    def _validate_chunking_bounds(self) -> Settings:
        """Ensure chunk_overlap is strictly smaller than chunk_size."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

    @property
    def max_upload_size_bytes(self) -> int:
        """Return the maximum allowed upload size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def resolved_registry_db_path(self) -> Path:
        """Return the SQLite document registry path."""
        return self.registry_db_path or (self.upload_dir / "registry.db")

    @property
    def resolved_auth_db_path(self) -> Path:
        """Return the SQLite users and API keys database path."""
        return self.auth_db_path or (self.upload_dir / "auth.db")

    @property
    def resolved_audit_db_path(self) -> Path:
        """Return the SQLite security audit log database path."""
        return self.audit_db_path or (self.upload_dir / "audit.db")

    def get_signing_secret(self) -> str:
        """Return configured signing secret, or ephemeral runtime secret in dev."""
        if self.auth_secret_key is not None:
            return self.auth_secret_key.get_secret_value()
        if self.app_env.lower() == "production":
            raise ValueError(
                "AUTH_SECRET_KEY must be configured via environment in production."
            )
        return _PROCESS_EPHEMERAL_SECRET

    @field_validator(
        "qdrant_api_key", "openai_api_key", "auth_secret_key", mode="before"
    )
    @classmethod
    def _empty_str_to_none(
        cls, value: str | SecretStr | None
    ) -> str | SecretStr | None:
        """Treat blank environment variable strings as unset (None)."""
        if isinstance(value, str) and not value.strip():
            return None
        return value


_PROCESS_EPHEMERAL_SECRET: str = secrets.token_urlsafe(32)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
