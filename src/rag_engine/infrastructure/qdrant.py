"""Low-level Qdrant client factory with optional shared connection pooling."""

from __future__ import annotations

import threading

from qdrant_client import QdrantClient

from rag_engine.core.config import Settings
from rag_engine.core.logging import get_logger

logger = get_logger(__name__)

_CLIENT_POOL_LOCK = threading.Lock()
_SHARED_CLIENTS: dict[tuple[str, int, str | None, int], QdrantClient] = {}


def create_qdrant_client(settings: Settings, timeout_seconds: int = 5) -> QdrantClient:
    """Create a dedicated QdrantClient instance from environment-backed settings."""
    raw_api_key = (
        settings.qdrant_api_key.get_secret_value()
        if settings.qdrant_api_key is not None
        else None
    )
    api_key = raw_api_key.strip() if raw_api_key else None

    logger.debug(
        "Creating QdrantClient for %s:%s",
        settings.qdrant_host,
        settings.qdrant_port,
    )
    return QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        api_key=api_key,
        timeout=timeout_seconds,
    )


def get_shared_qdrant_client(
    settings: Settings, timeout_seconds: int = 5
) -> QdrantClient:
    """Return a pooled QdrantClient reused across API requests to avoid TCP churn."""
    raw_api_key = (
        settings.qdrant_api_key.get_secret_value()
        if settings.qdrant_api_key is not None
        else None
    )
    api_key = raw_api_key.strip() if raw_api_key else None
    key = (settings.qdrant_host, settings.qdrant_port, api_key, timeout_seconds)

    with _CLIENT_POOL_LOCK:
        client = _SHARED_CLIENTS.get(key)
        if client is None:
            client = QdrantClient(
                host=settings.qdrant_host,
                port=settings.qdrant_port,
                api_key=api_key,
                timeout=timeout_seconds,
            )
            _SHARED_CLIENTS[key] = client
        return client
