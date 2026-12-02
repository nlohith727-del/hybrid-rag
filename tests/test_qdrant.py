"""Tests for Qdrant client configuration and connectivity."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from rag_engine.core.config import Settings, get_settings
from rag_engine.infrastructure.qdrant import create_qdrant_client
from rag_engine.services.qdrant_service import (
    QdrantConnectionError,
    QdrantConnectionService,
)


class _FakeQdrantClient:
    """Minimal fake QdrantClient for isolated unit tests."""

    def __init__(self, names: list[str] | None = None, should_fail: bool = False) -> None:
        self._names = names or []
        self._should_fail = should_fail

    def get_collections(self) -> SimpleNamespace:
        if self._should_fail:
            raise ConnectionError("Simulated connection refused")
        collections = [SimpleNamespace(name=name) for name in self._names]
        return SimpleNamespace(collections=collections)


@pytest.mark.unit
def test_qdrant_service_verify_connection_returns_collection_names() -> None:
    """Verify QdrantConnectionService returns collection names from client."""
    fake_client = _FakeQdrantClient(names=["docs_v1", "policies"])
    service = QdrantConnectionService(client=fake_client)  # type: ignore[arg-type]

    assert service.verify_connection() == ["docs_v1", "policies"]
    assert service.is_healthy() is True


@pytest.mark.unit
def test_qdrant_service_handles_connection_failure() -> None:
    """Verify QdrantConnectionService wraps failures cleanly and reports unhealthy."""
    fake_client = _FakeQdrantClient(should_fail=True)
    service = QdrantConnectionService(client=fake_client)  # type: ignore[arg-type]

    assert service.is_healthy() is False
    with pytest.raises(QdrantConnectionError, match="Unable to connect to Qdrant"):
        service.verify_connection()


@pytest.mark.unit
def test_create_qdrant_client_reads_environment_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify create_qdrant_client uses QDRANT_HOST and QDRANT_PORT from env."""
    monkeypatch.setenv("QDRANT_HOST", "127.0.0.1")
    monkeypatch.setenv("QDRANT_PORT", "6339")

    settings = Settings()
    client = create_qdrant_client(settings)
    try:
        assert client._client.rest_uri == "http://127.0.0.1:6339"
    finally:
        client.close()


@pytest.mark.integration
def test_python_app_connects_to_live_qdrant() -> None:
    """Verify the Python application connects to the running Docker Qdrant instance."""
    get_settings.cache_clear()
    settings = get_settings()
    client = create_qdrant_client(settings)
    try:
        service = QdrantConnectionService(client)
        collections = service.verify_connection()
        assert isinstance(collections, list)
        assert service.is_healthy() is True
    finally:
        client.close()
