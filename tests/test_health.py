"""Automated tests for FastAPI application and configuration."""

from __future__ import annotations

import json
import logging

import pytest
from fastapi.testclient import TestClient

from rag_engine.core.config import Settings, get_settings
from rag_engine.core.logging import _JsonLogFormatter
from rag_engine.main import create_app

pytestmark = pytest.mark.api


def test_health_endpoint_returns_ok() -> None:
    """Verify GET /health returns 200 OK with expected service metadata."""
    client = TestClient(create_app())
    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["version"] == "0.1.0"
    assert payload["environment"] == "development"
    assert "api_key" not in str(payload).lower()


def test_root_endpoint_returns_links() -> None:
    """Verify GET / returns 200 OK and points to docs and health routes."""
    client = TestClient(create_app())
    response = client.get("/")

    assert response.status_code == 200
    payload = response.json()
    assert payload["docs"] == "/docs"
    assert payload["health"] == "/health"


def test_settings_defaults_without_hardcoded_secrets() -> None:
    """Verify Settings defaults leave secret keys unset regardless of local .env."""
    settings = Settings(_env_file=None)

    assert settings.qdrant_host == "localhost"
    assert settings.qdrant_port == 6333
    assert settings.qdrant_api_key is None
    assert settings.openai_api_key is None
    assert settings.auth_secret_key is None


def test_prometheus_metrics_and_json_logging() -> None:
    """Verify GET /metrics exposes Prometheus counters and _JsonLogFormatter emits JSON."""
    client = TestClient(create_app())
    health = client.get("/health")
    assert health.status_code == 200

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "text/plain" in metrics.headers["content-type"]
    assert "rag_http_requests_total" in metrics.text
    assert 'path="/health",status="200"' in metrics.text

    formatter = _JsonLogFormatter()
    record = logging.LogRecord(
        name="rag_engine.http",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="GET /health -> 200",
        args=(),
        exc_info=None,
    )
    record.request_id = "req-123"
    parsed = json.loads(formatter.format(record))
    assert parsed["level"] == "INFO"
    assert parsed["request_id"] == "req-123"
    assert parsed["message"] == "GET /health -> 200"
