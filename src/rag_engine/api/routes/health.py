"""Health check API route."""

from __future__ import annotations

from collections.abc import Iterator

from fastapi import APIRouter, Depends, HTTPException, Response, status

from rag_engine.core.config import Settings, get_settings
from rag_engine.core.logging import get_logger
from rag_engine.core.metrics import get_metrics_collector
from rag_engine.infrastructure.qdrant import create_qdrant_client
from rag_engine.schemas.health import HealthResponse, QdrantHealthResponse
from rag_engine.services.qdrant_service import (
    QdrantConnectionError,
    QdrantConnectionService,
)

logger = get_logger(__name__)
router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Service health check")
def health_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return current service status and metadata."""
    logger.debug("Health check requested")
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
    )


def get_qdrant_connection_service(
    settings: Settings = Depends(get_settings),
) -> Iterator[QdrantConnectionService]:
    """Provide a QdrantConnectionService and close its client after the request."""
    client = create_qdrant_client(settings)
    try:
        yield QdrantConnectionService(client)
    finally:
        client.close()


@router.get(
    "/health/qdrant",
    response_model=QdrantHealthResponse,
    summary="Qdrant connectivity check",
)
def qdrant_health_check(
    settings: Settings = Depends(get_settings),
    service: QdrantConnectionService = Depends(get_qdrant_connection_service),
) -> QdrantHealthResponse:
    """Verify live connectivity to the configured Qdrant vector database."""
    try:
        collections = service.verify_connection()
    except QdrantConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return QdrantHealthResponse(
        status="ok",
        qdrant_host=settings.qdrant_host,
        qdrant_port=settings.qdrant_port,
        collections=collections,
    )


@router.get(
    "/metrics",
    include_in_schema=True,
    summary="Prometheus metrics endpoint",
)
def prometheus_metrics() -> Response:
    """Expose HTTP request, error, latency, and uptime metrics for monitoring."""
    return Response(
        content=get_metrics_collector().render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
