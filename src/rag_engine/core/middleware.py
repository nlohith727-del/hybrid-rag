"""HTTP request logging and correlation ID middleware."""

from __future__ import annotations

import time
import uuid
from collections.abc import Awaitable, Callable

from fastapi import Request, Response

from rag_engine.core.logging import get_logger
from rag_engine.core.metrics import get_metrics_collector

logger = get_logger("rag_engine.http")


async def request_logging_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Attach X-Request-ID, collect Prometheus metrics, and log request latency."""
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    user_id = request.headers.get("X-User-Id", "anonymous")

    start_time = time.perf_counter()
    response = await call_next(request)
    elapsed_seconds = time.perf_counter() - start_time
    duration_ms = round(elapsed_seconds * 1000.0, 2)

    route = request.scope.get("route")
    metric_path = getattr(route, "path", request.url.path)
    get_metrics_collector().record_request(
        method=request.method,
        path=metric_path,
        status_code=response.status_code,
        duration_seconds=elapsed_seconds,
    )

    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request_id=%s user=%s %s %s -> %d (%.2f ms)",
        request_id,
        user_id,
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "duration_ms": duration_ms,
        },
    )
    return response
