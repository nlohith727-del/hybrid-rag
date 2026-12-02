"""Thread-safe sliding-window rate limiter and FastAPI middleware."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable

from fastapi import Request, Response, status
from fastapi.responses import JSONResponse

from rag_engine.core.config import get_settings
from rag_engine.schemas.errors import APIErrorResponse


class SlidingWindowRateLimiter:
    """In-memory sliding-window rate limiter keyed by caller identity or IP."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def check_allowed(
        self,
        key: str,
        max_requests: int,
        window_seconds: int,
    ) -> tuple[bool, int]:
        """Record a hit and return `(allowed, retry_after_seconds)`."""
        now = time.monotonic()
        cutoff = now - window_seconds

        with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= max_requests:
                oldest = bucket[0]
                retry_after = max(1, int(window_seconds - (now - oldest)) + 1)
                return False, retry_after

            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        """Clear all rate-limit counters (useful in tests)."""
        with self._lock:
            self._buckets.clear()


_DEFAULT_LIMITER = SlidingWindowRateLimiter()


def get_rate_limiter() -> SlidingWindowRateLimiter:
    """Return the shared process rate limiter."""
    return _DEFAULT_LIMITER


async def rate_limit_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Enforce per-caller sliding-window rate limits on `/api/` endpoints."""
    if not request.url.path.startswith("/api/"):
        return await call_next(request)

    settings_provider = request.app.dependency_overrides.get(
        get_settings, get_settings
    )
    settings = settings_provider()
    if not settings.rate_limit_enabled:
        return await call_next(request)

    client_host = request.client.host if request.client else "unknown"
    caller_key = (
        request.headers.get("X-API-Key")
        or request.headers.get("X-User-Id")
        or client_host
    )
    allowed, retry_after = _DEFAULT_LIMITER.check_allowed(
        key=f"{caller_key}:{client_host}",
        max_requests=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
    )
    if not allowed:
        request_id = getattr(request.state, "request_id", None)
        payload = APIErrorResponse(
            error_code="RATE_LIMIT_EXCEEDED",
            detail=(
                f"Rate limit exceeded ({settings.rate_limit_requests} requests per "
                f"{settings.rate_limit_window_seconds}s). Retry after {retry_after}s."
            ),
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            request_id=request_id,
            path=request.url.path,
        )
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": str(retry_after)},
            content=payload.model_dump(exclude_none=True),
        )

    return await call_next(request)
