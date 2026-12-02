"""Centralized FastAPI exception handlers returning standardized APIErrorResponse."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from rag_engine.core.logging import get_logger
from rag_engine.schemas.errors import APIErrorResponse

logger = get_logger(__name__)

_STATUS_ERROR_CODES: dict[int, str] = {
    400: "BAD_REQUEST",
    401: "UNAUTHORIZED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    409: "CONFLICT",
    413: "PAYLOAD_TOO_LARGE",
    415: "UNSUPPORTED_MEDIA_TYPE",
    422: "UNPROCESSABLE_ENTITY",
    429: "RATE_LIMIT_EXCEEDED",
    500: "INTERNAL_SERVER_ERROR",
    503: "SERVICE_UNAVAILABLE",
}


def _get_request_id(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


def register_exception_handlers(application: FastAPI) -> None:
    """Attach global HTTP, validation, and fallback exception handlers."""

    @application.exception_handler(HTTPException)
    async def http_exception_handler(
        request: Request, exc: HTTPException
    ) -> JSONResponse:
        error_code = _STATUS_ERROR_CODES.get(exc.status_code, "HTTP_ERROR")
        payload = APIErrorResponse(
            error_code=error_code,
            detail=str(exc.detail),
            status_code=exc.status_code,
            request_id=_get_request_id(request),
            path=request.url.path,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=payload.model_dump(exclude_none=True),
        )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        serialized_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "")),
                "type": str(err.get("type", "")),
            }
            for err in exc.errors()
        ]
        payload = APIErrorResponse(
            error_code="VALIDATION_ERROR",
            detail="Request validation failed.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            request_id=_get_request_id(request),
            path=request.url.path,
            errors=serialized_errors,
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=payload.model_dump(exclude_none=True),
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        request_id = _get_request_id(request)
        logger.exception(
            "Unhandled server exception request_id=%s path=%s: %s",
            request_id,
            request.url.path,
            exc,
        )
        payload = APIErrorResponse(
            error_code="INTERNAL_SERVER_ERROR",
            detail="An unexpected internal server error occurred.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            request_id=request_id,
            path=request.url.path,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(exclude_none=True),
        )
