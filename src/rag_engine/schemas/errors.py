"""Standardized API error response schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class APIErrorResponse(BaseModel):
    """Consistent JSON structure returned on HTTP and validation errors."""

    error_code: str = Field(description="Machine-readable error identifier")
    detail: str = Field(description="Human-readable explanation of the error")
    status_code: int = Field(ge=400, le=599, description="HTTP status code")
    request_id: str | None = Field(
        default=None,
        description="Correlation ID from X-Request-ID header",
    )
    path: str = Field(description="Request URL path")
    errors: list[dict[str, Any]] | None = Field(
        default=None,
        description="Optional field-level validation details",
    )
