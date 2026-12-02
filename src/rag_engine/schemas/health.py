"""Pydantic response schemas for service health endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Schema returned by the `/health` endpoint."""

    status: Literal["ok"]
    app_name: str
    version: str
    environment: str


class QdrantHealthResponse(BaseModel):
    """Schema returned by the `/health/qdrant` readiness endpoint."""

    status: Literal["ok"]
    qdrant_host: str
    qdrant_port: int
    collections: list[str]
