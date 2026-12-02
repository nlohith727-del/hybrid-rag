"""Centralized v1 API router aggregating all versioned resource endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from rag_engine.api.routes.audit import router as audit_router
from rag_engine.api.routes.auth import router as auth_router
from rag_engine.api.routes.documents import router as documents_router
from rag_engine.api.routes.health import router as health_router
from rag_engine.api.routes.rag import router as rag_router
from rag_engine.api.routes.vectors import router as vectors_router
from rag_engine.api.routes.verification import router as verification_router

api_v1_router = APIRouter()
api_v1_router.include_router(health_router, prefix="/api/v1")
api_v1_router.include_router(auth_router)
api_v1_router.include_router(audit_router)
api_v1_router.include_router(documents_router)
api_v1_router.include_router(vectors_router)
api_v1_router.include_router(rag_router)
api_v1_router.include_router(verification_router)
