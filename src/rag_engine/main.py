"""FastAPI application factory and ASGI entrypoint."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles

from rag_engine.api.routes.health import router as health_router
from rag_engine.api.v1.router import api_v1_router
from rag_engine.core.config import get_settings
from rag_engine.core.error_handlers import register_exception_handlers
from rag_engine.core.logging import get_logger, setup_logging
from rag_engine.core.middleware import request_logging_middleware
from rag_engine.core.rate_limiter import rate_limit_middleware

_FRONTEND_DIR: Path = Path(__file__).resolve().parent / "frontend"

_OPENAPI_TAGS: list[dict[str, str]] = [
    {"name": "Root", "description": "API entry metadata and documentation links."},
    {"name": "Health", "description": "Application liveness and Qdrant readiness probes."},
    {
        "name": "Authentication",
        "description": "User registration, Bearer token login, and scoped API keys.",
    },
    {"name": "Audit", "description": "Admin-only security and access audit logs."},
    {
        "name": "Documents",
        "description": "PDF upload, batch indexing, registry listing, status, and deletion.",
    },
    {
        "name": "Vectors",
        "description": "Dense, BM25, and Hybrid RRF search plus Qdrant collection management.",
    },
    {
        "name": "RAG",
        "description": "Grounded question answering with verified source citations.",
    },
    {
        "name": "Verification",
        "description": "Deterministic claim extraction and contradiction detection.",
    },
]


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Handle application startup and shutdown lifecycle events."""
    settings = get_settings()
    settings.get_signing_secret()
    logger = get_logger(__name__)
    logger.info(
        "Starting %s v%s in '%s' mode",
        settings.app_name,
        settings.app_version,
        settings.app_env,
    )
    yield
    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_format)

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Enterprise Hybrid RAG & Document Verification Engine with local dense "
            "embeddings, BM25 keyword retrieval, RRF fusion, ACL enforcement, and "
            "deterministic claim-level verification."
        ),
        openapi_tags=_OPENAPI_TAGS,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:8000",
            "http://localhost:8000",
            "http://localhost:3000",
            "http://localhost:5173",
        ],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.add_middleware(GZipMiddleware, minimum_size=1024)
    application.middleware("http")(rate_limit_middleware)
    application.middleware("http")(request_logging_middleware)
    register_exception_handlers(application)

    # Keep root liveness/readiness probes and mount versioned /api/v1 router
    application.include_router(health_router)
    application.include_router(api_v1_router)

    if _FRONTEND_DIR.exists():
        application.mount(
            "/ui",
            StaticFiles(directory=str(_FRONTEND_DIR), html=True),
            name="frontend",
        )

    @application.get("/", tags=["Root"], summary="API root")
    def read_root() -> dict[str, str]:
        """Return basic navigation links for the API and web UI."""
        return {
            "app": settings.app_name,
            "version": settings.app_version,
            "api_v1_prefix": "/api/v1",
            "ui": "/ui",
            "docs": "/docs",
            "redoc": "/redoc",
            "health": "/health",
        }

    return application


app: FastAPI = create_app()
