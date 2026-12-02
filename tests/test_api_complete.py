"""Comprehensive REST API contract, pagination, logging, and error tests."""

from __future__ import annotations

from pathlib import Path

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from rag_engine.api.routes.health import get_qdrant_connection_service
from rag_engine.api.routes.rag import get_configured_llm_service
from rag_engine.api.routes.vectors import (
    get_configured_embedding_service,
    get_vector_store_service,
)
from rag_engine.core.config import Settings, get_settings
from rag_engine.infrastructure.llm_client import OllamaLLMProvider
from rag_engine.main import create_app
from rag_engine.services.llm_service import LLMService
from rag_engine.services.qdrant_service import QdrantConnectionService
from rag_engine.services.vector_store_service import QdrantVectorStoreService

pytestmark = pytest.mark.api


class _Deterministic4DEmbedding:
    """Fast deterministic 4D embedding stub for API contract tests."""

    @property
    def model_name(self) -> str:
        return "deterministic-4d"

    @property
    def dimension(self) -> int:
        return 4

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            if "audit" in lower or "compliance" in lower:
                vectors.append([1.0, 0.0, 0.0, 0.0])
            elif "backup" in lower or "snapshot" in lower:
                vectors.append([0.0, 1.0, 0.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0, 0.0])
        return vectors

    def embed_chunks(self, chunks: list) -> list[list[float]]:
        return self.embed_texts([c.text for c in chunks])

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]


def _pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _build_api_client(tmp_path: Path) -> tuple[TestClient, QdrantClient]:
    qdrant_mem = QdrantClient(":memory:")
    store = QdrantVectorStoreService(
        client=qdrant_mem,
        collection_name="api_complete_docs",
        vector_size=4,
    )
    test_settings = Settings(
        upload_dir=tmp_path / "uploads",
        registry_db_path=tmp_path / "registry.db",
        qdrant_collection="api_complete_docs",
        embedding_dimension=4,
        rag_min_dense_score=0.5,
    )

    def _mock_ollama(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": "Compliance audits require quarterly sign-off [Source 1]."
                }
            },
        )

    mock_llm = LLMService(
        provider=OllamaLLMProvider(
            model="llama3.2:3b",
            transport=httpx.MockTransport(_mock_ollama),
        ),
        provider_name="ollama",
    )

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_qdrant_connection_service] = (
        lambda: QdrantConnectionService(qdrant_mem)
    )
    app.dependency_overrides[get_vector_store_service] = lambda: store
    app.dependency_overrides[get_configured_embedding_service] = (
        lambda: _Deterministic4DEmbedding()
    )
    app.dependency_overrides[get_configured_llm_service] = lambda: mock_llm
    return TestClient(app), qdrant_mem


def test_openapi_documentation_and_versioned_paths(tmp_path: Path) -> None:
    """Verify /docs, /redoc, and /openapi.json expose all v1 endpoints."""
    client, qdrant_mem = _build_api_client(tmp_path)
    try:
        assert client.get("/docs").status_code == 200
        assert client.get("/redoc").status_code == 200

        schema_resp = client.get("/openapi.json")
        assert schema_resp.status_code == 200
        paths = schema_resp.json()["paths"]

        expected_paths = {
            "/",
            "/health",
            "/api/v1/health",
            "/api/v1/health/qdrant",
            "/api/v1/documents/upload",
            "/api/v1/documents/index",
            "/api/v1/documents/index-batch",
            "/api/v1/documents",
            "/api/v1/documents/{document_id}",
            "/api/v1/documents/{document_id}/status",
            "/api/v1/vectors/search",
            "/api/v1/vectors/bm25-search",
            "/api/v1/vectors/hybrid-search",
            "/api/v1/vectors/collection",
            "/api/v1/vectors/documents/{document_id}",
            "/api/v1/rag/ask",
            "/api/v1/verify",
        }
        assert expected_paths.issubset(set(paths.keys()))
    finally:
        qdrant_mem.close()


def test_request_logging_correlation_id_and_error_responses(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify X-Request-ID headers, request logging, and structured API errors."""
    client, qdrant_mem = _build_api_client(tmp_path)
    try:
        ok_resp = client.get(
            "/api/v1/health",
            headers={"X-Request-ID": "req-abc-123", "X-User-Id": "alice"},
        )
        assert ok_resp.status_code == 200
        assert ok_resp.headers["X-Request-ID"] == "req-abc-123"
        captured_out = capsys.readouterr().out
        assert "request_id=req-abc-123" in captured_out
        assert "GET /api/v1/health -> 200" in captured_out

        # Structured 404 Not Found
        not_found = client.get("/api/v1/documents/does-not-exist")
        assert not_found.status_code == 404
        err_404 = not_found.json()
        assert err_404["error_code"] == "NOT_FOUND"
        assert err_404["status_code"] == 404
        assert err_404["path"] == "/api/v1/documents/does-not-exist"
        assert err_404["request_id"] == not_found.headers["X-Request-ID"]

        # Structured 422 Validation Error on invalid pagination query param
        bad_page = client.get("/api/v1/documents", params={"limit": 0})
        assert bad_page.status_code == 422
        err_422 = bad_page.json()
        assert err_422["error_code"] == "VALIDATION_ERROR"
        assert err_422["status_code"] == 422
        assert len(err_422["errors"]) >= 1
    finally:
        qdrant_mem.close()


def test_all_endpoints_lifecycle_and_pagination(tmp_path: Path) -> None:
    """Exercise every v1 endpoint end-to-end including pagination and status."""
    client, qdrant_mem = _build_api_client(tmp_path)
    try:
        # 1. Health endpoints
        assert client.get("/").json()["api_v1_prefix"] == "/api/v1"
        assert client.get("/api/v1/health").json()["status"] == "ok"
        assert client.get("/api/v1/health/qdrant").status_code == 200

        # 2. Upload-only endpoint (stores file + registry, pending vector indexing)
        upload_only = client.post(
            "/api/v1/documents/upload",
            files={"file": ("pending_only.pdf", _pdf_bytes("Pending policy draft."), "application/pdf")},
        )
        assert upload_only.status_code == 201
        pending_id = upload_only.json()["document_id"]

        pending_status = client.get(f"/api/v1/documents/{pending_id}/status")
        assert pending_status.status_code == 200
        assert pending_status.json()["indexing_status"] == "pending"
        assert pending_status.json()["indexed_vectors"] == 0

        # 3. Index 2 more documents via batch endpoint
        batch = client.post(
            "/api/v1/documents/index-batch",
            files=[
                (
                    "files",
                    (
                        "audit.pdf",
                        _pdf_bytes("Compliance audits require quarterly sign-off."),
                        "application/pdf",
                    ),
                ),
                (
                    "files",
                    (
                        "backups.pdf",
                        _pdf_bytes("Database backup snapshots run every 24 hours."),
                        "application/pdf",
                    ),
                ),
            ],
        )
        assert batch.status_code == 201
        audit_id = batch.json()["results"][0]["document_id"]

        # 4. Document details & live indexing status
        details = client.get(f"/api/v1/documents/{audit_id}")
        assert details.status_code == 200
        assert details.json()["filename"] == "audit.pdf"

        indexed_status = client.get(f"/api/v1/documents/{audit_id}/status")
        assert indexed_status.status_code == 200
        assert indexed_status.json()["indexing_status"] == "indexed"
        assert indexed_status.json()["indexed_vectors"] == 1
        assert indexed_status.json()["file_exists"] is True

        # 5. Paginated document listing (3 total docs -> page size 2)
        page_1 = client.get("/api/v1/documents", params={"limit": 2, "offset": 0}).json()
        assert page_1["total"] == 3
        assert page_1["limit"] == 2
        assert page_1["offset"] == 0
        assert page_1["has_more"] is True
        assert len(page_1["documents"]) == 2

        page_2 = client.get("/api/v1/documents", params={"limit": 2, "offset": 2}).json()
        assert page_2["total"] == 3
        assert page_2["has_more"] is False
        assert len(page_2["documents"]) == 1

        # 6. Paginated hybrid search + dense + BM25 + collection inspection
        h_page_1 = client.post(
            "/api/v1/vectors/hybrid-search",
            json={"query": "compliance audits", "limit": 1, "offset": 0},
        ).json()
        assert h_page_1["limit"] == 1
        assert h_page_1["offset"] == 0
        assert h_page_1["has_more"] is True
        assert len(h_page_1["results"]) == 1

        h_page_2 = client.post(
            "/api/v1/vectors/hybrid-search",
            json={"query": "compliance audits", "limit": 1, "offset": 1},
        ).json()
        assert h_page_2["offset"] == 1
        assert len(h_page_2["results"]) == 1
        assert h_page_2["results"][0]["chunk_id"] != h_page_1["results"][0]["chunk_id"]

        assert client.get("/api/v1/vectors/collection").json()["points_count"] == 2

        # 7. RAG question answering + standalone Answer Verification
        rag_resp = client.post(
            "/api/v1/rag/ask",
            json={"query": "What do compliance audits require?", "top_k": 2},
        )
        assert rag_resp.status_code == 200
        rag_data = rag_resp.json()
        assert rag_data["answered"] is True
        assert rag_data["verification"]["verification_status"] == "verified"

        verify_resp = client.post(
            "/api/v1/verify",
            json={
                "answer": "Compliance audits require quarterly sign-off.",
                "query": "compliance audits",
                "top_k": 2,
            },
        )
        assert verify_resp.status_code == 200
        assert verify_resp.json()["verification_status"] == "verified"

        # 8. Delete document and confirm 404 afterward
        del_resp = client.delete(f"/api/v1/documents/{audit_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted_vectors"] == 1
        assert client.get(f"/api/v1/documents/{audit_id}/status").status_code == 404
    finally:
        qdrant_mem.close()
