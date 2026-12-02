"""Tests for Phase 11 multi-document registry, batch indexing, filters, and ACLs."""

from __future__ import annotations

import uuid
from pathlib import Path

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from rag_engine.api.routes.rag import get_configured_llm_service
from rag_engine.api.routes.vectors import (
    get_configured_embedding_service,
    get_vector_store_service,
)
from rag_engine.core.config import Settings, get_settings
from rag_engine.infrastructure.llm_client import OllamaLLMProvider
from rag_engine.infrastructure.qdrant import create_qdrant_client
from rag_engine.main import create_app
from rag_engine.services.embedding_service import EmbeddingService
from rag_engine.services.llm_service import LLMService
from rag_engine.services.prompt_builder import INSUFFICIENT_EVIDENCE_MESSAGE
from rag_engine.services.vector_store_service import QdrantVectorStoreService

pytestmark = pytest.mark.integration


def _make_pdf(pages: list[str]) -> bytes:
    """Create an in-memory text-based PDF for testing."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_multi_document_batch_dedup_filtering_and_acl_e2e(tmp_path: Path) -> None:
    """E2E test covering multi-PDF upload, dedup, collections, filters, deletion, and ACL."""
    temp_collection = f"test_multidoc_{uuid.uuid4().hex[:8]}"
    get_settings.cache_clear()
    base_settings = get_settings()
    test_settings = Settings(
        qdrant_host=base_settings.qdrant_host,
        qdrant_port=base_settings.qdrant_port,
        qdrant_collection=temp_collection,
        upload_dir=tmp_path / "uploads",
        registry_db_path=tmp_path / "registry.db",
        embedding_model_name="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
        rag_min_dense_score=0.55,
        rag_min_bm25_score=0.1,
    )

    embedding_service = EmbeddingService(
        model_name=test_settings.embedding_model_name,
        expected_dimension=test_settings.embedding_dimension,
    )

    def _mock_ollama(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": "The executive bonus pool is 15 percent [Source 1]."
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

    def _override_store() -> QdrantVectorStoreService:  # type: ignore[misc]
        client = create_qdrant_client(test_settings)
        try:
            yield QdrantVectorStoreService(
                client=client,
                collection_name=temp_collection,
                vector_size=test_settings.embedding_dimension,
            )
        finally:
            client.close()

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_configured_embedding_service] = lambda: embedding_service
    app.dependency_overrides[get_vector_store_service] = _override_store
    app.dependency_overrides[get_configured_llm_service] = lambda: mock_llm

    client = TestClient(app)
    cleanup_client = create_qdrant_client(test_settings)

    public_pdf_1 = _make_pdf(["Employee office parking permits are issued at reception."])
    public_pdf_2 = _make_pdf(
        ["Incident code ERR-4042 occurs when Qdrant port 6333 is unreachable."]
    )
    finance_pdf = _make_pdf(
        ["Confidential: The executive bonus pool is 15 percent for FY2026."]
    )

    try:
        # 1. Batch upload 2 valid PDFs + 1 duplicate + 1 invalid .txt into 'operations'
        batch_resp = client.post(
            "/api/v1/documents/index-batch",
            data={"collection": "operations"},
            files=[
                ("files", ("parking.pdf", public_pdf_1, "application/pdf")),
                ("files", ("runbook.pdf", public_pdf_2, "application/pdf")),
                ("files", ("parking_copy.pdf", public_pdf_1, "application/pdf")),
                ("files", ("notes.txt", b"ignored", "text/plain")),
            ],
        )
        assert batch_resp.status_code == 201
        batch_data = batch_resp.json()
        assert batch_data["collection"] == "operations"
        assert batch_data["total_files"] == 4
        assert batch_data["succeeded"] == 2
        assert batch_data["duplicates"] == 1
        assert batch_data["failed"] == 1
        parking_doc_id = batch_data["results"][0]["document_id"]
        runbook_doc_id = batch_data["results"][1]["document_id"]
        assert batch_data["results"][2]["status"] == "duplicate"
        assert batch_data["results"][2]["document_id"] == parking_doc_id

        # 2. Single-upload duplicate in same collection returns 409 Conflict
        dup_resp = client.post(
            "/api/v1/documents/index",
            data={"collection": "operations"},
            files={"file": ("parking_again.pdf", public_pdf_1, "application/pdf")},
        )
        assert dup_resp.status_code == 409

        # Same content in a different collection succeeds
        archive_resp = client.post(
            "/api/v1/documents/index",
            data={"collection": "archive"},
            files={"file": ("parking_archive.pdf", public_pdf_1, "application/pdf")},
        )
        assert archive_resp.status_code == 201

        # 3. Upload restricted finance document owned by 'alice'
        alice_headers = {"X-User-Id": "alice", "X-User-Roles": "analyst"}
        finance_resp = client.post(
            "/api/v1/documents/index",
            headers=alice_headers,
            data={
                "collection": "finance",
                "allowed_roles": "finance",
                "allowed_users": "alice",
            },
            files={"file": ("bonus_plan.pdf", finance_pdf, "application/pdf")},
        )
        assert finance_resp.status_code == 201
        finance_doc_id = finance_resp.json()["document_id"]

        # 4. Search across multiple documents & filter by filename, document_id, collection
        global_search = client.post(
            "/api/v1/vectors/hybrid-search",
            headers=alice_headers,
            json={"query": "ERR-4042", "limit": 5},
        ).json()
        assert global_search["results"][0]["filename"] == "runbook.pdf"

        by_filename = client.post(
            "/api/v1/vectors/hybrid-search",
            json={"query": "parking", "filename": "runbook.pdf", "limit": 5},
        ).json()
        assert all(hit["filename"] == "runbook.pdf" for hit in by_filename["results"])

        by_collection = client.post(
            "/api/v1/vectors/hybrid-search",
            json={"query": "parking", "collection": "archive", "limit": 5},
        ).json()
        assert len(by_collection["results"]) == 1
        assert by_collection["results"][0]["collection"] == "archive"

        by_doc_id = client.post(
            "/api/v1/vectors/hybrid-search",
            json={"query": "ERR-4042", "document_id": runbook_doc_id, "limit": 5},
        ).json()
        assert len(by_doc_id["results"]) == 1
        assert by_doc_id["results"][0]["document_id"] == runbook_doc_id

        # 5. Access control: Bob (engineering) CANNOT list, inspect, retrieve, or delete finance doc
        bob_headers = {"X-User-Id": "bob", "X-User-Roles": "engineering"}
        bob_list = client.get("/api/v1/documents", headers=bob_headers).json()
        bob_doc_ids = {doc["document_id"] for doc in bob_list["documents"]}
        assert finance_doc_id not in bob_doc_ids
        assert parking_doc_id in bob_doc_ids

        assert (
            client.get(
                f"/api/v1/documents/{finance_doc_id}", headers=bob_headers
            ).status_code
            == 403
        )
        assert (
            client.delete(
                f"/api/v1/documents/{finance_doc_id}", headers=bob_headers
            ).status_code
            == 403
        )

        # Retrieval-time ACL blocks confidential chunks from search & RAG for Bob
        bob_search = client.post(
            "/api/v1/vectors/hybrid-search",
            headers=bob_headers,
            json={"query": "executive bonus pool", "collection": "finance", "limit": 5},
        ).json()
        assert bob_search["total_hits"] == 0

        bob_rag = client.post(
            "/api/v1/rag/ask",
            headers=bob_headers,
            json={"query": "What is the executive bonus pool?", "top_k": 5},
        ).json()
        assert bob_rag["answered"] is False
        assert bob_rag["answer"] == INSUFFICIENT_EVIDENCE_MESSAGE
        assert all(
            p["document_id"] != finance_doc_id for p in bob_rag["source_passages"]
        )

        # 6. Authorized role ('finance') CAN list, search, and get grounded RAG answer
        carol_headers = {"X-User-Id": "carol", "X-User-Roles": "finance"}
        carol_list = client.get(
            "/api/v1/documents",
            headers=carol_headers,
            params={"collection": "finance"},
        ).json()
        assert carol_list["total"] == 1
        assert carol_list["documents"][0]["filename"] == "bonus_plan.pdf"

        carol_rag = client.post(
            "/api/v1/rag/ask",
            headers=carol_headers,
            json={
                "query": "What is the executive bonus pool?",
                "collection": "finance",
                "top_k": 3,
            },
        ).json()
        assert carol_rag["answered"] is True
        assert "15 percent" in carol_rag["answer"]
        assert carol_rag["citations"][0]["filename"] == "bonus_plan.pdf"
        assert carol_rag["citations"][0]["page_number"] == 1

        # 7. Owner Alice deletes finance document across Qdrant, disk, and registry
        del_resp = client.delete(
            f"/api/v1/documents/{finance_doc_id}", headers=alice_headers
        )
        assert del_resp.status_code == 200
        del_data = del_resp.json()
        assert del_data["deleted_vectors"] == 1
        assert del_data["file_deleted"] is True
        assert not (test_settings.upload_dir / f"{finance_doc_id}.pdf").exists()
        assert (
            client.get(
                f"/api/v1/documents/{finance_doc_id}", headers=alice_headers
            ).status_code
            == 404
        )
    finally:
        if cleanup_client.collection_exists(temp_collection):
            cleanup_client.delete_collection(temp_collection)
        cleanup_client.close()
