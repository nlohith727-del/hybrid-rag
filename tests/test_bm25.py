"""Automated unit and API tests for Phase 7 BM25 keyword search."""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from rag_engine.api.routes.vectors import get_vector_store_service
from rag_engine.main import create_app
from rag_engine.schemas.document import ChunkMetadata, DocumentChunk
from rag_engine.services.bm25_service import BM25SearchService, tokenize_for_bm25
from rag_engine.services.vector_store_service import QdrantVectorStoreService

pytestmark = pytest.mark.unit


def _make_chunk(
    document_id: str,
    filename: str,
    page_number: int,
    chunk_index: int,
    text: str,
) -> DocumentChunk:
    """Construct a DocumentChunk with valid metadata for tests."""
    return DocumentChunk(
        chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{chunk_index}")),
        text=text,
        metadata=ChunkMetadata(
            document_id=document_id,
            filename=filename,
            page_number=page_number,
            chunk_index=chunk_index,
            start_char=0,
            end_char=len(text),
            char_count=len(text),
        ),
    )


def test_tokenizer_preserves_codes_ids_and_subtokens() -> None:
    """Verify exact codes/IDs remain intact and punctuation is stripped."""
    tokens = tokenize_for_bm25("See error ERR-4042, policy ISO_27001, and v2.1.")
    assert "err-4042" in tokens
    assert "err" in tokens
    assert "4042" in tokens
    assert "iso_27001" in tokens
    assert "iso" in tokens
    assert "27001" in tokens
    assert "v2.1" in tokens


def test_bm25_retrieves_exact_codes_rare_names_and_metadata() -> None:
    """Verify BM25 prioritizes rare exact terms, IDs, and names with metadata."""
    doc_a = str(uuid.uuid4())
    doc_b = str(uuid.uuid4())
    chunks = [
        _make_chunk(
            doc_a,
            "security.pdf",
            1,
            0,
            "Compliance guidelines apply to every enterprise department.",
        ),
        _make_chunk(
            doc_a,
            "security.pdf",
            2,
            1,
            "Compliance audit approved by Dr. Arjun Mehta under reference INV-2026-0089.",
        ),
        _make_chunk(
            doc_b,
            "runbook.pdf",
            4,
            0,
            "Incident code ERR-4042 occurs when Qdrant port 6333 is unreachable.",
        ),
        _make_chunk(
            doc_b,
            "runbook.pdf",
            5,
            1,
            "Compliance checks verify quarterly backups and encryption keys.",
        ),
    ]

    service = BM25SearchService(chunks)
    assert service.indexed_count == 4

    # 1. Exact error code lookup
    err_hits = service.search("ERR-4042", limit=3)
    assert len(err_hits) == 1
    assert err_hits[0].chunk_id == chunks[2].chunk_id
    assert err_hits[0].filename == "runbook.pdf"
    assert err_hits[0].page_number == 4
    assert err_hits[0].score > 0.0
    assert "err-4042" in err_hits[0].matched_terms

    # 2. Rare term (INV-2026-0089) + common term (compliance) ranks chunk 1 #1
    inv_hits = service.search("compliance INV-2026-0089", limit=4)
    assert inv_hits[0].chunk_id == chunks[1].chunk_id
    assert inv_hits[0].score > inv_hits[1].score

    # 3. Exact proper name lookup
    name_hits = service.search("Arjun Mehta", limit=2)
    assert len(name_hits) == 1
    assert name_hits[0].document_id == doc_a
    assert name_hits[0].page_number == 2

    # 4. Non-matching query returns empty list
    assert service.search("quantum blockchain unicorn") == []

    # 5. Document ID filter restricts results
    filtered = service.search("compliance", limit=5, document_id=doc_b)
    assert len(filtered) == 1
    assert filtered[0].document_id == doc_b


def test_bm25_handles_small_corpus_and_validation() -> None:
    """Verify positive scores on 1-2 chunk corpora and clean error validation."""
    doc_id = str(uuid.uuid4())
    chunks = [
        _make_chunk(doc_id, "tiny.pdf", 1, 0, "Ticket JIRA-101 resolved."),
        _make_chunk(doc_id, "tiny.pdf", 2, 1, "Unrelated cafeteria menu."),
    ]
    service = BM25SearchService(chunks)

    hits = service.search("JIRA-101")
    assert len(hits) == 1
    assert hits[0].score > 0.0

    with pytest.raises(ValueError, match="empty"):
        service.search("   ")
    with pytest.raises(ValueError, match="positive"):
        service.search("JIRA-101", limit=0)


def test_bm25_api_endpoint_reads_chunks_from_qdrant() -> None:
    """Verify POST /api/v1/vectors/bm25-search loads payloads from Qdrant and ranks hits."""
    client = QdrantClient(":memory:")
    try:
        store = QdrantVectorStoreService(
            client=client,
            collection_name="bm25_api_test",
            vector_size=4,
        )
        doc_id = str(uuid.uuid4())
        chunks = [
            _make_chunk(doc_id, "spec.pdf", 1, 0, "Standard login flow documentation."),
            _make_chunk(
                doc_id,
                "spec.pdf",
                3,
                1,
                "Critical recovery token SEC-9981 must never be logged.",
            ),
            _make_chunk(doc_id, "spec.pdf", 4, 2, "Annual holiday calendar schedule."),
        ]
        vectors = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
        store.upsert_chunks(chunks, vectors)

        # Also verify paginated scroll works with batch_size=1
        scrolled = store.list_chunks(batch_size=1)
        assert len(scrolled) == 3

        app = create_app()
        app.dependency_overrides[get_vector_store_service] = lambda: store
        api_client = TestClient(app)

        response = api_client.post(
            "/api/v1/vectors/bm25-search",
            json={"query": "SEC-9981", "limit": 2},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["indexed_chunks"] == 3
        assert data["total_hits"] == 1
        assert data["results"][0]["chunk_id"] == chunks[1].chunk_id
        assert data["results"][0]["page_number"] == 3
        assert data["results"][0]["filename"] == "spec.pdf"
        assert data["results"][0]["score"] > 0.0
        assert "sec-9981" in data["results"][0]["matched_terms"]
    finally:
        client.close()
