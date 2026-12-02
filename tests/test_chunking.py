"""Automated unit and integration tests for Phase 5 document chunking."""

from __future__ import annotations

import uuid
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from rag_engine.core.config import Settings, get_settings
from rag_engine.main import create_app
from rag_engine.schemas.document import PageContent
from rag_engine.services.chunking_service import TextChunkingService

pytestmark = pytest.mark.unit


def test_chunking_service_rejects_invalid_parameters() -> None:
    """Verify invalid chunk_size or chunk_overlap raises ValueError."""
    with pytest.raises(ValueError, match="positive"):
        TextChunkingService(chunk_size=0, chunk_overlap=0)

    with pytest.raises(ValueError, match="non-negative"):
        TextChunkingService(chunk_size=100, chunk_overlap=-1)

    with pytest.raises(ValueError, match="strictly smaller"):
        TextChunkingService(chunk_size=100, chunk_overlap=100)

    with pytest.raises(ValueError, match="chunk_overlap must be smaller"):
        Settings(chunk_size=100, chunk_overlap=150)


def test_chunk_short_single_page_preserves_metadata() -> None:
    """Verify short text stays a single chunk with complete provenance metadata."""
    service = TextChunkingService(chunk_size=500, chunk_overlap=100)
    doc_id = str(uuid.uuid4())
    pages = [
        PageContent(
            page_number=1,
            text="Enterprise Hybrid RAG combines dense and sparse search.",
            char_count=55,
        )
    ]

    chunks = service.chunk_pages(
        document_id=doc_id,
        filename="architecture.pdf",
        pages=pages,
    )

    assert len(chunks) == 1
    chunk = chunks[0]
    uuid.UUID(chunk.chunk_id)
    assert chunk.text == "Enterprise Hybrid RAG combines dense and sparse search."
    assert chunk.metadata.document_id == doc_id
    assert chunk.metadata.filename == "architecture.pdf"
    assert chunk.metadata.page_number == 1
    assert chunk.metadata.chunk_index == 0
    assert chunk.metadata.char_count == len(chunk.text)


def test_chunk_long_text_preserves_overlap_and_all_content() -> None:
    """Verify overlapping chunks respect max size and do not lose boundary text."""
    service = TextChunkingService(chunk_size=120, chunk_overlap=30)
    doc_id = str(uuid.uuid4())
    sentences = [
        f"Sentence {i:02d} verifies that boundary terms stay intact across chunks."
        for i in range(1, 7)
    ]
    full_text = " ".join(sentences)
    pages = [PageContent(page_number=1, text=full_text, char_count=len(full_text))]

    chunks = service.chunk_pages(
        document_id=doc_id,
        filename="contract.pdf",
        pages=pages,
    )

    assert len(chunks) >= 3
    chunk_ids = [chunk.chunk_id for chunk in chunks]
    assert len(set(chunk_ids)) == len(chunks)

    for idx, chunk in enumerate(chunks):
        assert chunk.metadata.chunk_index == idx
        assert len(chunk.text) <= 120

    # Verify consecutive chunks overlap and every sentence appears in at least one chunk
    for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
        assert prev_chunk.metadata.end_char > next_chunk.metadata.start_char
        overlap_region = full_text[
            next_chunk.metadata.start_char : prev_chunk.metadata.end_char
        ]
        assert len(overlap_region) > 0
        assert overlap_region in prev_chunk.text
        assert overlap_region in next_chunk.text

    combined_chunks_text = " ".join(chunk.text for chunk in chunks)
    for sentence in sentences:
        assert sentence in combined_chunks_text


def test_chunk_multipage_preserves_exact_page_numbers() -> None:
    """Verify chunks keep accurate 1-based page numbers even with empty pages."""
    service = TextChunkingService(chunk_size=100, chunk_overlap=20)
    doc_id = str(uuid.uuid4())
    pages = [
        PageContent(page_number=1, text="First page policy clause.", char_count=25),
        PageContent(page_number=2, text="   ", char_count=3),
        PageContent(page_number=3, text="Third page audit clause.", char_count=24),
    ]

    chunks = service.chunk_pages(
        document_id=doc_id,
        filename="manual.pdf",
        pages=pages,
    )

    assert len(chunks) == 2
    assert chunks[0].metadata.page_number == 1
    assert chunks[0].metadata.chunk_index == 0
    assert chunks[1].metadata.page_number == 3
    assert chunks[1].metadata.chunk_index == 1


def test_pdf_upload_endpoint_returns_chunks_with_metadata(tmp_path: Path) -> None:
    """Verify uploading a multi-page sample PDF produces overlapping chunks."""
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text(
        (72, 72),
        "Section 1: All financial claims must reference an audited quarterly ledger. "
        "Section 2: Unverified claims are flagged for compliance review.",
    )
    page2 = doc.new_page()
    page2.insert_text(
        (72, 72),
        "Appendix A: Retention policy requires storing PDF hashes for seven years.",
    )
    pdf_bytes = doc.tobytes()
    doc.close()

    app = create_app()
    test_settings = Settings(
        upload_dir=tmp_path,
        max_upload_size_mb=1,
        chunk_size=90,
        chunk_overlap=20,
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    client = TestClient(app)

    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("compliance.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    payload = response.json()
    assert payload["chunk_count"] == len(payload["chunks"])
    assert payload["chunk_count"] >= 3
    assert payload["chunks"][0]["metadata"]["document_id"] == payload["document_id"]
    assert payload["chunks"][0]["metadata"]["filename"] == "compliance.pdf"
    assert payload["chunks"][0]["metadata"]["page_number"] == 1
    assert payload["chunks"][-1]["metadata"]["page_number"] == 2
