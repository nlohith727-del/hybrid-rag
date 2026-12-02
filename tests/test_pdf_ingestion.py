"""Unit and API tests for Phase 4 PDF ingestion and extraction."""

from __future__ import annotations

import uuid
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from rag_engine.core.config import Settings, get_settings
from rag_engine.main import create_app

pytestmark = pytest.mark.api


def _build_pdf_bytes(page_texts: list[str]) -> bytes:
    """Generate an in-memory PDF document with one page per text entry."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _create_test_client(upload_dir: Path, max_upload_size_mb: int = 1) -> TestClient:
    """Create a TestClient with isolated upload settings."""
    app = create_app()
    test_settings = Settings(
        upload_dir=upload_dir,
        max_upload_size_mb=max_upload_size_mb,
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    return TestClient(app)


def test_upload_valid_multipage_pdf(tmp_path: Path) -> None:
    """Verify a valid multi-page PDF is extracted with page numbers and saved safely."""
    client = _create_test_client(upload_dir=tmp_path)
    pdf_bytes = _build_pdf_bytes(
        [
            "Enterprise Hybrid RAG overview on page one.",
            "Document verification rules on page two.",
        ]
    )

    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("policy.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    payload = response.json()

    # Valid UUID4 document ID
    parsed_id = uuid.UUID(payload["document_id"], version=4)
    assert str(parsed_id) == payload["document_id"]

    assert payload["filename"] == "policy.pdf"
    assert payload["file_size_bytes"] == len(pdf_bytes)
    assert payload["page_count"] == 2
    assert payload["pages"][0]["page_number"] == 1
    assert "Enterprise Hybrid RAG" in payload["pages"][0]["text"]
    assert payload["pages"][1]["page_number"] == 2
    assert "Document verification rules" in payload["pages"][1]["text"]
    assert payload["total_characters"] == (
        payload["pages"][0]["char_count"] + payload["pages"][1]["char_count"]
    )

    saved_file = tmp_path / f"{payload['document_id']}.pdf"
    assert saved_file.exists()
    assert saved_file.read_bytes() == pdf_bytes


def test_upload_invalid_corrupted_pdf(tmp_path: Path) -> None:
    """Verify corrupted bytes with a .pdf extension return 422 and are not saved."""
    client = _create_test_client(upload_dir=tmp_path)

    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("broken.pdf", b"not-a-real-pdf-stream", "application/pdf")},
    )

    assert response.status_code == 422
    assert "Invalid or unreadable PDF" in response.json()["detail"]
    assert list(tmp_path.iterdir()) == []


def test_upload_zero_byte_empty_pdf(tmp_path: Path) -> None:
    """Verify a 0-byte PDF returns 422 and is not saved."""
    client = _create_test_client(upload_dir=tmp_path)

    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )

    assert response.status_code == 422
    assert "empty" in response.json()["detail"].lower()
    assert list(tmp_path.iterdir()) == []


def test_upload_blank_or_scanned_pdf_without_text(tmp_path: Path) -> None:
    """Verify a PDF with pages but no extractable text returns 422."""
    client = _create_test_client(upload_dir=tmp_path)
    blank_pdf = _build_pdf_bytes([""])

    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("scanned_or_blank.pdf", blank_pdf, "application/pdf")},
    )

    assert response.status_code == 422
    assert "no extractable text" in response.json()["detail"].lower()
    assert list(tmp_path.iterdir()) == []


def test_upload_unsupported_file_type(tmp_path: Path) -> None:
    """Verify non-PDF file extensions return 415 Unsupported Media Type."""
    client = _create_test_client(upload_dir=tmp_path)

    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", b"plain text content", "text/plain")},
    )

    assert response.status_code == 415
    assert "only .pdf files are allowed" in response.json()["detail"].lower()
    assert list(tmp_path.iterdir()) == []


def test_upload_oversized_pdf(tmp_path: Path) -> None:
    """Verify files exceeding MAX_UPLOAD_SIZE_MB return 413 Content Too Large."""
    client = _create_test_client(upload_dir=tmp_path, max_upload_size_mb=1)
    oversized_bytes = b"%PDF-1.4\n" + (b"0" * (1024 * 1024 + 64))

    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("huge.pdf", oversized_bytes, "application/pdf")},
    )

    assert response.status_code == 413
    assert "exceeds the maximum allowed limit" in response.json()["detail"].lower()
    assert list(tmp_path.iterdir()) == []


def test_upload_sanitizes_path_traversal_filename(tmp_path: Path) -> None:
    """Verify directory traversal characters are stripped from uploaded filenames."""
    client = _create_test_client(upload_dir=tmp_path)
    pdf_bytes = _build_pdf_bytes(["Safe storage test."])

    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("../../evil/report.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    payload = response.json()
    assert payload["filename"] == "report.pdf"
    saved_file = tmp_path / f"{payload['document_id']}.pdf"
    assert saved_file.exists()
