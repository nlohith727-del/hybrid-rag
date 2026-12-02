"""Tests for the Phase 13 web frontend UI and Source Document Viewer endpoints."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from rag_engine.core.config import Settings, get_settings
from rag_engine.main import create_app

pytestmark = pytest.mark.api


def _make_multipage_pdf() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Page one executive summary.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Page two verification appendix.")
    data = doc.tobytes()
    doc.close()
    return data


def test_frontend_html_and_static_assets_served(tmp_path: Path) -> None:
    """Verify /ui serves the enterprise dashboard HTML and modular JS/CSS assets."""
    app = create_app()
    test_settings = Settings(
        upload_dir=tmp_path / "uploads",
        registry_db_path=tmp_path / "registry.db",
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    client = TestClient(app)

    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.json()["ui"] == "/ui"

    ui_resp = client.get("/ui/")
    assert ui_resp.status_code == 200
    assert "text/html" in ui_resp.headers["content-type"]
    html = ui_resp.text
    for expected in (
        "Dashboard",
        "PDF Upload",
        "Document Library",
        "Hybrid Search",
        "Grounded Chat",
        "Answer Verifier",
        "Source Document Viewer",
    ):
        assert expected in html

    for asset_path in (
        "/ui/css/styles.css",
        "/ui/js/api.js",
        "/ui/js/renderers.js",
        "/ui/js/app.js",
    ):
        asset_resp = client.get(asset_path)
        assert asset_resp.status_code == 200


def test_document_pages_and_file_endpoints_enforce_acl(tmp_path: Path) -> None:
    """Verify /pages and /file serve authorized viewers and block unauthorized users."""
    app = create_app()
    test_settings = Settings(
        upload_dir=tmp_path / "uploads",
        registry_db_path=tmp_path / "registry.db",
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    client = TestClient(app)

    alice_headers = {"X-User-Id": "alice", "X-User-Roles": "finance"}
    bob_headers = {"X-User-Id": "bob", "X-User-Roles": "engineering"}

    upload_resp = client.post(
        "/api/v1/documents/upload",
        headers=alice_headers,
        data={"collection": "finance", "allowed_roles": "finance"},
        files={"file": ("viewer_test.pdf", _make_multipage_pdf(), "application/pdf")},
    )
    assert upload_resp.status_code == 201
    doc_id = upload_resp.json()["document_id"]

    # Authorized user views page-by-page text and raw PDF
    pages_ok = client.get(f"/api/v1/documents/{doc_id}/pages", headers=alice_headers)
    assert pages_ok.status_code == 200
    pages_data = pages_ok.json()
    assert pages_data["page_count"] == 2
    assert pages_data["pages"][0]["page_number"] == 1
    assert "Page one executive summary" in pages_data["pages"][0]["text"]
    assert pages_data["pages"][1]["page_number"] == 2
    assert "Page two verification appendix" in pages_data["pages"][1]["text"]

    file_ok = client.get(f"/api/v1/documents/{doc_id}/file", headers=alice_headers)
    assert file_ok.status_code == 200
    assert file_ok.headers["content-type"] == "application/pdf"
    assert file_ok.content.startswith(b"%PDF-")

    # Unauthorized user is blocked with 403 Forbidden
    assert client.get(f"/api/v1/documents/{doc_id}/pages", headers=bob_headers).status_code == 403
    assert client.get(f"/api/v1/documents/{doc_id}/file", headers=bob_headers).status_code == 403
