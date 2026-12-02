"""Unit, API, and evaluation tests for Phase 10 Answer Verification Engine."""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient

from rag_engine.api.routes.vectors import get_configured_embedding_service
from rag_engine.main import create_app
from rag_engine.schemas.vector_store import HybridSearchHit
from rag_engine.services.embedding_service import EmbeddingService
from rag_engine.services.verification_service import (
    AnswerVerificationService,
    extract_claims,
)

pytestmark = pytest.mark.unit


def _hit(
    filename: str,
    page_number: int,
    text: str,
    chunk_index: int = 0,
) -> HybridSearchHit:
    """Build a HybridSearchHit fixture with provenance metadata."""
    return HybridSearchHit(
        chunk_id=str(uuid.uuid4()),
        rrf_score=0.032,
        text=text,
        document_id=str(uuid.uuid4()),
        filename=filename,
        page_number=page_number,
        chunk_index=chunk_index,
        dense_rank=1,
        dense_score=0.82,
    )


def test_extract_claims_preserves_decimals_codes_and_abbreviations() -> None:
    """Verify claim splitter keeps decimals, titles, and codes intact."""
    answer = (
        "The enterprise SLA guarantees 99.95% uptime [Source 1]. "
        "Dr. Arjun Mehta approved invoice INV-2026-0089 [Source 2]."
    )
    claims = extract_claims(answer)

    assert len(claims) == 2
    assert "99.95% uptime" in claims[0]
    assert "[Source" not in claims[0]
    assert "Dr. Arjun Mehta approved invoice INV-2026-0089." == claims[1]


def test_verifier_detects_supported_claims_and_paraphrases() -> None:
    """Verify supported claims return verified status, evidence, and page numbers."""
    embedding_service = EmbeddingService(
        model_name="BAAI/bge-small-en-v1.5",
        expected_dimension=384,
    )
    verifier = AnswerVerificationService(embedding_service=embedding_service)
    passages = [
        _hit(
            "sla.pdf",
            2,
            "Enterprise SLA guarantees 99.95% uptime for document queries.",
        ),
        _hit(
            "security.pdf",
            5,
            "Staff must rotate single sign-on credentials every ninety days.",
        ),
    ]

    answer = (
        "The enterprise SLA guarantees 99.95% uptime for document queries [Source 1]. "
        "Employees must change single sign-on credentials every 90 days [Source 2]."
    )
    report = verifier.verify_answer(answer, passages)

    assert report.verification_status == "verified"
    assert report.total_claims == 2
    assert len(report.supported_claims) == 2
    assert report.unsupported_claims == []
    assert report.contradictions == []
    assert report.supported_claims[0].source_document == "sla.pdf"
    assert report.supported_claims[0].page_number == 2
    assert report.supported_claims[1].source_document == "security.pdf"
    assert report.supported_claims[1].page_number == 5
    assert report.overall_confidence >= 0.7


def test_verifier_detects_mixed_supported_and_unsupported_claims() -> None:
    """Verify mixed grounded + fabricated claims yield partially_verified."""
    verifier = AnswerVerificationService()
    passages = [
        _hit(
            "runbook.pdf",
            4,
            "Incident code ERR-4042 occurs when Qdrant port 6333 is unreachable.",
        )
    ]

    answer = (
        "Incident code ERR-4042 occurs when Qdrant port 6333 is unreachable. "
        "The headquarters cafeteria serves tacos every Friday afternoon."
    )
    report = verifier.verify_answer(answer, passages)

    assert report.verification_status == "partially_verified"
    assert len(report.supported_claims) == 1
    assert len(report.unsupported_claims) == 1
    assert report.supported_claims[0].page_number == 4
    assert "cafeteria" in report.unsupported_claims[0].claim


def test_verifier_detects_numeric_negation_and_code_contradictions() -> None:
    """Verify deterministic contradiction detection catches subtle factual flips."""
    embedding_service = EmbeddingService(
        model_name="BAAI/bge-small-en-v1.5",
        expected_dimension=384,
    )
    verifier = AnswerVerificationService(embedding_service=embedding_service)
    passages = [
        _hit("sla.pdf", 2, "Enterprise SLA guarantees 99.95% uptime."),
        _hit(
            "security.pdf",
            3,
            "Critical recovery token SEC-9981 must never be logged.",
        ),
        _hit(
            "runbook.pdf",
            7,
            "Incident code ERR-4042 triggers when Qdrant port 6333 fails.",
        ),
    ]

    # 1. Numeric contradiction (99.99% vs 99.95%)
    num_report = verifier.verify_answer(
        "Enterprise SLA guarantees 99.99% uptime.", passages
    )
    assert num_report.verification_status == "contradicted"
    assert len(num_report.contradictions) == 1
    assert num_report.contradictions[0].page_number == 2
    assert "99.99" in num_report.contradictions[0].reason

    # 2. Polarity / negation flip (must be logged vs must never be logged)
    neg_report = verifier.verify_answer(
        "Critical recovery token SEC-9981 must be logged.", passages
    )
    assert neg_report.verification_status == "contradicted"
    assert len(neg_report.contradictions) == 1
    assert neg_report.contradictions[0].page_number == 3

    # 3. Identifier contradiction (ERR-4043 vs ERR-4042)
    code_report = verifier.verify_answer(
        "Incident code ERR-4043 triggers when Qdrant port 6333 fails.", passages
    )
    assert code_report.verification_status == "contradicted"
    assert len(code_report.contradictions) == 1
    assert code_report.contradictions[0].page_number == 7


def test_verifier_handles_uncertain_incomplete_evidence() -> None:
    """Verify ungrounded numbers on a related topic are marked uncertain, not verified."""
    verifier = AnswerVerificationService()
    passages = [
        _hit("sla.pdf", 1, "The enterprise SLA guarantees high service availability.")
    ]

    report = verifier.verify_answer(
        "The enterprise SLA guarantees 99.95% service availability.",
        passages,
    )
    assert report.verification_status == "insufficient_evidence"
    assert len(report.uncertain_claims) == 1
    assert report.supported_claims == []


def test_verify_api_endpoint_and_benchmark_accuracy() -> None:
    """Verify POST /api/v1/verify and measure verifier classification accuracy."""
    embedding_service = EmbeddingService(
        model_name="BAAI/bge-small-en-v1.5",
        expected_dimension=384,
    )
    app = create_app()
    app.dependency_overrides[get_configured_embedding_service] = lambda: embedding_service
    client = TestClient(app)

    passages = [
        _hit(
            "governance.pdf",
            1,
            "Quarterly financial audits must be signed by the chief compliance officer.",
        ).model_dump(),
        _hit(
            "security.pdf",
            3,
            "Recovery tokens must never be stored in plain text logs.",
        ).model_dump(),
    ]

    labeled_cases = [
        (
            "Quarterly financial audits must be signed by the chief compliance officer.",
            "verified",
        ),
        (
            "Recovery tokens must be stored in plain text logs.",
            "contradicted",
        ),
        (
            "The corporate jet fleet departs from Terminal B.",
            "unverified",
        ),
    ]

    correct = 0
    for answer_text, expected_status in labeled_cases:
        resp = client.post(
            "/api/v1/verify",
            json={"answer": answer_text, "source_passages": passages},
        )
        assert resp.status_code == 200
        data = resp.json()
        if data["verification_status"] == expected_status:
            correct += 1

    accuracy = correct / len(labeled_cases)
    assert accuracy == 1.0
