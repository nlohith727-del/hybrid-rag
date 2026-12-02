"""Pydantic schemas for grounded answer verification and claim-level reports."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from rag_engine.schemas.vector_store import HybridSearchHit

ClaimStatus = Literal["supported", "contradicted", "unsupported", "uncertain"]
OverallVerificationStatus = Literal[
    "verified",
    "partially_verified",
    "contradicted",
    "unverified",
    "insufficient_evidence",
]


class ClaimVerification(BaseModel):
    """Verification outcome and supporting/contradicting evidence for one claim."""

    claim: str = Field(description="Atomic factual claim extracted from the answer")
    status: ClaimStatus = Field(description="Claim-level verification outcome")
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Deterministic multi-signal confidence score (0.0 to 1.0)",
    )
    evidence: str | None = Field(
        default=None,
        description="Best matching retrieved passage excerpt",
    )
    source_document: str | None = Field(
        default=None,
        description="Source document filename",
    )
    document_id: str | None = Field(
        default=None,
        description="Source document UUID",
    )
    page_number: int | None = Field(
        default=None,
        ge=1,
        description="1-based source page number",
    )
    chunk_id: str | None = Field(
        default=None,
        description="Matched chunk UUID",
    )
    reason: str = Field(description="Transparent explanation of the verification decision")


class VerificationReport(BaseModel):
    """Structured verification report for a generated answer."""

    answer: str
    verification_status: OverallVerificationStatus
    overall_confidence: float = Field(ge=0.0, le=1.0)
    total_claims: int = Field(ge=0)
    supported_claims: list[ClaimVerification] = Field(default_factory=list)
    unsupported_claims: list[ClaimVerification] = Field(default_factory=list)
    contradictions: list[ClaimVerification] = Field(default_factory=list)
    uncertain_claims: list[ClaimVerification] = Field(default_factory=list)
    summary: str


class VerifyAnswerRequest(BaseModel):
    """Request payload for verifying any answer against retrieved or provided evidence."""

    answer: str = Field(min_length=1, description="Generated answer text to verify")
    query: str | None = Field(
        default=None,
        description="Optional query used to retrieve evidence if source_passages omitted",
    )
    source_passages: list[HybridSearchHit] | None = Field(
        default=None,
        description="Optional retrieved passages to verify directly against",
    )
    top_k: int = Field(default=5, ge=1, le=20)
    document_id: str | None = Field(default=None)
    filename: str | None = Field(default=None)
    collection: str | None = Field(default=None)
