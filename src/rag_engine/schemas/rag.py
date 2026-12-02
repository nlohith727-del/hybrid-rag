"""Pydantic schemas for end-to-end Retrieval-Augmented Generation (RAG)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from rag_engine.schemas.vector_store import HybridSearchHit
from rag_engine.schemas.verification import VerificationReport


class RAGQueryRequest(BaseModel):
    """Request payload for asking a grounded question over indexed documents."""

    query: str = Field(min_length=1, description="User question to answer")
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of hybrid passages to retrieve",
    )
    document_id: str | None = Field(
        default=None,
        description="Optional document UUID to scope retrieval",
    )
    filename: str | None = Field(
        default=None,
        description="Optional exact source filename filter",
    )
    collection: str | None = Field(
        default=None,
        description="Optional logical document collection filter",
    )
    dense_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    bm25_weight: float = Field(default=1.0, ge=0.0, le=10.0)


class SourceCitation(BaseModel):
    """Verified citation linking an answer claim to a retrieved source passage."""

    source_index: int = Field(ge=1, description="1-based [Source N] index in prompt")
    chunk_id: str
    document_id: str
    filename: str
    page_number: int = Field(ge=1)
    excerpt: str


class RAGQueryResponse(BaseModel):
    """Structured grounded RAG response with citations and retrieved passages."""

    query: str
    answer: str
    answered: bool = Field(
        description="True when supported by evidence, False when the system abstained"
    )
    abstention_reason: str | None = Field(
        default=None,
        description="Explanation when evidence is missing or insufficient",
    )
    citations: list[SourceCitation] = Field(default_factory=list)
    source_passages: list[HybridSearchHit] = Field(default_factory=list)
    verification: VerificationReport | None = Field(
        default=None,
        description="Automated claim-level verification report",
    )
    llm_provider: str
    llm_model: str
