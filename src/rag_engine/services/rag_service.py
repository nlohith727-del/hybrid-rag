"""End-to-end grounded RAG pipeline orchestrating retrieval, prompting, and citations."""

from __future__ import annotations

import re
from collections.abc import Sequence

from rag_engine.core.logging import get_logger
from rag_engine.schemas.rag import RAGQueryResponse, SourceCitation
from rag_engine.schemas.vector_store import HybridSearchHit
from rag_engine.schemas.verification import VerificationReport
from rag_engine.services.hybrid_search_service import HybridSearchService
from rag_engine.services.llm_service import LLMService
from rag_engine.services.prompt_builder import (
    ABSTENTION_MARKER,
    INSUFFICIENT_EVIDENCE_MESSAGE,
    RAG_SYSTEM_PROMPT,
    build_rag_context,
    build_rag_user_prompt,
)
from rag_engine.services.verification_service import AnswerVerificationService

logger = get_logger(__name__)

_CITATION_PATTERN = re.compile(r"\[Source\s+(\d+)\]", re.IGNORECASE)


class RAGPipelineService:
    """Grounded RAG orchestrator with evidence gating and citation verification."""

    def __init__(
        self,
        hybrid_search_service: HybridSearchService,
        llm_service: LLMService,
        min_dense_score: float = 0.35,
        min_bm25_score: float = 0.1,
        max_context_chars: int = 6000,
        require_citations: bool = True,
        verification_service: AnswerVerificationService | None = None,
    ) -> None:
        self._hybrid_search = hybrid_search_service
        self._llm_service = llm_service
        self._min_dense_score = min_dense_score
        self._min_bm25_score = min_bm25_score
        self._max_context_chars = max_context_chars
        self._require_citations = require_citations
        self._verification_service = verification_service

    def _has_sufficient_evidence(self, hits: Sequence[HybridSearchHit]) -> bool:
        """Check whether at least one retrieved passage clears relevance thresholds."""
        for hit in hits:
            dense_ok = (
                hit.dense_score is not None
                and hit.dense_score >= self._min_dense_score
            )
            bm25_ok = (
                hit.bm25_score is not None
                and hit.bm25_score >= self._min_bm25_score
            )
            if dense_ok or bm25_ok:
                return True
        return False

    @staticmethod
    def _extract_verified_citations(
        answer_text: str,
        included_hits: Sequence[HybridSearchHit],
    ) -> list[SourceCitation]:
        """Extract deduplicated citations that correspond to actual prompt sources."""
        citations: list[SourceCitation] = []
        seen_indices: set[int] = set()

        for match in _CITATION_PATTERN.finditer(answer_text):
            idx = int(match.group(1))
            if idx < 1 or idx > len(included_hits) or idx in seen_indices:
                continue
            seen_indices.add(idx)
            hit = included_hits[idx - 1]
            excerpt = hit.text[:220] + ("..." if len(hit.text) > 220 else "")
            citations.append(
                SourceCitation(
                    source_index=idx,
                    chunk_id=hit.chunk_id,
                    document_id=hit.document_id,
                    filename=hit.filename,
                    page_number=hit.page_number,
                    excerpt=excerpt,
                )
            )
        return citations

    def answer_question(
        self,
        query: str,
        top_k: int = 5,
        document_id: str | None = None,
        filename: str | None = None,
        collection: str | None = None,
        allowed_document_ids: set[str] | None = None,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> RAGQueryResponse:
        """Retrieve relevant chunks, construct a grounded prompt, and generate an answer."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query cannot be empty.")

        hits = self._hybrid_search.search(
            query=cleaned_query,
            limit=top_k,
            document_id=document_id,
            filename=filename,
            collection=collection,
            allowed_document_ids=allowed_document_ids,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
        )

        if not hits:
            logger.info("RAG abstained (no retrieved hits) for query=%r", cleaned_query)
            return RAGQueryResponse(
                query=cleaned_query,
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                answered=False,
                abstention_reason="No matching passages were found in the indexed documents.",
                citations=[],
                source_passages=[],
                llm_provider=self._llm_service.provider_name,
                llm_model=self._llm_service.model_name,
            )

        if not self._has_sufficient_evidence(hits):
            logger.info(
                "RAG abstained (insufficient evidence score) for query=%r",
                cleaned_query,
            )
            return RAGQueryResponse(
                query=cleaned_query,
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                answered=False,
                abstention_reason=(
                    "Retrieved passages did not meet minimum semantic or keyword "
                    "evidence thresholds."
                ),
                citations=[],
                source_passages=list(hits),
                llm_provider=self._llm_service.provider_name,
                llm_model=self._llm_service.model_name,
            )

        formatted_context, included_hits, _ = build_rag_context(
            hits,
            max_context_chars=self._max_context_chars,
        )
        user_prompt = build_rag_user_prompt(cleaned_query, formatted_context)
        raw_answer = self._llm_service.generate_grounded_answer(
            system_prompt=RAG_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        if ABSTENTION_MARKER in raw_answer.upper():
            logger.info("LLM abstained with INSUFFICIENT_EVIDENCE for query=%r", cleaned_query)
            return RAGQueryResponse(
                query=cleaned_query,
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                answered=False,
                abstention_reason="Insufficient evidence in retrieved passages to answer reliably.",
                citations=[],
                source_passages=included_hits,
                llm_provider=self._llm_service.provider_name,
                llm_model=self._llm_service.model_name,
            )

        citations = self._extract_verified_citations(raw_answer, included_hits)
        if self._require_citations and not citations:
            logger.warning(
                "Blocked ungrounded LLM response lacking valid [Source N] citations for query=%r",
                cleaned_query,
            )
            return RAGQueryResponse(
                query=cleaned_query,
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                answered=False,
                abstention_reason=(
                    "Generated response did not include verifiable [Source N] citations."
                ),
                citations=[],
                source_passages=included_hits,
                llm_provider=self._llm_service.provider_name,
                llm_model=self._llm_service.model_name,
            )

        logger.info(
            "RAG answered query=%r with %d verified citations",
            cleaned_query,
            len(citations),
        )
        verification_report: VerificationReport | None = None
        if self._verification_service is not None:
            verification_report = self._verification_service.verify_answer(
                answer=raw_answer,
                passages=included_hits,
            )

        return RAGQueryResponse(
            query=cleaned_query,
            answer=raw_answer,
            answered=True,
            abstention_reason=None,
            citations=citations,
            source_passages=included_hits,
            verification=verification_report,
            llm_provider=self._llm_service.provider_name,
            llm_model=self._llm_service.model_name,
        )
