"""Retrieval, RAG quality, and verification accuracy evaluation utilities."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, Field

from rag_engine.schemas.rag import SourceCitation
from rag_engine.schemas.vector_store import HybridSearchHit
from rag_engine.schemas.verification import (
    OverallVerificationStatus,
    VerificationReport,
)
from rag_engine.services.bm25_service import BM25SearchService
from rag_engine.services.embedding_service import EmbeddingService
from rag_engine.services.hybrid_search_service import HybridSearchService
from rag_engine.services.vector_store_service import QdrantVectorStoreService
from rag_engine.services.verification_service import (
    AnswerVerificationService,
    _cosine_similarity,
)


@dataclass(frozen=True)
class EvaluationQuery:
    """Single labeled query in a retrieval evaluation dataset."""

    query: str
    relevant_chunk_ids: set[str]
    category: str = "general"


@dataclass(frozen=True)
class RAGEvaluationCase:
    """Labeled end-to-end RAG evaluation sample."""

    question: str
    expected_answer: str
    relevant_chunk_ids: set[str]
    expected_filename: str
    expected_pages: set[int]
    should_answer: bool = True
    category: str = "general"


@dataclass(frozen=True)
class VerificationEvalCase:
    """Labeled answer-verification benchmark case."""

    answer: str
    source_passages: Sequence[HybridSearchHit]
    expected_status: OverallVerificationStatus


class RetrieverMetrics(BaseModel):
    """Aggregated retrieval quality metrics for one retriever."""

    retriever: str
    k: int = Field(ge=1)
    total_queries: int = Field(ge=1)
    recall_at_k: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)


class RetrievalComparisonReport(BaseModel):
    """Side-by-side comparison of Dense, BM25, and Hybrid retrieval."""

    k: int = Field(ge=1)
    dense: RetrieverMetrics
    bm25: RetrieverMetrics
    hybrid: RetrieverMetrics


class WeakRetrievalCase(BaseModel):
    """Diagnostic record describing a query with suboptimal retrieval."""

    query: str
    category: str
    recall_at_k: float
    reciprocal_rank: float
    missing_chunk_ids: list[str]
    retrieved_chunk_ids: list[str]
    suggested_action: str


class RAGBenchmarkReport(BaseModel):
    """Aggregated end-to-end RAG and Verification quality report."""

    k: int = Field(ge=1)
    total_questions: int = Field(ge=1)
    recall_at_k: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)
    answer_relevance: float = Field(ge=0.0, le=1.0)
    faithfulness: float = Field(ge=0.0, le=1.0)
    citation_correctness: float = Field(ge=0.0, le=1.0)
    verification_accuracy: float = Field(ge=0.0, le=1.0)
    weak_cases: list[WeakRetrievalCase] = Field(default_factory=list)


def compute_recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Compute Recall@k for one query."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if not relevant_ids:
        raise ValueError("relevant_ids must not be empty.")

    top_k = list(retrieved_ids)[:k]
    hits = sum(1 for chunk_id in top_k if chunk_id in relevant_ids)
    return hits / len(relevant_ids)


def compute_reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Compute Reciprocal Rank (1 / rank of first relevant hit) within top k."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if not relevant_ids:
        raise ValueError("relevant_ids must not be empty.")

    for rank, chunk_id in enumerate(list(retrieved_ids)[:k], start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def evaluate_retriever(
    retriever_name: str,
    dataset: Sequence[EvaluationQuery],
    search_fn: Callable[[str, int], Sequence[str]],
    k: int = 3,
) -> RetrieverMetrics:
    """Evaluate a retriever over a labeled query dataset using Recall@k and MRR."""
    if not dataset:
        raise ValueError("Evaluation dataset must not be empty.")
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    total_recall = 0.0
    total_rr = 0.0

    for item in dataset:
        retrieved_ids = list(search_fn(item.query, k))
        total_recall += compute_recall_at_k(retrieved_ids, item.relevant_chunk_ids, k)
        total_rr += compute_reciprocal_rank(retrieved_ids, item.relevant_chunk_ids, k)

    count = len(dataset)
    return RetrieverMetrics(
        retriever=retriever_name,
        k=k,
        total_queries=count,
        recall_at_k=round(total_recall / count, 4),
        mrr=round(total_rr / count, 4),
    )


def compare_retrievers(
    dataset: Sequence[EvaluationQuery],
    embedding_service: EmbeddingService,
    vector_store: QdrantVectorStoreService,
    bm25_service: BM25SearchService,
    hybrid_service: HybridSearchService,
    k: int = 3,
) -> RetrievalComparisonReport:
    """Run Dense, BM25, and Hybrid retrieval on the exact same queries and compare."""

    def _dense_search(query: str, limit: int) -> list[str]:
        query_vec = embedding_service.embed_query(query)
        return [hit.chunk_id for hit in vector_store.search(query_vec, limit=limit)]

    def _bm25_search(query: str, limit: int) -> list[str]:
        return [hit.chunk_id for hit in bm25_service.search(query, limit=limit)]

    def _hybrid_search(query: str, limit: int) -> list[str]:
        return [hit.chunk_id for hit in hybrid_service.search(query, limit=limit)]

    return RetrievalComparisonReport(
        k=k,
        dense=evaluate_retriever("dense", dataset, _dense_search, k=k),
        bm25=evaluate_retriever("bm25", dataset, _bm25_search, k=k),
        hybrid=evaluate_retriever("hybrid_rrf", dataset, _hybrid_search, k=k),
    )


def compute_answer_relevance(
    generated_answer: str,
    expected_answer: str,
    answered: bool,
    should_answer: bool,
    embedding_service: EmbeddingService,
) -> float:
    """Measure semantic similarity between generated and expected answers."""
    if not should_answer:
        return 1.0 if not answered else 0.0
    if not answered or not generated_answer.strip():
        return 0.0

    vectors = embedding_service.embed_texts([generated_answer, expected_answer])
    sim = _cosine_similarity(vectors[0], vectors[1])
    return round(max(0.0, min(1.0, sim)), 4)


def compute_faithfulness(
    report: VerificationReport | None,
    answered: bool,
    should_answer: bool,
) -> float:
    """Measure fraction of answer claims supported by retrieved passages."""
    if not should_answer:
        return 1.0 if not answered else 0.0
    if not answered or report is None or report.total_claims == 0:
        return 0.0

    return round(len(report.supported_claims) / report.total_claims, 4)


def compute_citation_correctness(
    citations: Sequence[SourceCitation],
    expected_filename: str,
    expected_pages: set[int],
    answered: bool,
    should_answer: bool,
) -> float:
    """Measure precision of cited source documents and page numbers."""
    if not should_answer:
        return 1.0 if (not answered and not citations) else 0.0
    if not answered or not citations:
        return 0.0

    valid_hits = sum(
        1
        for cit in citations
        if cit.filename == expected_filename and cit.page_number in expected_pages
    )
    return round(valid_hits / len(citations), 4)


def evaluate_verification_accuracy(
    cases: Sequence[VerificationEvalCase],
    verifier: AnswerVerificationService,
) -> float:
    """Compute overall accuracy of AnswerVerificationService on labeled cases."""
    if not cases:
        raise ValueError("Verification evaluation cases must not be empty.")

    correct = 0
    for case in cases:
        report = verifier.verify_answer(case.answer, case.source_passages)
        if report.verification_status == case.expected_status:
            correct += 1
    return round(correct / len(cases), 4)


def diagnose_weak_retrieval(
    dataset: Sequence[EvaluationQuery],
    search_fn: Callable[[str, int], Sequence[str]],
    k: int = 3,
) -> list[WeakRetrievalCase]:
    """Identify queries where Recall@k < 1.0 or Reciprocal Rank < 0.5."""
    weak_cases: list[WeakRetrievalCase] = []
    for item in dataset:
        retrieved = list(search_fn(item.query, k))
        recall = compute_recall_at_k(retrieved, item.relevant_chunk_ids, k)
        rr = compute_reciprocal_rank(retrieved, item.relevant_chunk_ids, k)
        if recall < 1.0 or rr < 0.5:
            missing = sorted(item.relevant_chunk_ids - set(retrieved[:k]))
            action = (
                "Increase candidate_multiplier or adjust BM25/Dense RRF weights."
                if item.category in {"exact_code", "hybrid"}
                else "Inspect chunk boundaries/overlap or add domain synonyms."
            )
            weak_cases.append(
                WeakRetrievalCase(
                    query=item.query,
                    category=item.category,
                    recall_at_k=round(recall, 4),
                    reciprocal_rank=round(rr, 4),
                    missing_chunk_ids=missing,
                    retrieved_chunk_ids=retrieved[:k],
                    suggested_action=action,
                )
            )
    return weak_cases
