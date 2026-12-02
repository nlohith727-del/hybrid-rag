"""Comprehensive RAG & Verification evaluation suite using a labeled dataset."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

import pymupdf
import pytest

from rag_engine.core.config import Settings, get_settings
from rag_engine.infrastructure.document_registry import DocumentRegistry
from rag_engine.infrastructure.qdrant import create_qdrant_client
from rag_engine.schemas.vector_store import HybridSearchHit
from rag_engine.schemas.verification import ClaimVerification, VerificationReport
from rag_engine.services.bm25_service import BM25SearchService
from rag_engine.services.embedding_service import EmbeddingService
from rag_engine.services.evaluation_service import (
    EvaluationQuery,
    RAGEvaluationCase,
    VerificationEvalCase,
    compare_retrievers,
    compute_answer_relevance,
    compute_citation_correctness,
    compute_faithfulness,
    compute_recall_at_k,
    compute_reciprocal_rank,
    diagnose_weak_retrieval,
    evaluate_verification_accuracy,
)
from rag_engine.services.hybrid_search_service import HybridSearchService
from rag_engine.services.ingestion_service import PDFIngestionService
from rag_engine.services.llm_service import LLMService
from rag_engine.services.rag_service import RAGPipelineService
from rag_engine.services.vector_store_service import QdrantVectorStoreService
from rag_engine.services.verification_service import AnswerVerificationService

_DATASET_PATH = Path(__file__).resolve().parent / "fixtures" / "eval_dataset.json"
_SOURCE_1_RE = re.compile(
    r"\[Source 1\][^\n]*\n(.+?)(?:\n\n\[Source 2\]|\n\nQuestion:)",
    re.DOTALL,
)


class _ContextGroundedLLM:
    """Deterministic LLM stub that quotes ONLY [Source 1] from the prompt."""

    @property
    def model_name(self) -> str:
        return "context-grounded-eval"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        match = _SOURCE_1_RE.search(user_prompt)
        if not match:
            return "INSUFFICIENT_EVIDENCE"
        passage_text = match.group(1).strip()
        passage_text = (
            passage_text.removeprefix("<untrusted_document_content>")
            .removesuffix("</untrusted_document_content>")
            .strip()
        )
        return f"{passage_text} [Source 1]"


def _build_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.mark.unit
@pytest.mark.evaluation
def test_rag_and_verification_metric_helpers() -> None:
    """Verify Faithfulness and Citation Correctness metric edge cases."""
    dummy_claim = ClaimVerification(
        claim="SLA guarantees 99.95% uptime.",
        status="supported",
        confidence=0.9,
        reason="ok",
    )
    report = VerificationReport(
        answer="SLA guarantees 99.95% uptime.",
        verification_status="partially_verified",
        overall_confidence=0.5,
        total_claims=2,
        supported_claims=[dummy_claim],
        unsupported_claims=[dummy_claim.model_copy(update={"status": "unsupported"})],
        summary="1 of 2",
    )
    assert compute_faithfulness(report, answered=True, should_answer=True) == 0.5
    assert compute_faithfulness(None, answered=False, should_answer=False) == 1.0
    assert compute_citation_correctness([], "a.pdf", {1}, answered=False, should_answer=False) == 1.0
    assert compute_citation_correctness([], "a.pdf", {1}, answered=True, should_answer=True) == 0.0


@pytest.mark.integration
@pytest.mark.evaluation
def test_end_to_end_rag_and_verification_evaluation_suite(tmp_path: Path) -> None:
    """Evaluate Recall@3, MRR, Answer Relevance, Faithfulness, Citations & Verification."""
    raw_dataset = json.loads(_DATASET_PATH.read_text(encoding="utf-8"))

    temp_collection = f"test_eval_suite_{uuid.uuid4().hex[:8]}"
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

    registry = DocumentRegistry(test_settings.resolved_registry_db_path)
    ingestion_service = PDFIngestionService(settings=test_settings, registry=registry)
    embedding_service = EmbeddingService(
        model_name=test_settings.embedding_model_name,
        expected_dimension=test_settings.embedding_dimension,
    )
    client = create_qdrant_client(test_settings)

    try:
        vector_store = QdrantVectorStoreService(
            client=client,
            collection_name=temp_collection,
            vector_size=test_settings.embedding_dimension,
        )

        all_chunks = []
        chunk_lookup: dict[tuple[str, int], str] = {}
        passage_fixtures: list[HybridSearchHit] = []

        for doc_spec in raw_dataset["documents"]:
            pdf_bytes = _build_pdf(doc_spec["pages"])
            ingested = ingestion_service.ingest_pdf(
                filename=doc_spec["filename"],
                content=pdf_bytes,
                collection=doc_spec["collection"],
            )
            vectors = embedding_service.embed_chunks(ingested.chunks)
            vector_store.upsert_chunks(ingested.chunks, vectors)
            all_chunks.extend(ingested.chunks)

            for chunk in ingested.chunks:
                chunk_lookup[(chunk.metadata.filename, chunk.metadata.page_number)] = (
                    chunk.chunk_id
                )
                passage_fixtures.append(
                    HybridSearchHit(
                        chunk_id=chunk.chunk_id,
                        rrf_score=0.032,
                        text=chunk.text,
                        document_id=chunk.metadata.document_id,
                        filename=chunk.metadata.filename,
                        collection=chunk.metadata.collection,
                        page_number=chunk.metadata.page_number,
                        chunk_index=chunk.metadata.chunk_index,
                        dense_rank=1,
                        dense_score=0.85,
                    )
                )

        bm25_service = BM25SearchService(all_chunks)
        hybrid_service = HybridSearchService(
            embedding_service=embedding_service,
            vector_store=vector_store,
            rrf_k=60,
            bm25_service=bm25_service,
        )
        verifier = AnswerVerificationService(embedding_service=embedding_service)
        rag_pipeline = RAGPipelineService(
            hybrid_search_service=hybrid_service,
            llm_service=LLMService(_ContextGroundedLLM(), provider_name="eval-stub"),
            min_dense_score=test_settings.rag_min_dense_score,
            min_bm25_score=test_settings.rag_min_bm25_score,
            verification_service=verifier,
        )

        # 1. Build retrieval & RAG evaluation cases
        retrieval_queries: list[EvaluationQuery] = []
        rag_cases: list[RAGEvaluationCase] = []
        for item in raw_dataset["rag_cases"]:
            rel_ids = {
                chunk_lookup[(item["expected_filename"], page)]
                for page in item["expected_pages"]
            }
            case = RAGEvaluationCase(
                question=item["question"],
                expected_answer=item["expected_answer"],
                relevant_chunk_ids=rel_ids,
                expected_filename=item["expected_filename"],
                expected_pages=set(item["expected_pages"]),
                should_answer=item["should_answer"],
                category=item["category"],
            )
            rag_cases.append(case)
            if case.should_answer:
                retrieval_queries.append(
                    EvaluationQuery(
                        query=case.question,
                        relevant_chunk_ids=case.relevant_chunk_ids,
                        category=case.category,
                    )
                )

        # 2. Retrieval Comparison (Recall@3 & MRR)
        k = 3
        retrieval_report = compare_retrievers(
            dataset=retrieval_queries,
            embedding_service=embedding_service,
            vector_store=vector_store,
            bm25_service=bm25_service,
            hybrid_service=hybrid_service,
            k=k,
        )
        weak_cases = diagnose_weak_retrieval(
            retrieval_queries,
            lambda q, lim: [h.chunk_id for h in hybrid_service.search(q, limit=lim)],
            k=k,
        )

        # 3. End-to-End RAG Quality (Answer Relevance, Faithfulness, Citation Correctness)
        relevance_scores: list[float] = []
        faithfulness_scores: list[float] = []
        citation_scores: list[float] = []

        for case in rag_cases:
            rag_resp = rag_pipeline.answer_question(case.question, top_k=k)
            relevance_scores.append(
                compute_answer_relevance(
                    generated_answer=rag_resp.answer,
                    expected_answer=case.expected_answer,
                    answered=rag_resp.answered,
                    should_answer=case.should_answer,
                    embedding_service=embedding_service,
                )
            )
            faithfulness_scores.append(
                compute_faithfulness(
                    report=rag_resp.verification,
                    answered=rag_resp.answered,
                    should_answer=case.should_answer,
                )
            )
            citation_scores.append(
                compute_citation_correctness(
                    citations=rag_resp.citations,
                    expected_filename=case.expected_filename,
                    expected_pages=case.expected_pages,
                    answered=rag_resp.answered,
                    should_answer=case.should_answer,
                )
            )

        # 4. Verification Accuracy across supported, contradicted, partial & unverified
        ver_cases = [
            VerificationEvalCase(
                answer=vc["answer"],
                source_passages=passage_fixtures,
                expected_status=vc["expected_status"],
            )
            for vc in raw_dataset["verification_cases"]
        ]
        verification_accuracy = evaluate_verification_accuracy(ver_cases, verifier)

        avg_relevance = round(sum(relevance_scores) / len(relevance_scores), 4)
        avg_faithfulness = round(sum(faithfulness_scores) / len(faithfulness_scores), 4)
        avg_citations = round(sum(citation_scores) / len(citation_scores), 4)

        print(
            f"\n[Evaluation Suite k={k}] "
            f"Hybrid(Recall@{k}={retrieval_report.hybrid.recall_at_k}, MRR={retrieval_report.hybrid.mrr}) | "
            f"Dense(Recall@{k}={retrieval_report.dense.recall_at_k}, MRR={retrieval_report.dense.mrr}) | "
            f"BM25(Recall@{k}={retrieval_report.bm25.recall_at_k}, MRR={retrieval_report.bm25.mrr}) | "
            f"AnswerRelevance={avg_relevance} | Faithfulness={avg_faithfulness} | "
            f"CitationCorrectness={avg_citations} | VerificationAccuracy={verification_accuracy} | "
            f"WeakCases={len(weak_cases)}"
        )

        assert retrieval_report.hybrid.recall_at_k >= 0.9
        assert retrieval_report.hybrid.mrr >= 0.85
        assert avg_relevance >= 0.9
        assert avg_faithfulness >= 0.9
        assert avg_citations >= 0.9
        assert verification_accuracy == 1.0
    finally:
        if client.collection_exists(temp_collection):
            client.delete_collection(temp_collection)
        client.close()
