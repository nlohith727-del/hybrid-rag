"""Unit, API, and evaluation benchmark tests for Phase 8 Hybrid Retrieval."""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from rag_engine.api.routes.vectors import (
    get_configured_embedding_service,
    get_vector_store_service,
)
from rag_engine.core.config import Settings, get_settings
from rag_engine.infrastructure.qdrant import create_qdrant_client
from rag_engine.main import create_app
from rag_engine.schemas.document import ChunkMetadata, DocumentChunk
from rag_engine.schemas.vector_store import BM25SearchHit, VectorSearchHit
from rag_engine.services.bm25_service import BM25SearchService
from rag_engine.services.embedding_service import EmbeddingService
from rag_engine.services.evaluation_service import (
    EvaluationQuery,
    compare_retrievers,
    compute_recall_at_k,
    compute_reciprocal_rank,
)
from rag_engine.services.hybrid_search_service import (
    HybridSearchService,
    reciprocal_rank_fusion,
)
from rag_engine.services.vector_store_service import QdrantVectorStoreService


def _make_chunk(
    document_id: str,
    filename: str,
    page_number: int,
    chunk_index: int,
    text: str,
) -> DocumentChunk:
    """Create a DocumentChunk for hybrid retrieval tests."""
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


@pytest.mark.unit
def test_reciprocal_rank_fusion_deduplicates_and_ranks() -> None:
    """Verify RRF deduplicates overlapping hits, combines ranks, and keeps metadata."""
    dense_hits = [
        VectorSearchHit(
            chunk_id="c1",
            score=0.92,
            text="Dense-only top chunk.",
            document_id="doc-1",
            filename="a.pdf",
            page_number=1,
            chunk_index=0,
        ),
        VectorSearchHit(
            chunk_id="c2",
            score=0.85,
            text="Shared chunk ranked 2 in dense and 1 in BM25.",
            document_id="doc-1",
            filename="a.pdf",
            page_number=2,
            chunk_index=1,
        ),
    ]
    bm25_hits = [
        BM25SearchHit(
            chunk_id="c2",
            score=6.4,
            text="Shared chunk ranked 2 in dense and 1 in BM25.",
            document_id="doc-1",
            filename="a.pdf",
            page_number=2,
            chunk_index=1,
            matched_terms=["err-4042"],
        ),
        BM25SearchHit(
            chunk_id="c3",
            score=3.1,
            text="BM25-only second chunk.",
            document_id="doc-2",
            filename="b.pdf",
            page_number=5,
            chunk_index=0,
            matched_terms=["4042"],
        ),
    ]

    fused = reciprocal_rank_fusion(dense_hits, bm25_hits, limit=5, rrf_k=60)

    assert [hit.chunk_id for hit in fused] == ["c2", "c1", "c3"]
    assert fused[0].rrf_score == pytest.approx((1.0 / 62) + (1.0 / 61))
    assert fused[0].dense_rank == 2
    assert fused[0].bm25_rank == 1
    assert fused[0].matched_terms == ["err-4042"]
    assert fused[0].page_number == 2
    assert fused[0].filename == "a.pdf"

    assert fused[1].dense_rank == 1
    assert fused[1].bm25_rank is None
    assert fused[2].dense_rank is None
    assert fused[2].bm25_rank == 2


@pytest.mark.unit
def test_recall_and_mrr_metrics() -> None:
    """Verify Recall@k and MRR calculations against hand-computed expectations."""
    assert compute_recall_at_k(["a", "b", "c"], {"b", "d"}, k=2) == pytest.approx(0.5)
    assert compute_recall_at_k(["a", "b", "c"], {"d"}, k=3) == pytest.approx(0.0)
    assert compute_reciprocal_rank(["a", "b", "c"], {"b", "c"}, k=3) == pytest.approx(0.5)
    assert compute_reciprocal_rank(["a", "b", "c"], {"d"}, k=3) == pytest.approx(0.0)


class _SimpleFakeEmbedding:
    """Fake 4D embedding model for fast API endpoint unit testing."""

    def embed_query(self, query: str) -> list[float]:
        if "audit" in query.lower():
            return [1.0, 0.0, 0.0, 0.0]
        return [0.0, 1.0, 0.0, 0.0]


@pytest.mark.api
def test_hybrid_search_api_endpoint() -> None:
    """Verify POST /api/v1/vectors/hybrid-search fuses Qdrant dense and BM25 hits."""
    client = QdrantClient(":memory:")
    try:
        store = QdrantVectorStoreService(
            client=client,
            collection_name="hybrid_api_test",
            vector_size=4,
        )
        doc_id = str(uuid.uuid4())
        chunks = [
            _make_chunk(doc_id, "policy.pdf", 1, 0, "Quarterly audit policy ERR-4042."),
            _make_chunk(doc_id, "policy.pdf", 2, 1, "Cafeteria lunch schedule."),
        ]
        store.upsert_chunks(chunks, [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])

        app = create_app()
        app.dependency_overrides[get_vector_store_service] = lambda: store
        app.dependency_overrides[get_configured_embedding_service] = (
            lambda: _SimpleFakeEmbedding()
        )
        api_client = TestClient(app)

        resp = api_client.post(
            "/api/v1/vectors/hybrid-search",
            json={"query": "audit ERR-4042", "limit": 2},
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["rrf_k"] == 60
        assert payload["total_hits"] >= 1
        top = payload["results"][0]
        assert top["chunk_id"] == chunks[0].chunk_id
        assert top["dense_rank"] == 1
        assert top["bm25_rank"] == 1
        assert top["page_number"] == 1
        assert "err-4042" in top["matched_terms"]

        bad_weights = api_client.post(
            "/api/v1/vectors/hybrid-search",
            json={"query": "audit", "dense_weight": 0.0, "bm25_weight": 0.0},
        )
        assert bad_weights.status_code == 422
    finally:
        client.close()


@pytest.mark.integration
@pytest.mark.evaluation
def test_live_dense_bm25_hybrid_evaluation_comparison() -> None:
    """Compare Dense, BM25, and Hybrid RRF using Recall@2 and MRR on mixed queries."""
    temp_collection = f"test_hybrid_eval_{uuid.uuid4().hex[:8]}"
    get_settings.cache_clear()
    base_settings = get_settings()
    test_settings = Settings(
        qdrant_host=base_settings.qdrant_host,
        qdrant_port=base_settings.qdrant_port,
        qdrant_collection=temp_collection,
        embedding_model_name="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
    )

    doc_security = str(uuid.uuid4())
    doc_ops = str(uuid.uuid4())
    chunks = [
        _make_chunk(
            doc_security,
            "governance.pdf",
            1,
            0,
            "Quarterly financial audit reports must be signed by the chief compliance officer before filing.",
        ),
        _make_chunk(
            doc_ops,
            "runbook.pdf",
            2,
            0,
            "Incident code ERR-4042 occurs when Qdrant port 6333 is unreachable during startup.",
        ),
        _make_chunk(
            doc_ops,
            "runbook.pdf",
            3,
            1,
            "Database backup retention schedules require encrypted snapshots every 24 hours.",
        ),
        _make_chunk(
            doc_ops,
            "facilities.pdf",
            4,
            0,
            "Employee office parking permits are issued at the ground floor reception desk.",
        ),
        _make_chunk(
            doc_security,
            "ledger.pdf",
            5,
            0,
            "Vendor reimbursement invoice INV-2026-0089 was approved by Dr. Arjun Mehta.",
        ),
        _make_chunk(
            doc_security,
            "governance.pdf",
            6,
            1,
            "Staff must rotate single sign-on credentials every ninety days.",
        ),
    ]

    dataset = [
        EvaluationQuery(
            query="Who authorizes end-of-quarter monetary inspections?",
            relevant_chunk_ids={chunks[0].chunk_id},
            category="semantic",
        ),
        EvaluationQuery(
            query="How frequently should workers change login passwords?",
            relevant_chunk_ids={chunks[5].chunk_id},
            category="semantic",
        ),
        EvaluationQuery(
            query="Where can people obtain vehicle garage passes?",
            relevant_chunk_ids={chunks[3].chunk_id},
            category="semantic",
        ),
        EvaluationQuery(
            query="ERR-4042",
            relevant_chunk_ids={chunks[1].chunk_id},
            category="exact_code",
        ),
        EvaluationQuery(
            query="INV-2026-0089",
            relevant_chunk_ids={chunks[4].chunk_id},
            category="exact_code",
        ),
        EvaluationQuery(
            query="daily encrypted database snapshot schedule",
            relevant_chunk_ids={chunks[2].chunk_id},
            category="hybrid",
        ),
    ]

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
        vectors = embedding_service.embed_chunks(chunks)
        vector_store.upsert_chunks(chunks, vectors)

        bm25_service = BM25SearchService(chunks)
        hybrid_service = HybridSearchService(
            embedding_service=embedding_service,
            vector_store=vector_store,
            rrf_k=60,
            bm25_service=bm25_service,
        )

        report = compare_retrievers(
            dataset=dataset,
            embedding_service=embedding_service,
            vector_store=vector_store,
            bm25_service=bm25_service,
            hybrid_service=hybrid_service,
            k=2,
        )

        print(
            f"\n[Evaluation k={report.k}] "
            f"Dense(Recall@2={report.dense.recall_at_k}, MRR={report.dense.mrr}) | "
            f"BM25(Recall@2={report.bm25.recall_at_k}, MRR={report.bm25.mrr}) | "
            f"Hybrid(Recall@2={report.hybrid.recall_at_k}, MRR={report.hybrid.mrr})"
        )

        assert report.hybrid.recall_at_k == 1.0
        assert report.hybrid.recall_at_k >= report.dense.recall_at_k
        assert report.hybrid.recall_at_k >= report.bm25.recall_at_k
        assert report.hybrid.mrr >= report.bm25.mrr
    finally:
        if client.collection_exists(temp_collection):
            client.delete_collection(temp_collection)
        client.close()
