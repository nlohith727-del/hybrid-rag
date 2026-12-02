"""Tests for local dense embeddings and Qdrant vector store operations."""

from __future__ import annotations

import uuid
from pathlib import Path
from types import SimpleNamespace

import pymupdf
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
from rag_engine.services.embedding_service import EmbeddingService
from rag_engine.services.vector_store_service import QdrantVectorStoreService


class _FakeEmbeddingModel:
    """Deterministic fake embedding model for fast isolated unit tests."""

    def __init__(self, dim: int = 4) -> None:
        self._dim = dim

    def passage_embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(idx + 1)] + [0.0] * (self._dim - 1) for idx, _ in enumerate(texts)]

    def query_embed(self, queries: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * (self._dim - 1) for _ in queries]


def _sample_chunks(document_id: str, filename: str = "policy.pdf") -> list[DocumentChunk]:
    """Create sample DocumentChunk items for unit tests."""
    return [
        DocumentChunk(
            chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:0")),
            text="Enterprise password rotation must occur every 90 days.",
            metadata=ChunkMetadata(
                document_id=document_id,
                filename=filename,
                page_number=1,
                chunk_index=0,
                start_char=0,
                end_char=54,
                char_count=54,
            ),
        ),
        DocumentChunk(
            chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:1")),
            text="Cafeteria lunch is served between noon and 2 PM.",
            metadata=ChunkMetadata(
                document_id=document_id,
                filename=filename,
                page_number=2,
                chunk_index=1,
                start_char=0,
                end_char=48,
                char_count=48,
            ),
        ),
    ]


@pytest.mark.unit
def test_embedding_service_validation_and_fake_model() -> None:
    """Verify EmbeddingService validates inputs and dimensions cleanly."""
    with pytest.raises(ValueError, match="positive"):
        EmbeddingService(expected_dimension=0)

    service = EmbeddingService(
        model_name="fake-model",
        expected_dimension=4,
        model=_FakeEmbeddingModel(dim=4),
    )

    assert service.embed_texts([]) == []
    with pytest.raises(ValueError, match="empty"):
        service.embed_texts(["   "])
    with pytest.raises(ValueError, match="empty"):
        service.embed_query("  ")

    vectors = service.embed_texts(["alpha", "beta"])
    assert len(vectors) == 2
    assert len(vectors[0]) == 4
    assert service.embed_query("alpha") == [1.0, 0.0, 0.0, 0.0]

    bad_service = EmbeddingService(
        model_name="bad-dim",
        expected_dimension=8,
        model=_FakeEmbeddingModel(dim=4),
    )
    with pytest.raises(ValueError, match="dimension mismatch"):
        bad_service.embed_texts(["hello"])


@pytest.mark.unit
def test_qdrant_vector_store_in_memory_lifecycle() -> None:
    """Verify collection creation, upsert, search, inspection, and deletion in memory."""
    client = QdrantClient(":memory:")
    try:
        store = QdrantVectorStoreService(
            client=client,
            collection_name="unit_test_docs",
            vector_size=4,
        )

        # Inspect before creation
        initial_info = store.inspect_collection()
        assert initial_info.exists is False
        assert initial_info.points_count == 0

        doc_a = str(uuid.uuid4())
        doc_b = str(uuid.uuid4())
        chunks_a = _sample_chunks(doc_a, "security.pdf")
        chunks_b = _sample_chunks(doc_b, "handbook.pdf")

        vectors_a = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        vectors_b = [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]

        assert store.upsert_chunks(chunks_a, vectors_a) == 2
        assert store.upsert_chunks(chunks_b, vectors_b) == 2

        info = store.inspect_collection()
        assert info.exists is True
        assert info.points_count == 4
        assert info.vector_size == 4
        assert info.distance == "Cosine"

        # Search globally
        hits = store.search(query_vector=[0.95, 0.05, 0.0, 0.0], limit=2)
        assert len(hits) == 2
        assert hits[0].document_id == doc_a
        assert hits[0].page_number == 1
        assert "password rotation" in hits[0].text

        # Search filtered by document_id
        filtered_hits = store.search(
            query_vector=[0.0, 0.0, 1.0, 0.0],
            limit=2,
            document_id=doc_b,
        )
        assert all(hit.document_id == doc_b for hit in filtered_hits)

        # Delete doc_a and verify remaining points belong only to doc_b
        deleted = store.delete_document(doc_a)
        assert deleted == 2
        after_info = store.inspect_collection()
        assert after_info.points_count == 2
    finally:
        client.close()


@pytest.mark.integration
def test_live_local_embeddings_and_qdrant_e2e(tmp_path: Path) -> None:
    """End-to-end test: PDF upload -> local BGE embeddings -> Qdrant -> search -> delete."""
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "Quarterly financial audit reports must be signed by the chief compliance officer.",
    )
    p2 = doc.new_page()
    p2.insert_text(
        (72, 72),
        "Employee office parking permits are issued at the ground floor reception desk.",
    )
    pdf_bytes = doc.tobytes()
    doc.close()

    temp_collection = f"test_dense_{uuid.uuid4().hex[:8]}"
    get_settings.cache_clear()
    base_settings = get_settings()
    test_settings = Settings(
        qdrant_host=base_settings.qdrant_host,
        qdrant_port=base_settings.qdrant_port,
        qdrant_collection=temp_collection,
        upload_dir=tmp_path,
        chunk_size=300,
        chunk_overlap=50,
        embedding_model_name="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
    )

    app = create_app()
    embedding_service = EmbeddingService(
        model_name=test_settings.embedding_model_name,
        expected_dimension=test_settings.embedding_dimension,
    )

    def _override_store() -> QdrantVectorStoreService:  # type: ignore[misc]
        client = create_qdrant_client(test_settings)
        try:
            yield QdrantVectorStoreService(
                client=client,
                collection_name=temp_collection,
                vector_size=test_settings.embedding_dimension,
            )
        finally:
            client.close()

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_configured_embedding_service] = lambda: embedding_service
    app.dependency_overrides[get_vector_store_service] = _override_store

    client = TestClient(app)
    cleanup_client = create_qdrant_client(test_settings)

    try:
        # 1. Index the PDF using local BGE embeddings into Qdrant
        index_resp = client.post(
            "/api/v1/documents/index",
            files={"file": ("audit_policy.pdf", pdf_bytes, "application/pdf")},
        )
        assert index_resp.status_code == 201
        index_data = index_resp.json()
        doc_id = index_data["document_id"]
        assert index_data["indexed_vectors"] == 2
        assert index_data["embedding_dimension"] == 384

        # 2. Inspect Qdrant collection
        inspect_resp = client.get("/api/v1/vectors/collection")
        assert inspect_resp.status_code == 200
        inspect_data = inspect_resp.json()
        assert inspect_data["exists"] is True
        assert inspect_data["points_count"] == 2
        assert inspect_data["vector_size"] == 384
        assert inspect_data["distance"] == "Cosine"

        # 3. Semantic search (semantic similarity: 'who signs financial audits' -> Page 1)
        search_resp = client.post(
            "/api/v1/vectors/search",
            json={"query": "Who approves quarterly financial audits?", "limit": 2},
        )
        assert search_resp.status_code == 200
        search_data = search_resp.json()
        assert search_data["total_hits"] == 2
        top_hit = search_data["results"][0]
        assert top_hit["document_id"] == doc_id
        assert top_hit["page_number"] == 1
        assert top_hit["filename"] == "audit_policy.pdf"
        assert "chief compliance officer" in top_hit["text"].lower()
        assert top_hit["score"] > search_data["results"][1]["score"]

        # 4. Delete document vectors and verify removal
        del_resp = client.delete(f"/api/v1/vectors/documents/{doc_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted_points"] == 2

        inspect_after = client.get("/api/v1/vectors/collection").json()
        assert inspect_after["points_count"] == 0
    finally:
        if cleanup_client.collection_exists(temp_collection):
            cleanup_client.delete_collection(temp_collection)
        cleanup_client.close()
