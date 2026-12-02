"""Unit tests for Phase 18 performance optimizations and caching."""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import pytest

from rag_engine.core.config import Settings
from rag_engine.infrastructure.qdrant import get_shared_qdrant_client
from rag_engine.schemas.document import ChunkMetadata, DocumentChunk
from rag_engine.schemas.vector_store import HybridSearchHit
from rag_engine.services.embedding_service import EmbeddingService
from rag_engine.services.hybrid_search_service import get_cached_bm25_service
from rag_engine.services.prompt_builder import build_rag_context

pytestmark = pytest.mark.unit


def test_embedding_service_lru_caches_queries_and_passages() -> None:
    """Verify repeated query and passage embeddings hit cache without invoking ONNX."""
    fake_model = MagicMock()
    fake_model.query_embed.return_value = [[0.1, 0.2, 0.3, 0.4]]
    fake_model.passage_embed.return_value = [[0.5, 0.5, 0.0, 0.0]]

    service = EmbeddingService(
        model_name="fake-4d",
        expected_dimension=4,
        model=fake_model,
        batch_size=8,
        cache_size=32,
    )

    q1 = service.embed_query("What is SLA uptime?")
    q2 = service.embed_query("  What is SLA uptime?  ")
    assert q1 == q2
    assert fake_model.query_embed.call_count == 1

    p1 = service.embed_texts(["Encrypted daily backups run every 24h."])
    p2 = service.embed_texts(["Encrypted daily backups run every 24h."])
    assert p1 == p2
    assert fake_model.passage_embed.call_count == 1
    assert fake_model.passage_embed.call_args.kwargs.get("batch_size") == 8


def test_build_rag_context_suppresses_near_duplicate_chunks() -> None:
    """Verify highly overlapping chunks are collapsed so context window stays dense."""
    base_text = "Enterprise SLA guarantees 99.95% monthly uptime and daily backups under SLA-9995."
    dup_text = "Enterprise SLA guarantees 99.95% monthly uptime and daily backups under SLA-9995!"
    distinct_text = "Incident response teams acknowledge P1 alerts within 15 minutes."

    hits = [
        HybridSearchHit(
            chunk_id="c1",
            rrf_score=0.032,
            text=base_text,
            document_id="doc-1",
            filename="sla.pdf",
            page_number=1,
            chunk_index=0,
        ),
        HybridSearchHit(
            chunk_id="c2",
            rrf_score=0.030,
            text=dup_text,
            document_id="doc-1",
            filename="sla.pdf",
            page_number=1,
            chunk_index=1,
        ),
        HybridSearchHit(
            chunk_id="c3",
            rrf_score=0.025,
            text=distinct_text,
            document_id="doc-2",
            filename="ops.pdf",
            page_number=2,
            chunk_index=0,
        ),
    ]

    context, included, _ = build_rag_context(hits, max_context_chars=6000)
    assert len(included) == 2
    assert [h.chunk_id for h in included] == ["c1", "c3"]
    assert "[Source 1]" in context and "[Source 2]" in context


def test_cached_bm25_service_reuses_and_invalidates_by_corpus_version() -> None:
    """Verify BM25 cache avoids redundant Qdrant scroll until corpus_version increments."""
    chunk = DocumentChunk(
        chunk_id=str(uuid.uuid4()),
        text="Qdrant runs on port 6333 inside Docker Compose.",
        metadata=ChunkMetadata(
            document_id="doc-1",
            filename="infra.pdf",
            collection="default",
            page_number=1,
            chunk_index=0,
            start_char=0,
            end_char=46,
            char_count=46,
        ),
    )

    class _MockStore:
        def __init__(self) -> None:
            self.corpus_key = ("test-cache", uuid.uuid4().hex)
            self.corpus_version = 1
            self.list_calls = 0

        def list_chunks(self) -> list[DocumentChunk]:
            self.list_calls += 1
            return [chunk]

    store = _MockStore()
    s1 = get_cached_bm25_service(store)  # type: ignore[arg-type]
    s2 = get_cached_bm25_service(store)  # type: ignore[arg-type]
    assert s1 is s2
    assert store.list_calls == 1

    store.corpus_version = 2
    s3 = get_cached_bm25_service(store)  # type: ignore[arg-type]
    assert s3 is not s1
    assert store.list_calls == 2


def test_shared_qdrant_client_reuses_pool_per_endpoint() -> None:
    """Verify get_shared_qdrant_client pools identical endpoints cleanly."""
    s1 = Settings(qdrant_host="127.0.0.1", qdrant_port=6399)
    s2 = Settings(qdrant_host="127.0.0.1", qdrant_port=6399)
    c1 = get_shared_qdrant_client(s1)
    c2 = get_shared_qdrant_client(s2)
    assert c1 is c2
