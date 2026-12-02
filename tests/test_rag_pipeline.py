"""Tests for Phase 9 end-to-end grounded RAG pipeline and hallucination guards."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from rag_engine.api.routes.rag import get_configured_llm_service
from rag_engine.api.routes.vectors import (
    get_configured_embedding_service,
    get_vector_store_service,
)
from rag_engine.core.config import Settings, get_settings
from rag_engine.core.exceptions import LLMServiceError
from rag_engine.infrastructure.llm_client import (
    OllamaLLMProvider,
    OpenAICompatibleLLMProvider,
)
from rag_engine.infrastructure.qdrant import create_qdrant_client
from rag_engine.main import create_app
from rag_engine.schemas.document import ChunkMetadata, DocumentChunk
from rag_engine.schemas.vector_store import HybridSearchHit
from rag_engine.services.bm25_service import BM25SearchService
from rag_engine.services.embedding_service import EmbeddingService
from rag_engine.services.hybrid_search_service import HybridSearchService
from rag_engine.services.llm_service import LLMService, create_llm_service
from rag_engine.services.prompt_builder import (
    ABSTENTION_MARKER,
    INSUFFICIENT_EVIDENCE_MESSAGE,
    build_rag_context,
    build_rag_user_prompt,
)
from rag_engine.services.rag_service import RAGPipelineService
from rag_engine.services.vector_store_service import QdrantVectorStoreService


class _StubLLMProvider:
    """In-memory stub LLM provider recording prompts and returning fixed output."""

    def __init__(self, response_text: str, model_name: str = "stub-llm") -> None:
        self._response_text = response_text
        self._model_name = model_name
        self.calls: list[tuple[str, str]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self._response_text


@pytest.mark.unit
def test_build_rag_context_and_prompt() -> None:
    """Verify numbered [Source N] context respects max_context_chars."""
    hits = [
        HybridSearchHit(
            chunk_id="c1",
            rrf_score=0.032,
            text="Audits must be signed by the chief compliance officer.",
            document_id="doc-1",
            filename="policy.pdf",
            page_number=2,
            chunk_index=0,
            dense_rank=1,
            dense_score=0.81,
        ),
        HybridSearchHit(
            chunk_id="c2",
            rrf_score=0.016,
            text="A very long second passage " + ("x" * 500),
            document_id="doc-1",
            filename="policy.pdf",
            page_number=3,
            chunk_index=1,
            dense_rank=2,
            dense_score=0.52,
        ),
    ]

    context, included, _ = build_rag_context(hits, max_context_chars=220)
    assert len(included) == 1
    assert "[Source 1]" in context
    assert "filename: policy.pdf, page: 2" in context
    assert "[Source 2]" not in context

    user_prompt = build_rag_user_prompt("Who signs audits?", context)
    assert "Question: Who signs audits?" in user_prompt


@pytest.mark.unit
def test_ollama_and_openai_providers_via_mock_transport() -> None:
    """Verify HTTP request shapes and error handling for Ollama and OpenAI providers."""
    captured_requests: list[httpx.Request] = []

    def _ollama_handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            200,
            json={"message": {"content": "Signed by compliance officer [Source 1]."}},
        )

    ollama = OllamaLLMProvider(
        model="llama3.2:3b",
        transport=httpx.MockTransport(_ollama_handler),
    )
    out = ollama.generate("sys", "usr")
    assert "[Source 1]" in out
    assert captured_requests[0].url.path == "/api/chat"
    body = json.loads(captured_requests[0].content.decode("utf-8"))
    assert body["model"] == "llama3.2:3b"
    assert body["options"]["temperature"] == 0.0

    def _openai_handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Answer [Source 1]."}}]},
        )

    openai_provider = OpenAICompatibleLLMProvider(
        api_key="test-key",
        model="gpt-4o-mini",
        transport=httpx.MockTransport(_openai_handler),
    )
    assert openai_provider.generate("sys", "usr") == "Answer [Source 1]."
    assert captured_requests[1].headers["authorization"] == "Bearer test-key"

    gemini_provider = OpenAICompatibleLLMProvider(
        api_key="gemini-key",
        model="gemini-2.5-flash",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        transport=httpx.MockTransport(_openai_handler),
    )
    assert gemini_provider.generate("sys", "usr") == "Answer [Source 1]."
    assert (
        str(captured_requests[2].url)
        == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    )

    with pytest.raises(LLMServiceError, match="OPENAI_API_KEY is required"):
        create_llm_service(Settings(llm_provider="openai", openai_api_key=None))


@pytest.mark.unit
def test_rag_pipeline_generates_grounded_answer_with_citations() -> None:
    """Verify grounded answer preserves valid [Source N] citations and strips invalid ones."""
    client = QdrantClient(":memory:")
    try:
        store = QdrantVectorStoreService(client=client, collection_name="rag_ok", vector_size=4)
        doc_id = str(uuid.uuid4())
        chunk = DocumentChunk(
            chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:0")),
            text="Quarterly financial audits require chief compliance officer sign-off.",
            metadata=ChunkMetadata(
                document_id=doc_id,
                filename="governance.pdf",
                page_number=4,
                chunk_index=0,
                start_char=0,
                end_char=69,
                char_count=69,
            ),
        )
        store.upsert_chunks([chunk], [[1.0, 0.0, 0.0, 0.0]])

        class _FakeEmbed:
            def embed_query(self, query: str) -> list[float]:
                return [1.0, 0.0, 0.0, 0.0]

        hybrid = HybridSearchService(
            embedding_service=_FakeEmbed(),  # type: ignore[arg-type]
            vector_store=store,
            bm25_service=BM25SearchService([chunk]),
        )
        stub_provider = _StubLLMProvider(
            "Quarterly audits require sign-off from the chief compliance officer [Source 1][Source 99]."
        )
        pipeline = RAGPipelineService(
            hybrid_search_service=hybrid,
            llm_service=LLMService(stub_provider, provider_name="stub"),
        )

        result = pipeline.answer_question("Who signs quarterly audits?")
        assert result.answered is True
        assert len(result.citations) == 1
        assert result.citations[0].source_index == 1
        assert result.citations[0].filename == "governance.pdf"
        assert result.citations[0].page_number == 4
        assert len(result.source_passages) == 1
    finally:
        client.close()


@pytest.mark.unit
def test_rag_pipeline_abstains_on_missing_or_weak_evidence_without_calling_llm() -> None:
    """Verify insufficient retrieval evidence abstains before invoking the LLM."""
    client = QdrantClient(":memory:")
    try:
        store = QdrantVectorStoreService(client=client, collection_name="rag_abstain", vector_size=4)
        doc_id = str(uuid.uuid4())
        chunk = DocumentChunk(
            chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:0")),
            text="Employee parking permits are issued at reception.",
            metadata=ChunkMetadata(
                document_id=doc_id,
                filename="facilities.pdf",
                page_number=1,
                chunk_index=0,
                start_char=0,
                end_char=49,
                char_count=49,
            ),
        )
        store.upsert_chunks([chunk], [[1.0, 0.0, 0.0, 0.0]])

        class _OrthogonalEmbed:
            def embed_query(self, query: str) -> list[float]:
                return [0.0, 1.0, 0.0, 0.0]

        hybrid = HybridSearchService(
            embedding_service=_OrthogonalEmbed(),  # type: ignore[arg-type]
            vector_store=store,
            bm25_service=BM25SearchService([chunk]),
        )
        stub_provider = _StubLLMProvider("Should never be called!")
        pipeline = RAGPipelineService(
            hybrid_search_service=hybrid,
            llm_service=LLMService(stub_provider, provider_name="stub"),
            min_dense_score=0.35,
            min_bm25_score=0.1,
        )

        result = pipeline.answer_question("What is the orbital velocity of Mars?")
        assert result.answered is False
        assert result.answer == INSUFFICIENT_EVIDENCE_MESSAGE
        assert result.citations == []
        assert stub_provider.calls == []
    finally:
        client.close()


@pytest.mark.unit
def test_rag_pipeline_abstains_on_llm_insufficient_evidence_and_uncited_answers() -> None:
    """Verify LLM abstention marker and uncited hallucinations are both blocked."""
    client = QdrantClient(":memory:")
    try:
        store = QdrantVectorStoreService(client=client, collection_name="rag_guard", vector_size=4)
        doc_id = str(uuid.uuid4())
        chunk = DocumentChunk(
            chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:0")),
            text="Incident ERR-4042 relates to Qdrant connectivity.",
            metadata=ChunkMetadata(
                document_id=doc_id,
                filename="runbook.pdf",
                page_number=2,
                chunk_index=0,
                start_char=0,
                end_char=49,
                char_count=49,
            ),
        )
        store.upsert_chunks([chunk], [[1.0, 0.0, 0.0, 0.0]])

        class _MatchEmbed:
            def embed_query(self, query: str) -> list[float]:
                return [1.0, 0.0, 0.0, 0.0]

        hybrid = HybridSearchService(
            embedding_service=_MatchEmbed(),  # type: ignore[arg-type]
            vector_store=store,
            bm25_service=BM25SearchService([chunk]),
        )

        # Case 1: Model explicitly says INSUFFICIENT_EVIDENCE
        abstain_llm = _StubLLMProvider(ABSTENTION_MARKER)
        pipeline_1 = RAGPipelineService(
            hybrid_search_service=hybrid,
            llm_service=LLMService(abstain_llm, provider_name="stub"),
        )
        res_1 = pipeline_1.answer_question("What port does Redis use?")
        assert res_1.answered is False
        assert res_1.answer == INSUFFICIENT_EVIDENCE_MESSAGE

        # Case 2: Model hallucinates an uncited answer without [Source N]
        uncited_llm = _StubLLMProvider("Redis runs on port 6379 by default.")
        pipeline_2 = RAGPipelineService(
            hybrid_search_service=hybrid,
            llm_service=LLMService(uncited_llm, provider_name="stub"),
        )
        res_2 = pipeline_2.answer_question("What port does Redis use?")
        assert res_2.answered is False
        assert res_2.answer == INSUFFICIENT_EVIDENCE_MESSAGE
        assert "citations" in (res_2.abstention_reason or "").lower()
    finally:
        client.close()


@pytest.mark.integration
def test_rag_ask_api_endpoint_e2e_with_real_embeddings_and_qdrant(tmp_path: Path) -> None:
    """E2E test: PDF index -> Hybrid retrieval -> Grounded RAG answer & abstention."""
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text(
        (72, 72),
        "Enterprise SLA policy guarantees 99.95% uptime for verified document queries.",
    )
    pdf_bytes = doc.tobytes()
    doc.close()

    temp_collection = f"test_rag_e2e_{uuid.uuid4().hex[:8]}"
    get_settings.cache_clear()
    base_settings = get_settings()
    test_settings = Settings(
        qdrant_host=base_settings.qdrant_host,
        qdrant_port=base_settings.qdrant_port,
        qdrant_collection=temp_collection,
        upload_dir=tmp_path,
        embedding_model_name="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
        rag_min_dense_score=0.55,
        rag_min_bm25_score=0.1,
    )

    embedding_service = EmbeddingService(
        model_name=test_settings.embedding_model_name,
        expected_dimension=test_settings.embedding_dimension,
    )

    def _mock_ollama(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": "The enterprise SLA guarantees 99.95% uptime [Source 1]."
                }
            },
        )

    mock_llm_service = LLMService(
        provider=OllamaLLMProvider(
            model="llama3.2:3b",
            transport=httpx.MockTransport(_mock_ollama),
        ),
        provider_name="ollama",
    )

    app = create_app()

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
    app.dependency_overrides[get_configured_llm_service] = lambda: mock_llm_service

    client = TestClient(app)
    cleanup_client = create_qdrant_client(test_settings)

    try:
        index_resp = client.post(
            "/api/v1/documents/index",
            files={"file": ("sla_policy.pdf", pdf_bytes, "application/pdf")},
        )
        assert index_resp.status_code == 201

        # Answerable question
        ask_ok = client.post(
            "/api/v1/rag/ask",
            json={"query": "What uptime does the enterprise SLA guarantee?", "top_k": 3},
        )
        assert ask_ok.status_code == 200
        ok_data = ask_ok.json()
        assert ok_data["answered"] is True
        assert "99.95%" in ok_data["answer"]
        assert len(ok_data["citations"]) == 1
        assert ok_data["citations"][0]["filename"] == "sla_policy.pdf"
        assert ok_data["citations"][0]["page_number"] == 1
        assert len(ok_data["source_passages"]) == 1

        # Unanswerable out-of-domain question triggers pre-LLM evidence gate
        ask_miss = client.post(
            "/api/v1/rag/ask",
            json={"query": "What is the boiling point of liquid nitrogen?", "top_k": 3},
        )
        assert ask_miss.status_code == 200
        miss_data = ask_miss.json()
        assert miss_data["answered"] is False
        assert miss_data["answer"] == INSUFFICIENT_EVIDENCE_MESSAGE
        assert miss_data["citations"] == []
    finally:
        if cleanup_client.collection_exists(temp_collection):
            cleanup_client.delete_collection(temp_collection)
        cleanup_client.close()
