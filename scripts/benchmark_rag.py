"""Reproducible RAG pipeline benchmark (ingestion, embedding, retrieval, LLM, E2E, memory)."""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
import tracemalloc
import uuid
from pathlib import Path
from typing import Any

import psutil
import pymupdf
from fastapi.testclient import TestClient

from rag_engine.core.config import Settings, get_settings
from rag_engine.infrastructure.document_registry import DocumentRegistry
from rag_engine.infrastructure.qdrant import create_qdrant_client
from rag_engine.main import create_app
from rag_engine.services.bm25_service import BM25SearchService
from rag_engine.services.embedding_service import EmbeddingService
from rag_engine.services.hybrid_search_service import HybridSearchService
from rag_engine.services.ingestion_service import PDFIngestionService
from rag_engine.services.llm_service import LLMService
from rag_engine.services.rag_service import RAGPipelineService
from rag_engine.services.vector_store_service import QdrantVectorStoreService
from rag_engine.services.verification_service import AnswerVerificationService


def _get_rss_mb() -> float:
    """Return current process RSS in MiB via psutil."""
    rss_bytes = psutil.Process().memory_info().rss
    return round(rss_bytes / (1024 * 1024), 2)


class _TimedMockLLM:
    """Simulated bounded-latency local LLM to isolate RAG pipeline overhead deterministically."""

    def __init__(self, delay_ms: float = 40.0) -> None:
        self._delay_s = delay_ms / 1000.0

    @property
    def model_name(self) -> str:
        return "benchmark-llm"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        time.sleep(self._delay_s)
        return (
            "Service SLA guarantees 99.95% uptime and backups run daily under code SLA-9995 [Source 1]."
        )


def _build_synthetic_pdfs(num_docs: int = 8, pages_per_doc: int = 6) -> list[tuple[str, bytes]]:
    pdfs: list[tuple[str, bytes]] = []
    topics = [
        "Enterprise SLA guarantees 99.95% monthly uptime under contract code SLA-9995. Encrypted database backups execute every 24 hours with 35-day retention.",
        "Zero-trust network segmentation blocks lateral movement across production Kubernetes clusters. Mutual TLS rotation occurs every 12 hours using SPIFFE certificates.",
        "Incident response playbooks require P1 acknowledgement within 15 minutes under runbook ID-INC-402. Post-incident reviews conclude within 48 business hours.",
        "GDPR and SOC2 Type II audit logs remain immutable in append-only storage for 365 days. Access reviews require dual VP compliance sign-off quarterly.",
    ]
    for doc_idx in range(num_docs):
        doc = pymupdf.open()
        for page_idx in range(pages_per_doc):
            page = doc.new_page()
            topic = topics[(doc_idx + page_idx) % len(topics)]
            body = "\n\n".join(
                f"Document {doc_idx + 1} Page {page_idx + 1} Section {s + 1} (REF-{doc_idx:02d}{page_idx:02d}{s}): {topic} "
                f"Additional architectural telemetry details, compliance controls, and storage quotas apply."
                for s in range(5)
            )
            page.insert_text((50, 50), body)
        pdfs.append((f"bench_doc_{doc_idx + 1}.pdf", doc.tobytes()))
        doc.close()
    return pdfs


def run_benchmark() -> dict[str, Any]:
    """Execute end-to-end latency and memory benchmark."""
    pdfs = _build_synthetic_pdfs(num_docs=8, pages_per_doc=6)
    queries = [
        "What uptime does the SLA guarantee under SLA-9995?",
        "How fast must P1 incidents be acknowledged under ID-INC-402?",
        "How often does mTLS certificate rotation happen?",
        "How long are SOC2 Type II audit logs retained?",
        "What is the backup schedule for encrypted databases?",
        # Repeat queries to evaluate caching impact:
        "What uptime does the SLA guarantee under SLA-9995?",
        "How fast must P1 incidents be acknowledged under ID-INC-402?",
        "How often does mTLS certificate rotation happen?",
        "How long are SOC2 Type II audit logs retained?",
        "What is the backup schedule for encrypted databases?",
    ]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        collection = f"bench_{uuid.uuid4().hex[:8]}"
        get_settings.cache_clear()
        base = get_settings()
        settings = Settings(
            qdrant_host=base.qdrant_host,
            qdrant_port=base.qdrant_port,
            qdrant_collection=collection,
            upload_dir=tmp_path / "uploads",
            registry_db_path=tmp_path / "registry.db",
            auth_db_path=tmp_path / "auth.db",
            audit_db_path=tmp_path / "audit.db",
            embedding_model_name=base.embedding_model_name,
            embedding_dimension=base.embedding_dimension,
            rate_limit_enabled=False,
        )

        # Pre-warm ONNX embedding model outside ingestion timing
        embedding_service = EmbeddingService(
            model_name=settings.embedding_model_name,
            expected_dimension=settings.embedding_dimension,
        )
        embedding_service.embed_query("warmup")

        tracemalloc.start()
        rss_before = _get_rss_mb()

        registry = DocumentRegistry(settings.resolved_registry_db_path)
        ingestion = PDFIngestionService(settings=settings, registry=registry)
        client = create_qdrant_client(settings)
        vector_store = QdrantVectorStoreService(
            client=client,
            collection_name=collection,
            vector_size=settings.embedding_dimension,
        )

        try:
            # 1. PDF Ingestion (extract + chunk + save + register)
            t0 = time.perf_counter()
            all_chunks = []
            for fname, data in pdfs:
                res = ingestion.ingest_pdf(filename=fname, content=data, collection="bench")
                all_chunks.extend(res.chunks)
            ingestion_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            # 2. Embedding Generation
            t1 = time.perf_counter()
            vectors = embedding_service.embed_chunks(all_chunks)
            embedding_ms = round((time.perf_counter() - t1) * 1000.0, 2)

            # 3. Qdrant Upsert & Indexing
            t2 = time.perf_counter()
            vector_store.upsert_chunks(all_chunks, vectors)
            upsert_ms = round((time.perf_counter() - t2) * 1000.0, 2)

            # 4. Retrieval + End-to-End Query Latency via FastAPI /hybrid-search and RAGPipelineService
            app = create_app()
            app.dependency_overrides[get_settings] = lambda: settings
            retrieval_latencies_ms: list[float] = []
            with TestClient(app) as tc:
                for q in queries:
                    qt0 = time.perf_counter()
                    r = tc.post("/api/v1/vectors/hybrid-search", json={"query": q, "limit": 5})
                    assert r.status_code == 200, r.text
                    retrieval_latencies_ms.append((time.perf_counter() - qt0) * 1000.0)

            # 5. End-to-end RAG query latency + simulated LLM time
            hybrid_service = HybridSearchService(
                embedding_service=embedding_service,
                vector_store=vector_store,
                rrf_k=settings.hybrid_rrf_k,
                candidate_multiplier=settings.retrieval_candidate_multiplier,
            )
            llm_stub = _TimedMockLLM(delay_ms=40.0)
            llm_service = LLMService(llm_stub, provider_name="bench-stub")
            verifier = AnswerVerificationService(embedding_service=embedding_service)
            rag = RAGPipelineService(
                hybrid_search_service=hybrid_service,
                llm_service=llm_service,
                min_dense_score=0.35,
                min_bm25_score=0.1,
                max_context_chars=settings.rag_max_context_chars,
                verification_service=verifier,
            )

            rag_total_ms: list[float] = []
            for q in queries[:5]:
                rt0 = time.perf_counter()
                out = rag.answer_question(q, top_k=5)
                assert out.answered
                rag_total_ms.append((time.perf_counter() - rt0) * 1000.0)

            current_mem, peak_mem = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rss_after = _get_rss_mb()

            avg_ret = round(statistics.mean(retrieval_latencies_ms), 2)
            p95_ret = round(max(retrieval_latencies_ms), 2)
            repeat_ret = round(statistics.mean(retrieval_latencies_ms[5:]), 2)
            cold_ret = round(statistics.mean(retrieval_latencies_ms[:5]), 2)
            avg_rag = round(statistics.mean(rag_total_ms), 2)

            return {
                "documents": len(pdfs),
                "total_chunks": len(all_chunks),
                "pdf_ingestion_ms": ingestion_ms,
                "embedding_generation_ms": embedding_ms,
                "qdrant_upsert_ms": upsert_ms,
                "retrieval_avg_ms": avg_ret,
                "retrieval_cold_ms": cold_ret,
                "retrieval_repeat_ms": repeat_ret,
                "retrieval_p95_ms": p95_ret,
                "llm_simulated_ms": 40.0,
                "rag_total_avg_ms": avg_rag,
                "python_heap_peak_mb": round(peak_mem / (1024 * 1024), 2),
                "process_rss_before_mb": rss_before,
                "process_rss_after_mb": rss_after,
            }
        finally:
            if client.collection_exists(collection):
                client.delete_collection(collection)
            client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark RAG pipeline latency & memory.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    result = run_benchmark()
    print(json.dumps(result, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
