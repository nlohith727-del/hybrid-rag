# Enterprise Hybrid RAG & Document Verification Engine

A modular, production-structured Retrieval-Augmented Generation (RAG) and document verification engine built with **Python 3.11**, **FastAPI**, **Qdrant**, **PyMuPDF**, and **uv**.

---

## Project Progress & Phase Tracker

| Phase | Status | Summary |
| :--- | :--- | :--- |
| **Phase 0** | Completed | Installed `uv` (`0.13.12`) and prepared Windows 11 development tools |
| **Phase 1** | Completed | Initialized Git (`main`), `.venv`, `pyproject.toml`, and smoke tests |
| **Phase 2** | Completed | Scaffolded modular `src/` architecture (`api`, `core`, `schemas`, `services`, `infrastructure`), `.env.example`, configuration, logging, FastAPI `/health`, and tests |
| **Phase 3** | Completed | Ran Qdrant in Docker Compose (`rag_qdrant`), configured persistent storage (`./qdrant_storage`), built `infrastructure/qdrant.py` + `QdrantConnectionService`, added `GET /health/qdrant`, and verified live Python-to-Qdrant tests |
| **Phase 4** | Completed | Implemented PDF upload (`POST /api/v1/documents/upload`), extension/size validation, UUID document IDs, PyMuPDF page-level text extraction, safe local storage, and 7 PDF tests |
| **Phase 5** | Completed | Implemented overlapping `TextChunkingService` with boundary awareness, deterministic UUID5 chunk IDs, page/document metadata, and 5 chunking tests |
| **Phase 6** | Completed | Implemented local dense embeddings via `fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim, Cosine), `QdrantVectorStoreService` (upsert, search, inspect, delete), `POST /api/v1/documents/index`, `/api/v1/vectors/*` routes, and E2E tests |
| **Phase 7** | Completed | Implemented BM25 keyword search (`rank-bm25`, code-aware tokenization, `PositiveBM25Okapi`, `BM25SearchService`), paginated Qdrant chunk loading, `POST /api/v1/vectors/bm25-search`, and 4 BM25 tests |
| **Phase 8** | Completed | Combined Dense + BM25 via weighted Reciprocal Rank Fusion (`HybridSearchService`), added `POST /api/v1/vectors/hybrid-search`, built `RetrievalEvaluationService` (Recall@k & MRR), and verified Hybrid beats both retrievers |
| **Phase 9** | Completed | Built end-to-end grounded RAG pipeline (`POST /api/v1/rag/ask`) with local Ollama & OpenAI-compatible `LLMService`, numbered `[Source N]` prompt construction, pre-LLM evidence gating, citation verification, and hallucination abstention |
| **Phase 10** | Completed | Implemented deterministic multi-signal `AnswerVerificationService` (`POST /api/v1/verify` & integrated into `/rag/ask`) with claim extraction, lexical+semantic matching, numeric/negation/code contradiction detection, confidence scoring, and page-level evidence reports |
| **Phase 11** | Completed | Added multi-PDF batch indexing (`/index-batch`), SQLite `DocumentRegistry` with SHA-256 duplicate prevention, logical document collections, listing/deletion (`GET`/`DELETE /api/v1/documents`), filename/collection filtering, and retrieval-time document-level ACLs |
| **Phase 12** | Completed | Organized complete versioned `/api/v1` REST API (`api/v1/router.py`), added `DocumentManagementService`, `GET /api/v1/documents/{id}/status`, pagination (`limit`, `offset`, `has_more`), `APIErrorResponse` handlers, `X-Request-ID` logging middleware, OpenAPI docs, and full endpoint tests |
| **Phase 13** | Completed | Built modular enterprise web frontend (`/ui`) with Dashboard, Multi-PDF Upload, Document Library & Status, Hybrid Search, Grounded Chat, Source Document Viewer (`/pages`, `/file`), Verification Reports, and ACL identity switcher |
| **Phase 14** | Completed | Implemented complete pytest testing strategy (`unit`, `api`, `integration`, `evaluation` markers), `tests/fixtures/eval_dataset.json`, weak-retrieval diagnostics, and 6-metric RAG & Verification evaluation suite |
| **Phase 15** | Completed | Hardened for enterprise production: scrypt auth, JWT & API keys, RBAC/private document isolation, rate limiting, `%PDF-` magic-byte checks, audit logging, and prompt injection defense |
| **Phase 16** | Completed | Containerized full FastAPI + Qdrant stack with multi-stage non-root `Dockerfile`, `.dockerignore`, health checks, persistent storage volumes, and separate dev/prod Compose configurations |
| **Phase 17** | Completed | Production deployment stack: Caddy automatic HTTPS + HSTS, JSON structured logging, `/metrics` + Prometheus alerting, automated backup/restore scripts, and E2E production verification |
| **Phase 18** | Completed | Performance optimization & before/after benchmarking: FastEmbed batching & LRU query/passage caches, pooled `QdrantClient`, HNSW/payload tuning, cached BM25 corpus indexing, duplicate chunk pruning, and GZip middleware |

---

## Verified Environment (Windows 11 PowerShell)

* **`uv`:** `0.13.12` (`C:\Users\Lohith\.local\bin\uv.exe`)
* **Python:** `3.11.9`
* **Git:** `2.53.0.windows.1` (initialized on branch `main`, initial baseline commit `305fdb6`)
* **Docker & Compose:** `Docker 29.8.0`, `Docker Compose v5.5.1`

---

## Modular Architecture

```text
D:\RAG-p1\
├── .dockerignore                   # Excludes .venv/, .env*, caches, tests, and host data from image builds
├── .env                            # Local environment variables (ignored by Git)
├── .env.example                    # Safe local development environment variable template
├── .env.dev.example                # Docker Compose development environment template
├── .env.prod.example               # Docker Compose production environment template
├── .gitignore                      # Excludes .venv/, caches, .env secrets, and qdrant_storage/
├── .python-version                 # Pins Python 3.11 for uv
├── Dockerfile                      # Multi-stage python:3.11-slim + uv non-root (raguser) FastAPI image
├── docker-compose.yml              # Base stack: FastAPI (rag_api) + Qdrant (rag_qdrant) with healthchecks & volumes
├── docker-compose.dev.yml          # Development override: hot reload (--reload), debug logs & dev headers
├── docker-compose.prod.yml         # Production override: Caddy HTTPS, Prometheus, multi-worker API & private Qdrant
├── deploy\
│   ├── Caddyfile                   # Automatic HTTPS TLS + security headers + internal /metrics protection
│   ├── alerts.yml                  # Prometheus alert rules (API/Qdrant availability & 5xx errors)
│   └── prometheus.yml              # Prometheus scrape config for FastAPI (/metrics) & Qdrant
├── scripts\
│   ├── backup.ps1                  # Online SQLite + PDF + Qdrant snapshot backup with SHA-256 manifest
│   ├── benchmark_rag.py            # Reproducible before/after latency & memory benchmark harness
│   └── restore.ps1                 # Automated restore of SQLite, PDFs & Qdrant storage from backup
├── pyproject.toml                  # Project metadata, runtime/dev dependencies, Hatchling & pytest config
├── README.md                       # Project overview, architecture, setup, and progress
├── uv.lock                         # Exact reproducible dependency lockfile
├── qdrant_storage\                 # Persistent Qdrant data volume (ignored by Git)
├── src\
│   └── rag_engine\
│       ├── __init__.py             # Package version and metadata helper
│       ├── main.py                 # FastAPI app factory, lifespan logging, and ASGI entrypoint
│       ├── api\
│       │   ├── __init__.py
│       │   ├── v1\
│       │   │   ├── __init__.py
│       │   │   └── router.py       # Aggregated /api/v1 versioned router
│       │   └── routes\
│       │       ├── __init__.py
│       │       ├── audit.py        # Admin-only GET /api/v1/audit/logs security audit trail
│       │       ├── auth.py         # /api/v1/auth register, login, /me, and API key management
│       │       ├── documents.py    # /upload, /index, /index-batch, /documents, /{id}/status, /pages, /file
│       │       ├── health.py       # /health and /health/qdrant (root + /api/v1)
│       │       ├── rag.py          # POST /api/v1/rag/ask grounded Q&A endpoint
│       │       ├── vectors.py      # /search, /bm25-search, /hybrid-search, /collection, DELETE /documents/{id}
│       │       └── verification.py # POST /api/v1/verify claim-level verification endpoint
│       ├── core\
│       │   ├── __init__.py
│       │   ├── config.py           # Typed Settings via pydantic-settings (.env)
│       │   ├── error_handlers.py   # Global HTTP, validation, and 500 JSON error handlers
│       │   ├── exceptions.py       # Domain exceptions for PDF validation, auth & extraction
│       │   ├── logging.py          # Centralized structured text & JSON stdout logging
│       │   ├── metrics.py          # Prometheus-compatible HTTP request, error & latency metrics
│       │   ├── middleware.py       # X-Request-ID, metrics & HTTP latency request logging middleware
│       │   └── rate_limiter.py     # Sliding-window IP/user rate limiter middleware (HTTP 429)
│       ├── schemas\
│       │   ├── __init__.py
│       │   ├── auth.py             # Registration, login, JWT, API key & audit log schemas
│       │   ├── document.py         # PageContent, ChunkMetadata, DocumentChunk & DocumentUploadResponse
│       │   ├── errors.py           # Standardized APIErrorResponse schema
│       │   ├── health.py           # HealthResponse & QdrantHealthResponse models
│       │   ├── rag.py              # RAGQueryRequest, SourceCitation & RAGQueryResponse
│       │   ├── registry.py         # UserContext, DocumentRecord, BatchDocumentResponse & ACL schemas
│       │   ├── vector_store.py     # VectorSearch, CollectionInspection, Delete & Index schemas
│       │   └── verification.py     # ClaimVerification, VerificationReport & VerifyAnswerRequest
│       ├── services\
│       │   ├── __init__.py
│       │   ├── access_control.py   # Bearer JWT / API key / dev UserContext & document-level RBAC/ACL
│       │   ├── auth_service.py     # Scrypt password hashing, HS256 JWT tokens & API key lifecycle
│       │   ├── bm25_service.py     # BM25SearchService & code-aware tokenizer
│       │   ├── chunking_service.py # TextChunkingService (overlapping chunks + metadata)
│       │   ├── document_management_service.py # Listing, status, and cascading deletion
│       │   ├── embedding_service.py # Local FastEmbed ONNX embedding service (BAAI/bge-small-en-v1.5)
│       │   ├── evaluation_service.py # Recall@k and MRR retriever comparison service
│       │   ├── hybrid_search_service.py # HybridSearchService & Reciprocal Rank Fusion (RRF)
│       │   ├── ingestion_service.py # PDFIngestionService (validation, extraction, chunking, storage)
│       │   ├── llm_service.py      # LLMService & Ollama/OpenAI provider factory
│       │   ├── prompt_builder.py   # Grounded <untrusted_document_content> [Source N] prompt builder
│       │   ├── prompt_guard.py     # Prompt injection detector & delimiter neutralization
│       │   ├── qdrant_service.py   # QdrantConnectionService & QdrantConnectionError
│       │   ├── rag_service.py      # RAGPipelineService (evidence gate, citations, abstention)
│       │   ├── vector_store_service.py # QdrantVectorStoreService (upsert, search, inspect, delete)
│       │   └── verification_service.py # AnswerVerificationService (claims, contradictions, confidence)
│       ├── frontend\
│       │   ├── index.html          # Enterprise web UI shell mounted at /ui
│       │   ├── css\styles.css      # Responsive dark-slate/indigo UI design system
│       │   └── js\                 # Modular REST API client, XSS-safe renderers & app controller
│       └── infrastructure\
│           ├── __init__.py
│           ├── audit_logger.py      # Append-only SQLite security audit log store
│           ├── document_registry.py # SQLite metadata registry & SHA-256 duplicate detection
│           ├── llm_client.py       # OllamaLLMProvider & OpenAICompatibleLLMProvider (httpx)
│           ├── pdf_extractor.py    # PyMuPDF page-by-page text extractor & %PDF- magic-byte check
│           ├── qdrant.py           # create_qdrant_client() factory
│           ├── storage.py          # Filename sanitization & safe local storage
│           └── user_store.py       # SQLite users & hashed API key store
└── tests\
    ├── __init__.py
    ├── fixtures\
    │   └── eval_dataset.json       # Labeled documents, Q&A, source pages & verification cases
    ├── test_api_complete.py        # Complete v1 REST API, pagination, error, logging & OpenAPI tests
    ├── test_bm25.py                # BM25 tokenizer, rare code/ID ranking, and /bm25-search tests
    ├── test_chunking.py            # Chunking bounds, overlap, page metadata, and upload chunk tests
    ├── test_embeddings_and_qdrant_store.py # Local embedding & Qdrant upsert/search/inspect/delete tests
    ├── test_enterprise_security.py # Auth, RBAC, doc isolation, API keys, rate limits, magic bytes & prompt guard
    ├── test_evaluation_suite.py    # Recall@k, MRR, Answer Relevance, Faithfulness, Citations & Verification eval
    ├── test_frontend_and_viewer.py # /ui assets and ACL-protected /pages & /file viewer tests
    ├── test_health.py              # FastAPI /health, /, and Settings tests
    ├── test_hybrid_search.py       # RRF fusion, Recall@k/MRR metrics, API, and Dense vs BM25 vs Hybrid eval
    ├── test_multi_document_and_acl.py # Multi-PDF batch, dedup, collections, filters & ACL E2E tests
    ├── test_optimizations.py       # LRU embedding caches, BM25 cache invalidation, dedup & pooled client tests
    ├── test_pdf_ingestion.py       # Valid, invalid, empty, blank, unsupported, oversized PDF tests
    ├── test_qdrant.py              # Qdrant service unit tests + live Docker Qdrant connection test
    ├── test_rag_pipeline.py        # Grounded RAG, citations, abstention, and LLM transport tests
    ├── test_setup.py               # Python 3.11 and package import smoke tests
    └── test_verification.py        # Claim extraction, contradiction detection, /verify & benchmark tests
```

---

## Installed Dependencies (`pyproject.toml`)

* **Runtime:** `fastapi`, `fastembed`, `uvicorn[standard]`, `pydantic-settings`, `qdrant-client`, `rank-bm25`, `pymupdf`, `python-multipart`
* **Development (`[dependency-groups] dev`):** `pytest`, `httpx`

---

## Quick Start (Windows PowerShell)

1. **Copy the environment template (if `.env` does not exist yet):**
   ```powershell
   Copy-Item .env.example .env
   ```
2. **Sync the virtual environment:**
   ```powershell
   uv sync
   ```
3. **Run the entire containerized stack (FastAPI + Qdrant) in one command:**
   ```powershell
   docker compose up -d --build
   docker compose ps
   ```
   * **Development mode (live source hot-reload & dev identity headers):**
     ```powershell
     docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d --build
     ```
   * **Production mode (Caddy HTTPS on 80/443, strict JWT/API-key auth, multi-worker Uvicorn, Prometheus, private Qdrant):**
     ```powershell
     Copy-Item .env.prod.example .env.prod
     # Set a strong random AUTH_SECRET_KEY inside .env.prod
     docker compose -f docker-compose.yml -f docker-compose.prod.yml --env-file .env.prod up -d --build
     ```
     * HTTPS Enterprise Web UI: `https://localhost/ui/`
     * Prometheus Monitoring (`127.0.0.1` only): `http://127.0.0.1:9090`
     * Create consistent backup: `.\scripts\backup.ps1`
   * Enterprise Web UI (base/dev): `http://127.0.0.1:8000/ui/`
   * App health check: `http://127.0.0.1:8000/health`
   * Qdrant readiness check: `http://127.0.0.1:8000/health/qdrant`
   * Qdrant Web Dashboard: `http://localhost:6333/dashboard`
   * Interactive API docs: `http://127.0.0.1:8000/docs`
4. **Or run FastAPI directly on the host during local development (with Qdrant running in Docker):**
   ```powershell
   uv run uvicorn rag_engine.main:app --reload
   ```
5. **Run the automated test suite:**
   ```powershell
   uv run pytest -v                 # All tests (unit, api, integration, evaluation)
   uv run pytest -m unit -v         # Fast isolated unit tests only
   uv run pytest -m api -v          # FastAPI HTTP & schema contract tests
   uv run pytest -m integration -v  # Live Docker Qdrant + BGE integration tests
   uv run pytest -m evaluation -v -s # Retrieval, RAG & Verification benchmarks
   ```
