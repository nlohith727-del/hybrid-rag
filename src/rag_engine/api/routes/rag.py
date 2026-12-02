"""Retrieval-Augmented Generation (RAG) question-answering API route."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from rag_engine.api.routes.vectors import (
    get_configured_embedding_service,
    get_vector_store_service,
)
from rag_engine.core.config import Settings, get_settings
from rag_engine.core.exceptions import LLMServiceError
from rag_engine.infrastructure.document_registry import DocumentRegistry
from rag_engine.schemas.rag import RAGQueryRequest, RAGQueryResponse
from rag_engine.schemas.registry import UserContext
from rag_engine.services.access_control import (
    get_configured_registry,
    get_user_context,
    resolve_allowed_document_ids,
)
from rag_engine.services.embedding_service import EmbeddingService
from rag_engine.services.hybrid_search_service import HybridSearchService
from rag_engine.services.llm_service import LLMService, create_llm_service
from rag_engine.services.rag_service import RAGPipelineService
from rag_engine.services.vector_store_service import QdrantVectorStoreService
from rag_engine.services.verification_service import AnswerVerificationService

router = APIRouter(prefix="/api/v1/rag", tags=["RAG"])


def get_configured_llm_service(
    settings: Settings = Depends(get_settings),
) -> LLMService:
    """Provide an LLMService instance configured from Settings."""
    return create_llm_service(settings)


@router.post(
    "/ask",
    response_model=RAGQueryResponse,
    summary="Retrieve relevant passages and generate a grounded answer with citations",
)
def ask_rag_question(
    request: RAGQueryRequest,
    settings: Settings = Depends(get_settings),
    embedding_service: EmbeddingService = Depends(get_configured_embedding_service),
    vector_store: QdrantVectorStoreService = Depends(get_vector_store_service),
    llm_service: LLMService = Depends(get_configured_llm_service),
    registry: DocumentRegistry = Depends(get_configured_registry),
    user: UserContext = Depends(get_user_context),
) -> RAGQueryResponse:
    """Execute ACL-filtered hybrid retrieval, prompt construction, and answer generation."""
    allowed_ids = resolve_allowed_document_ids(registry, user)
    hybrid_service = HybridSearchService(
        embedding_service=embedding_service,
        vector_store=vector_store,
        rrf_k=settings.hybrid_rrf_k,
        candidate_multiplier=settings.retrieval_candidate_multiplier,
    )
    rag_pipeline = RAGPipelineService(
        hybrid_search_service=hybrid_service,
        llm_service=llm_service,
        min_dense_score=settings.rag_min_dense_score,
        min_bm25_score=settings.rag_min_bm25_score,
        max_context_chars=settings.rag_max_context_chars,
        verification_service=AnswerVerificationService(
            embedding_service=embedding_service
        ),
    )

    try:
        return rag_pipeline.answer_question(
            query=request.query,
            top_k=request.top_k,
            document_id=request.document_id,
            filename=request.filename,
            collection=request.collection,
            allowed_document_ids=allowed_ids,
            dense_weight=request.dense_weight,
            bm25_weight=request.bm25_weight,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except LLMServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"RAG pipeline failed: {exc}",
        ) from exc
