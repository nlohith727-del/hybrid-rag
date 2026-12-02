"""Answer verification API route."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from rag_engine.api.routes.vectors import (
    get_configured_embedding_service,
    get_vector_store_service,
)
from rag_engine.core.config import Settings, get_settings
from rag_engine.infrastructure.document_registry import DocumentRegistry
from rag_engine.schemas.registry import UserContext
from rag_engine.schemas.verification import VerificationReport, VerifyAnswerRequest
from rag_engine.services.access_control import (
    get_configured_registry,
    get_user_context,
    resolve_allowed_document_ids,
)
from rag_engine.services.embedding_service import EmbeddingService
from rag_engine.services.hybrid_search_service import HybridSearchService
from rag_engine.services.vector_store_service import QdrantVectorStoreService
from rag_engine.services.verification_service import AnswerVerificationService

router = APIRouter(prefix="/api/v1", tags=["Verification"])


@router.post(
    "/verify",
    response_model=VerificationReport,
    summary="Verify answer claims against retrieved or supplied source passages",
)
def verify_answer(
    request: VerifyAnswerRequest,
    settings: Settings = Depends(get_settings),
    embedding_service: EmbeddingService = Depends(get_configured_embedding_service),
    vector_store: QdrantVectorStoreService = Depends(get_vector_store_service),
    registry: DocumentRegistry = Depends(get_configured_registry),
    user: UserContext = Depends(get_user_context),
) -> VerificationReport:
    """Extract claims from an answer and verify each claim against evidence."""
    passages = request.source_passages
    if passages is None:
        allowed_ids = resolve_allowed_document_ids(registry, user)
        search_query = (request.query or request.answer).strip()
        hybrid_service = HybridSearchService(
            embedding_service=embedding_service,
            vector_store=vector_store,
            rrf_k=settings.hybrid_rrf_k,
        )
        try:
            passages = hybrid_service.search(
                query=search_query,
                limit=request.top_k,
                document_id=request.document_id,
                filename=request.filename,
                collection=request.collection,
                allowed_document_ids=allowed_ids,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Failed to retrieve evidence for verification: {exc}",
            ) from exc

    verifier = AnswerVerificationService(embedding_service=embedding_service)
    return verifier.verify_answer(answer=request.answer, passages=passages)
