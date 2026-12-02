"""Vector search, collection inspection, and document deletion API routes."""

from __future__ import annotations

from collections.abc import Sequence

from fastapi import APIRouter, Depends, HTTPException, status

from rag_engine.core.config import Settings, get_settings
from rag_engine.infrastructure.document_registry import DocumentRegistry
from rag_engine.infrastructure.qdrant import get_shared_qdrant_client
from rag_engine.schemas.registry import UserContext
from rag_engine.schemas.vector_store import (
    BM25SearchRequest,
    BM25SearchResponse,
    CollectionInspectionResponse,
    DocumentDeleteResponse,
    HybridSearchRequest,
    HybridSearchResponse,
    VectorSearchRequest,
    VectorSearchResponse,
)
from rag_engine.services.access_control import (
    get_configured_registry,
    get_user_context,
    resolve_allowed_document_ids,
)
from rag_engine.services.bm25_service import BM25SearchService
from rag_engine.services.embedding_service import (
    EmbeddingService,
    get_embedding_service,
)
from rag_engine.services.hybrid_search_service import (
    HybridSearchService,
    get_cached_bm25_service,
)
from rag_engine.services.vector_store_service import QdrantVectorStoreService

router = APIRouter(prefix="/api/v1/vectors", tags=["Vectors"])


def get_vector_store_service(
    settings: Settings = Depends(get_settings),
) -> QdrantVectorStoreService:
    """Provide a QdrantVectorStoreService backed by a pooled HTTP QdrantClient."""
    client = get_shared_qdrant_client(settings)
    return QdrantVectorStoreService(
        client=client,
        collection_name=settings.qdrant_collection,
        vector_size=settings.embedding_dimension,
    )


def get_configured_embedding_service(
    settings: Settings = Depends(get_settings),
) -> EmbeddingService:
    """Provide a cached local EmbeddingService instance."""
    return get_embedding_service(settings)


@router.post(
    "/search",
    response_model=VectorSearchResponse,
    summary="Semantic similarity search over indexed document chunks",
)
def search_vectors(
    request: VectorSearchRequest,
    embedding_service: EmbeddingService = Depends(get_configured_embedding_service),
    vector_store: QdrantVectorStoreService = Depends(get_vector_store_service),
    registry: DocumentRegistry = Depends(get_configured_registry),
    user: UserContext = Depends(get_user_context),
) -> VectorSearchResponse:
    """Embed a query locally and return the top matching authorized document chunks."""
    try:
        query_vector = embedding_service.embed_query(request.query)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    allowed_ids = resolve_allowed_document_ids(registry, user)
    try:
        hits = vector_store.search(
            query_vector=query_vector,
            limit=request.limit,
            document_id=request.document_id,
            filename=request.filename,
            collection=request.collection,
            allowed_document_ids=allowed_ids,
            score_threshold=request.score_threshold,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Vector search failed: {exc}",
        ) from exc

    return VectorSearchResponse(
        query=request.query,
        collection_name=vector_store.collection_name,
        total_hits=len(hits),
        results=hits,
    )


@router.post(
    "/bm25-search",
    response_model=BM25SearchResponse,
    summary="BM25 keyword search over indexed document chunks",
)
def bm25_search_vectors(
    request: BM25SearchRequest,
    vector_store: QdrantVectorStoreService = Depends(get_vector_store_service),
    registry: DocumentRegistry = Depends(get_configured_registry),
    user: UserContext = Depends(get_user_context),
) -> BM25SearchResponse:
    """Search authorized indexed document chunks using exact-keyword BM25 scoring."""
    allowed_ids = resolve_allowed_document_ids(registry, user)
    try:
        bm25_service = get_cached_bm25_service(vector_store)
        hits = bm25_service.search(
            query=request.query,
            limit=request.limit,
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
            detail=f"BM25 search failed: {exc}",
        ) from exc

    return BM25SearchResponse(
        query=request.query,
        collection_name=vector_store.collection_name,
        indexed_chunks=bm25_service.indexed_count,
        total_hits=len(hits),
        results=hits,
    )


@router.post(
    "/hybrid-search",
    response_model=HybridSearchResponse,
    summary="Hybrid search combining Dense semantic search and BM25 with RRF",
)
def hybrid_search_vectors(
    request: HybridSearchRequest,
    settings: Settings = Depends(get_settings),
    embedding_service: EmbeddingService = Depends(get_configured_embedding_service),
    vector_store: QdrantVectorStoreService = Depends(get_vector_store_service),
    registry: DocumentRegistry = Depends(get_configured_registry),
    user: UserContext = Depends(get_user_context),
) -> HybridSearchResponse:
    """Fuse dense vector search and BM25 keyword search over authorized chunks."""
    allowed_ids = resolve_allowed_document_ids(registry, user)
    hybrid_service = HybridSearchService(
        embedding_service=embedding_service,
        vector_store=vector_store,
        rrf_k=settings.hybrid_rrf_k,
        candidate_multiplier=settings.retrieval_candidate_multiplier,
    )
    try:
        raw_hits = hybrid_service.search(
            query=request.query,
            limit=request.limit + request.offset + 1,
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
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Hybrid search failed: {exc}",
        ) from exc

    paged_hits = raw_hits[request.offset : request.offset + request.limit]
    has_more = len(raw_hits) > (request.offset + len(paged_hits))

    return HybridSearchResponse(
        query=request.query,
        collection_name=vector_store.collection_name,
        rrf_k=settings.hybrid_rrf_k,
        limit=request.limit,
        offset=request.offset,
        has_more=has_more,
        total_hits=len(paged_hits),
        results=paged_hits,
    )


@router.get(
    "/collection",
    response_model=CollectionInspectionResponse,
    summary="Inspect Qdrant collection configuration and vector counts",
)
def inspect_collection(
    vector_store: QdrantVectorStoreService = Depends(get_vector_store_service),
) -> CollectionInspectionResponse:
    """Return status, vector dimension, distance metric, and point counts."""
    try:
        return vector_store.inspect_collection()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Unable to inspect Qdrant collection: {exc}",
        ) from exc


@router.delete(
    "/documents/{document_id}",
    response_model=DocumentDeleteResponse,
    summary="Delete all indexed vectors for a document ID",
)
def delete_document_vectors(
    document_id: str,
    vector_store: QdrantVectorStoreService = Depends(get_vector_store_service),
) -> DocumentDeleteResponse:
    """Remove every stored vector belonging to `document_id` from Qdrant."""
    try:
        deleted_points = vector_store.delete_document(document_id)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Failed to delete document vectors: {exc}",
        ) from exc

    return DocumentDeleteResponse(
        document_id=document_id,
        collection_name=vector_store.collection_name,
        deleted_points=deleted_points,
    )
