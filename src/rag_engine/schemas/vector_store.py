"""Pydantic schemas for vector indexing, search, inspection, and deletion."""

from __future__ import annotations

from pydantic import BaseModel, Field

from rag_engine.schemas.document import DocumentChunk


class VectorSearchRequest(BaseModel):
    """Request payload for semantic similarity search in Qdrant."""

    query: str = Field(min_length=1, description="Natural-language search query")
    limit: int = Field(default=5, ge=1, le=50, description="Max results to return")
    document_id: str | None = Field(
        default=None,
        description="Optional document UUID filter",
    )
    filename: str | None = Field(
        default=None,
        description="Optional exact source filename filter",
    )
    collection: str | None = Field(
        default=None,
        description="Optional logical document collection filter",
    )
    score_threshold: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Optional minimum cosine similarity score",
    )


class VectorSearchHit(BaseModel):
    """Single semantic search match returned from Qdrant."""

    chunk_id: str
    score: float
    text: str
    document_id: str
    filename: str
    collection: str = "default"
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)


class VectorSearchResponse(BaseModel):
    """Structured semantic search response."""

    query: str
    collection_name: str
    total_hits: int
    results: list[VectorSearchHit]


class BM25SearchRequest(BaseModel):
    """Request payload for BM25 keyword search over indexed chunks."""

    query: str = Field(min_length=1, description="Exact keywords, IDs, or terms")
    limit: int = Field(default=5, ge=1, le=50, description="Max results to return")
    document_id: str | None = Field(
        default=None,
        description="Optional document UUID filter",
    )
    filename: str | None = Field(
        default=None,
        description="Optional exact source filename filter",
    )
    collection: str | None = Field(
        default=None,
        description="Optional logical document collection filter",
    )


class BM25SearchHit(BaseModel):
    """Single BM25 keyword search match."""

    chunk_id: str
    score: float
    text: str
    document_id: str
    filename: str
    collection: str = "default"
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    matched_terms: list[str] = Field(default_factory=list)


class BM25SearchResponse(BaseModel):
    """Structured BM25 keyword search response."""

    query: str
    collection_name: str
    indexed_chunks: int = Field(ge=0)
    total_hits: int = Field(ge=0)
    results: list[BM25SearchHit]


class HybridSearchRequest(BaseModel):
    """Request payload for Hybrid (Dense + BM25) RRF retrieval."""

    query: str = Field(min_length=1, description="Natural-language or exact-term query")
    limit: int = Field(default=5, ge=1, le=50, description="Top-k results to return")
    offset: int = Field(default=0, ge=0, description="Number of fused results to skip")
    document_id: str | None = Field(
        default=None,
        description="Optional document UUID filter",
    )
    filename: str | None = Field(
        default=None,
        description="Optional exact source filename filter",
    )
    collection: str | None = Field(
        default=None,
        description="Optional logical document collection filter",
    )
    dense_weight: float = Field(
        default=1.0,
        ge=0.0,
        le=10.0,
        description="Relative RRF weight for dense semantic retrieval",
    )
    bm25_weight: float = Field(
        default=1.0,
        ge=0.0,
        le=10.0,
        description="Relative RRF weight for BM25 keyword retrieval",
    )


class HybridSearchHit(BaseModel):
    """Single fused search result with provenance from both retrievers."""

    chunk_id: str
    rrf_score: float
    text: str
    document_id: str
    filename: str
    collection: str = "default"
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    matched_terms: list[str] = Field(default_factory=list)


class HybridSearchResponse(BaseModel):
    """Structured Hybrid RRF retrieval response."""

    query: str
    collection_name: str
    rrf_k: int = Field(ge=1)
    limit: int = Field(default=5, ge=1)
    offset: int = Field(default=0, ge=0)
    has_more: bool = Field(default=False)
    total_hits: int = Field(ge=0)
    results: list[HybridSearchHit]


class CollectionInspectionResponse(BaseModel):
    """Qdrant collection configuration and point statistics."""

    collection_name: str
    exists: bool
    status: str
    points_count: int = Field(ge=0)
    indexed_vectors_count: int = Field(ge=0)
    vector_size: int | None = None
    distance: str | None = None


class DocumentDeleteResponse(BaseModel):
    """Result of deleting all indexed vectors for a document."""

    document_id: str
    collection_name: str
    deleted_points: int = Field(ge=0)


class DocumentIndexResponse(BaseModel):
    """Response returned after full PDF ingestion, embedding, and Qdrant indexing."""

    document_id: str
    filename: str
    collection: str = "default"
    content_hash: str = ""
    stored_path: str
    page_count: int = Field(ge=1)
    chunk_count: int = Field(ge=1)
    indexed_vectors: int = Field(ge=1)
    collection_name: str
    embedding_model: str
    embedding_dimension: int
    chunks: list[DocumentChunk]
