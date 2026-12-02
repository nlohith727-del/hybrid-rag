"""Pydantic schemas for the document registry, batch uploads, and access control."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from rag_engine.schemas.document import PageContent


class UserContext(BaseModel):
    """Caller identity and role memberships used for document-level ACL checks."""

    user_id: str = Field(default="anonymous")
    roles: list[str] = Field(default_factory=list)


class DocumentRecord(BaseModel):
    """Metadata record persisted in the document registry for each uploaded PDF."""

    document_id: str
    filename: str
    content_hash: str
    collection: str = "default"
    owner_id: str = "system"
    allowed_roles: list[str] = Field(default_factory=lambda: ["*"])
    allowed_users: list[str] = Field(default_factory=list)
    stored_path: str
    file_size_bytes: int = Field(ge=1)
    page_count: int = Field(ge=1)
    chunk_count: int = Field(ge=0)
    created_at: str


class DocumentPagesResponse(BaseModel):
    """Page-by-page extracted text for the frontend Source Document Viewer."""

    document_id: str
    filename: str
    collection: str
    page_count: int = Field(ge=1)
    pages: list[PageContent] = Field(default_factory=list)


class DocumentListResponse(BaseModel):
    """Paginated response returned when listing registered documents."""

    total: int = Field(ge=0)
    limit: int = Field(default=20, ge=1)
    offset: int = Field(default=0, ge=0)
    has_more: bool = Field(default=False)
    documents: list[DocumentRecord] = Field(default_factory=list)


class DocumentIndexingStatusResponse(BaseModel):
    """Live indexing verification status combining registry, disk, and Qdrant."""

    document_id: str
    filename: str
    collection: str
    indexing_status: Literal["indexed", "partial", "pending"]
    expected_chunks: int = Field(ge=0)
    indexed_vectors: int = Field(ge=0)
    file_exists: bool
    qdrant_collection: str
    created_at: str


class DocumentPagesResponse(BaseModel):
    """Page-by-page extracted text for the frontend Source Document Viewer."""

    document_id: str
    filename: str
    collection: str
    page_count: int = Field(ge=1)
    pages: list[PageContent] = Field(default_factory=list)


class DocumentRegistryDeleteResponse(BaseModel):
    """Result of deleting a document across Qdrant, disk storage, and registry."""

    document_id: str
    filename: str
    collection: str
    deleted_vectors: int = Field(ge=0)
    file_deleted: bool


class BatchDocumentResultItem(BaseModel):
    """Per-file outcome in a multi-PDF upload or index batch request."""

    filename: str
    status: Literal["indexed", "uploaded", "duplicate", "failed"]
    document_id: str | None = None
    collection: str = "default"
    page_count: int | None = None
    chunk_count: int | None = None
    indexed_vectors: int | None = None
    detail: str | None = None


class BatchDocumentResponse(BaseModel):
    """Summary response for multi-PDF batch ingestion."""

    collection: str
    total_files: int = Field(ge=0)
    succeeded: int = Field(ge=0)
    duplicates: int = Field(ge=0)
    failed: int = Field(ge=0)
    results: list[BatchDocumentResultItem] = Field(default_factory=list)
