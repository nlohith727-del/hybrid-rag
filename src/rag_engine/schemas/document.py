"""Pydantic schemas for document ingestion requests and responses."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PageContent(BaseModel):
    """Extracted text and metadata for a single PDF page."""

    page_number: int = Field(ge=1, description="1-based page index within the PDF")
    text: str = Field(description="Extracted UTF-8 text from this page")
    char_count: int = Field(ge=0, description="Number of characters on this page")


class ChunkMetadata(BaseModel):
    """Source and position metadata attached to a text chunk."""

    document_id: str = Field(description="Parent document UUIDv4")
    filename: str = Field(description="Sanitized source filename")
    collection: str = Field(default="default", description="Logical document collection")
    page_number: int = Field(ge=1, description="1-based source page number")
    chunk_index: int = Field(ge=0, description="0-based sequential chunk index")
    start_char: int = Field(ge=0, description="Inclusive start offset on the page")
    end_char: int = Field(ge=1, description="Exclusive end offset on the page")
    char_count: int = Field(ge=1, description="Number of characters in chunk text")


class DocumentChunk(BaseModel):
    """A single text chunk ready for embedding and indexing."""

    chunk_id: str = Field(description="Unique deterministic UUID for this chunk")
    text: str = Field(description="Chunk text content")
    metadata: ChunkMetadata = Field(description="Provenance metadata for verification")


class DocumentUploadResponse(BaseModel):
    """Structured response returned after successful PDF ingestion."""

    document_id: str = Field(description="Unique UUIDv4 identifier for the document")
    filename: str = Field(description="Sanitized original filename")
    collection: str = Field(default="default", description="Logical document collection")
    content_hash: str = Field(default="", description="SHA-256 hex digest of PDF bytes")
    stored_path: str = Field(description="Relative or configured path where saved")
    file_size_bytes: int = Field(ge=1, description="Uploaded file size in bytes")
    page_count: int = Field(ge=1, description="Total number of pages in the PDF")
    total_characters: int = Field(ge=1, description="Total extracted characters")
    chunk_count: int = Field(ge=0, description="Total number of chunks produced")
    pages: list[PageContent] = Field(description="Per-page extracted text and counts")
    chunks: list[DocumentChunk] = Field(
        default_factory=list,
        description="Overlapping chunks with document and page metadata",
    )
