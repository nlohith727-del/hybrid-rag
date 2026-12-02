"""Business logic service for managing registered documents and indexing state."""

from __future__ import annotations

from pathlib import Path

from rag_engine.core.exceptions import DocumentNotFoundError
from rag_engine.infrastructure.document_registry import DocumentRegistry
from rag_engine.infrastructure.pdf_extractor import extract_pdf_pages
from rag_engine.schemas.registry import (
    DocumentIndexingStatusResponse,
    DocumentListResponse,
    DocumentPagesResponse,
    DocumentRecord,
    DocumentRegistryDeleteResponse,
    UserContext,
)
from rag_engine.services.access_control import AccessControlService
from rag_engine.services.vector_store_service import QdrantVectorStoreService


class DocumentManagementService:
    """Coordinates document listing, details, indexing status, and deletion."""

    def __init__(
        self,
        registry: DocumentRegistry,
        vector_store: QdrantVectorStoreService | None = None,
    ) -> None:
        self._registry = registry
        self._vector_store = vector_store

    def list_documents(
        self,
        user: UserContext,
        collection: str | None = None,
        filename: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> DocumentListResponse:
        """List authorized documents with optional filters and pagination."""
        records = self._registry.list_documents(
            collection=collection,
            filename=filename,
        )
        accessible = AccessControlService.filter_accessible_documents(records, user)
        total = len(accessible)
        page_items = accessible[offset : offset + limit]
        return DocumentListResponse(
            total=total,
            limit=limit,
            offset=offset,
            has_more=(offset + len(page_items)) < total,
            documents=page_items,
        )

    def get_document(self, document_id: str, user: UserContext) -> DocumentRecord:
        """Return document metadata after checking existence and read access."""
        record = self._registry.get(document_id)
        if record is None:
            raise DocumentNotFoundError(f"Document '{document_id}' not found.")
        AccessControlService.assert_can_read(record, user)
        return record

    def get_indexing_status(
        self,
        document_id: str,
        user: UserContext,
    ) -> DocumentIndexingStatusResponse:
        """Check whether a registered document's vectors exist in Qdrant."""
        if self._vector_store is None:
            raise RuntimeError("vector_store is required to inspect indexing status.")

        record = self.get_document(document_id, user)
        indexed_vectors = self._vector_store.count_document_vectors(document_id)
        file_exists = Path(record.stored_path).exists()

        if record.chunk_count > 0 and indexed_vectors >= record.chunk_count:
            status_label = "indexed"
        elif indexed_vectors > 0:
            status_label = "partial"
        else:
            status_label = "pending"

        return DocumentIndexingStatusResponse(
            document_id=record.document_id,
            filename=record.filename,
            collection=record.collection,
            indexing_status=status_label,
            expected_chunks=record.chunk_count,
            indexed_vectors=indexed_vectors,
            file_exists=file_exists,
            qdrant_collection=self._vector_store.collection_name,
            created_at=record.created_at,
        )

    def get_document_pages(
        self,
        document_id: str,
        user: UserContext,
    ) -> DocumentPagesResponse:
        """Return page-by-page text for an authorized document."""
        record = self.get_document(document_id, user)
        pdf_path = Path(record.stored_path)
        if not pdf_path.exists():
            raise DocumentNotFoundError(
                f"Stored PDF file for document '{document_id}' was not found on disk."
            )
        pages = extract_pdf_pages(pdf_path.read_bytes())
        return DocumentPagesResponse(
            document_id=record.document_id,
            filename=record.filename,
            collection=record.collection,
            page_count=len(pages),
            pages=pages,
        )

    def delete_document(
        self,
        document_id: str,
        user: UserContext,
    ) -> DocumentRegistryDeleteResponse:
        """Delete an authorized document from Qdrant, local disk, and registry."""
        if self._vector_store is None:
            raise RuntimeError("vector_store is required to delete a document.")

        record = self._registry.get(document_id)
        if record is None:
            raise DocumentNotFoundError(f"Document '{document_id}' not found.")
        AccessControlService.assert_can_delete(record, user)

        deleted_vectors = self._vector_store.delete_document(document_id)
        stored_file = Path(record.stored_path)
        file_deleted = False
        if stored_file.exists():
            stored_file.unlink()
            file_deleted = True

        self._registry.delete(document_id)
        return DocumentRegistryDeleteResponse(
            document_id=document_id,
            filename=record.filename,
            collection=record.collection,
            deleted_vectors=deleted_vectors,
            file_deleted=file_deleted,
        )
