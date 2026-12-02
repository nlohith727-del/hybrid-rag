"""Service layer for validating, extracting, and storing uploaded PDFs."""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from pathlib import Path

from rag_engine.core.config import Settings
from rag_engine.core.exceptions import (
    DuplicateDocumentError,
    EmptyPDFError,
    FileTooLargeError,
    UnsupportedFileTypeError,
)
from rag_engine.core.logging import get_logger
from rag_engine.infrastructure.document_registry import DocumentRegistry
from rag_engine.infrastructure.pdf_extractor import extract_pdf_pages
from rag_engine.infrastructure.storage import sanitize_filename, save_document_bytes
from rag_engine.schemas.document import DocumentUploadResponse
from rag_engine.schemas.registry import DocumentRecord
from rag_engine.services.chunking_service import TextChunkingService

logger = get_logger(__name__)

ALLOWED_PDF_EXTENSIONS: frozenset[str] = frozenset({".pdf"})


class PDFIngestionService:
    """Validates, parses, chunks, deduplicates, and safely persists uploaded PDFs."""

    def __init__(
        self,
        settings: Settings,
        chunking_service: TextChunkingService | None = None,
        registry: DocumentRegistry | None = None,
    ) -> None:
        self._settings = settings
        self._chunking_service = chunking_service or TextChunkingService(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self._registry = registry

    def ingest_pdf(
        self,
        filename: str | None,
        content: bytes,
        collection: str = "default",
        owner_id: str = "system",
        allowed_roles: list[str] | None = None,
        allowed_users: list[str] | None = None,
    ) -> DocumentUploadResponse:
        """Validate an uploaded PDF, extract page text, and save it safely.

        Args:
            filename: Original filename provided by the HTTP client.
            content: Raw uploaded file bytes.

        Returns:
            Structured DocumentUploadResponse with ID, metadata, and per-page text.

        Raises:
            UnsupportedFileTypeError: If the file extension is not `.pdf`.
            EmptyPDFError: If the upload is 0 bytes or contains no extractable text.
            FileTooLargeError: If the upload exceeds `max_upload_size_bytes`.
            InvalidPDFError: If PyMuPDF cannot parse the file as a valid PDF.
        """
        safe_filename = sanitize_filename(filename)
        extension = Path(safe_filename).suffix.lower()
        if extension not in ALLOWED_PDF_EXTENSIONS:
            raise UnsupportedFileTypeError(
                f"Unsupported file type '{extension or 'none'}'. Only .pdf files are allowed."
            )

        file_size = len(content)
        if file_size == 0:
            raise EmptyPDFError("Uploaded file is empty (0 bytes).")

        max_bytes = self._settings.max_upload_size_bytes
        if file_size > max_bytes:
            raise FileTooLargeError(
                f"File size ({file_size} bytes) exceeds the maximum allowed limit "
                f"of {self._settings.max_upload_size_mb} MB ({max_bytes} bytes)."
            )

        target_collection = collection.strip() or "default"
        content_hash = hashlib.sha256(content).hexdigest()

        if self._registry is not None:
            existing = self._registry.find_by_hash(content_hash, target_collection)
            if existing is not None:
                raise DuplicateDocumentError(
                    f"Duplicate document: '{safe_filename}' matches existing document "
                    f"'{existing.document_id}' in collection '{target_collection}'.",
                    existing_document_id=existing.document_id,
                )

        pages = extract_pdf_pages(content)
        document_id = str(uuid.uuid4())
        chunks = self._chunking_service.chunk_pages(
            document_id=document_id,
            filename=safe_filename,
            pages=pages,
            collection=target_collection,
        )
        stored_path = save_document_bytes(
            upload_dir=self._settings.upload_dir,
            document_id=document_id,
            content=content,
        )
        total_characters = sum(page.char_count for page in pages)

        if self._registry is not None:
            normalized_owner = owner_id.strip() or "system"
            if allowed_roles is not None:
                roles_list = [r.lower() for r in allowed_roles if r.strip()]
            elif allowed_users:
                roles_list = []
            elif normalized_owner != "system":
                # Identified user uploads are private to the owner by default
                roles_list = []
            else:
                roles_list = ["*"]

            users_list = (
                [u.strip() for u in allowed_users if u.strip()]
                if allowed_users
                else []
            )
            self._registry.register(
                DocumentRecord(
                    document_id=document_id,
                    filename=safe_filename,
                    content_hash=content_hash,
                    collection=target_collection,
                    owner_id=normalized_owner,
                    allowed_roles=roles_list,
                    allowed_users=users_list,
                    stored_path=stored_path.as_posix(),
                    file_size_bytes=file_size,
                    page_count=len(pages),
                    chunk_count=len(chunks),
                    created_at=datetime.now(timezone.utc).isoformat(),
                )
            )

        logger.info(
            "Ingested PDF document_id=%s filename=%s collection=%s pages=%d chunks=%d chars=%d size=%d",
            document_id,
            safe_filename,
            target_collection,
            len(pages),
            len(chunks),
            total_characters,
            file_size,
        )

        return DocumentUploadResponse(
            document_id=document_id,
            filename=safe_filename,
            collection=target_collection,
            content_hash=content_hash,
            stored_path=stored_path.as_posix(),
            file_size_bytes=file_size,
            page_count=len(pages),
            total_characters=total_characters,
            chunk_count=len(chunks),
            pages=pages,
            chunks=chunks,
        )
