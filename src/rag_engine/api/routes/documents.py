"""Document upload, multi-PDF indexing, listing, status, and deletion API routes."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse

from rag_engine.api.routes.vectors import (
    get_configured_embedding_service,
    get_vector_store_service,
)
from rag_engine.core.config import Settings, get_settings
from rag_engine.core.exceptions import (
    AuthorizationError,
    DocumentIngestionError,
    DocumentNotFoundError,
    DuplicateDocumentError,
    EmptyPDFError,
    FileTooLargeError,
    InvalidPDFError,
    UnsupportedFileTypeError,
)
from rag_engine.infrastructure.audit_logger import AuditLogger
from rag_engine.infrastructure.document_registry import DocumentRegistry
from rag_engine.infrastructure.storage import sanitize_filename
from rag_engine.schemas.document import DocumentUploadResponse
from rag_engine.schemas.errors import APIErrorResponse
from rag_engine.schemas.registry import (
    BatchDocumentResponse,
    BatchDocumentResultItem,
    DocumentIndexingStatusResponse,
    DocumentListResponse,
    DocumentPagesResponse,
    DocumentRecord,
    DocumentRegistryDeleteResponse,
    UserContext,
)
from rag_engine.schemas.vector_store import DocumentIndexResponse
from rag_engine.services.access_control import (
    get_audit_logger,
    get_configured_registry,
    get_user_context,
    parse_csv_list,
)
from rag_engine.services.document_management_service import DocumentManagementService
from rag_engine.services.embedding_service import EmbeddingService
from rag_engine.services.ingestion_service import (
    ALLOWED_PDF_EXTENSIONS,
    PDFIngestionService,
)
from rag_engine.services.vector_store_service import QdrantVectorStoreService

router = APIRouter(prefix="/api/v1/documents", tags=["Documents"])


def get_ingestion_service(
    settings: Settings = Depends(get_settings),
    registry: DocumentRegistry = Depends(get_configured_registry),
) -> PDFIngestionService:
    """Provide a configured PDFIngestionService backed by the DocumentRegistry."""
    return PDFIngestionService(settings=settings, registry=registry)


def get_document_management_service(
    registry: DocumentRegistry = Depends(get_configured_registry),
    vector_store: QdrantVectorStoreService = Depends(get_vector_store_service),
) -> DocumentManagementService:
    """Provide a DocumentManagementService for listing, status, and deletion."""
    return DocumentManagementService(registry=registry, vector_store=vector_store)


async def _read_and_ingest_upload(
    file: UploadFile,
    settings: Settings,
    service: PDFIngestionService,
    collection: str,
    user: UserContext,
    allowed_roles: list[str] | None,
    allowed_users: list[str] | None,
) -> DocumentUploadResponse:
    """Validate extension, read bounded bytes, and ingest a single PDF UploadFile."""
    safe_name = sanitize_filename(file.filename)
    extension = Path(safe_name).suffix.lower()
    if extension not in ALLOWED_PDF_EXTENSIONS:
        await file.close()
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{extension or 'none'}'. Only .pdf files are allowed."
        )

    try:
        content = await file.read(settings.max_upload_size_bytes + 1)
    finally:
        await file.close()

    owner_id = user.user_id if user.user_id != "anonymous" else "system"
    return service.ingest_pdf(
        filename=file.filename,
        content=content,
        collection=collection,
        owner_id=owner_id,
        allowed_roles=allowed_roles,
        allowed_users=allowed_users,
    )


def _map_ingestion_http_error(exc: DocumentIngestionError) -> HTTPException:
    """Convert domain ingestion errors to clean HTTP status codes."""
    if isinstance(exc, UnsupportedFileTypeError):
        return HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        )
    if isinstance(exc, FileTooLargeError):
        return HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=str(exc),
        )
    if isinstance(exc, DuplicateDocumentError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        )
    return HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        detail=str(exc),
    )


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        409: {"model": APIErrorResponse},
        413: {"model": APIErrorResponse},
        415: {"model": APIErrorResponse},
        422: {"model": APIErrorResponse},
    },
    summary="Upload and extract text from a PDF document",
)
async def upload_pdf_document(
    file: UploadFile = File(...),
    collection: str = Form(default="default"),
    allowed_roles: str | None = Form(default=None),
    allowed_users: str | None = Form(default=None),
    settings: Settings = Depends(get_settings),
    service: PDFIngestionService = Depends(get_ingestion_service),
    audit_logger: AuditLogger = Depends(get_audit_logger),
    user: UserContext = Depends(get_user_context),
) -> DocumentUploadResponse:
    """Validate, extract page-level text, deduplicate, and store an uploaded PDF."""
    parsed_roles = parse_csv_list(allowed_roles) if allowed_roles else None
    parsed_users = parse_csv_list(allowed_users) if allowed_users else None
    try:
        result = await _read_and_ingest_upload(
            file=file,
            settings=settings,
            service=service,
            collection=collection,
            user=user,
            allowed_roles=parsed_roles,
            allowed_users=parsed_users,
        )
    except DocumentIngestionError as exc:
        raise _map_ingestion_http_error(exc) from exc

    audit_logger.log_event(
        event_type="DOCUMENT_UPLOADED",
        actor_id=user.user_id,
        resource_id=result.document_id,
        outcome="success",
        detail=f"Uploaded '{result.filename}' to collection '{result.collection}'.",
    )
    return result


@router.post(
    "/index",
    response_model=DocumentIndexResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        409: {"model": APIErrorResponse},
        413: {"model": APIErrorResponse},
        415: {"model": APIErrorResponse},
        422: {"model": APIErrorResponse},
        503: {"model": APIErrorResponse},
    },
    summary="Upload a PDF, generate local embeddings, and index chunks in Qdrant",
)
async def index_pdf_document(
    file: UploadFile = File(...),
    collection: str = Form(default="default"),
    allowed_roles: str | None = Form(default=None),
    allowed_users: str | None = Form(default=None),
    settings: Settings = Depends(get_settings),
    ingestion_service: PDFIngestionService = Depends(get_ingestion_service),
    registry: DocumentRegistry = Depends(get_configured_registry),
    embedding_service: EmbeddingService = Depends(get_configured_embedding_service),
    vector_store: QdrantVectorStoreService = Depends(get_vector_store_service),
    user: UserContext = Depends(get_user_context),
) -> DocumentIndexResponse:
    """Ingest a PDF, convert chunks into dense vectors locally, and store in Qdrant."""
    parsed_roles = parse_csv_list(allowed_roles) if allowed_roles else None
    parsed_users = parse_csv_list(allowed_users) if allowed_users else None

    try:
        upload_result = await _read_and_ingest_upload(
            file=file,
            settings=settings,
            service=ingestion_service,
            collection=collection,
            user=user,
            allowed_roles=parsed_roles,
            allowed_users=parsed_users,
        )
    except DocumentIngestionError as exc:
        raise _map_ingestion_http_error(exc) from exc

    try:
        vectors = embedding_service.embed_chunks(upload_result.chunks)
        indexed_count = vector_store.upsert_chunks(upload_result.chunks, vectors)
    except Exception as exc:
        registry.delete(upload_result.document_id)
        Path(upload_result.stored_path).unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Failed to embed or index document chunks: {exc}",
        ) from exc

    return DocumentIndexResponse(
        document_id=upload_result.document_id,
        filename=upload_result.filename,
        collection=upload_result.collection,
        content_hash=upload_result.content_hash,
        stored_path=upload_result.stored_path,
        page_count=upload_result.page_count,
        chunk_count=upload_result.chunk_count,
        indexed_vectors=indexed_count,
        collection_name=vector_store.collection_name,
        embedding_model=embedding_service.model_name,
        embedding_dimension=embedding_service.dimension,
        chunks=upload_result.chunks,
    )


@router.post(
    "/index-batch",
    response_model=BatchDocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index multiple PDF documents into Qdrant and the registry",
)
async def index_pdf_batch(
    files: list[UploadFile] = File(...),
    collection: str = Form(default="default"),
    allowed_roles: str | None = Form(default=None),
    allowed_users: str | None = Form(default=None),
    settings: Settings = Depends(get_settings),
    ingestion_service: PDFIngestionService = Depends(get_ingestion_service),
    registry: DocumentRegistry = Depends(get_configured_registry),
    embedding_service: EmbeddingService = Depends(get_configured_embedding_service),
    vector_store: QdrantVectorStoreService = Depends(get_vector_store_service),
    user: UserContext = Depends(get_user_context),
) -> BatchDocumentResponse:
    """Ingest, deduplicate, embed, and index multiple PDF files in one request."""
    target_collection = collection.strip() or "default"
    parsed_roles = parse_csv_list(allowed_roles) if allowed_roles else None
    parsed_users = parse_csv_list(allowed_users) if allowed_users else None

    results: list[BatchDocumentResultItem] = []
    succeeded = 0
    duplicates = 0
    failed = 0

    for file in files:
        safe_name = sanitize_filename(file.filename)
        try:
            upload_result = await _read_and_ingest_upload(
                file=file,
                settings=settings,
                service=ingestion_service,
                collection=target_collection,
                user=user,
                allowed_roles=parsed_roles,
                allowed_users=parsed_users,
            )
            try:
                vectors = embedding_service.embed_chunks(upload_result.chunks)
                indexed_count = vector_store.upsert_chunks(upload_result.chunks, vectors)
            except Exception:
                registry.delete(upload_result.document_id)
                Path(upload_result.stored_path).unlink(missing_ok=True)
                raise

            succeeded += 1
            results.append(
                BatchDocumentResultItem(
                    filename=upload_result.filename,
                    status="indexed",
                    document_id=upload_result.document_id,
                    collection=upload_result.collection,
                    page_count=upload_result.page_count,
                    chunk_count=upload_result.chunk_count,
                    indexed_vectors=indexed_count,
                )
            )
        except DuplicateDocumentError as exc:
            duplicates += 1
            results.append(
                BatchDocumentResultItem(
                    filename=safe_name,
                    status="duplicate",
                    document_id=exc.existing_document_id,
                    collection=target_collection,
                    detail=str(exc),
                )
            )
        except (
            EmptyPDFError,
            InvalidPDFError,
            FileTooLargeError,
            UnsupportedFileTypeError,
        ) as exc:
            failed += 1
            results.append(
                BatchDocumentResultItem(
                    filename=safe_name,
                    status="failed",
                    collection=target_collection,
                    detail=str(exc),
                )
            )
        except Exception as exc:
            failed += 1
            results.append(
                BatchDocumentResultItem(
                    filename=safe_name,
                    status="failed",
                    collection=target_collection,
                    detail=f"Indexing failed: {exc}",
                )
            )

    return BatchDocumentResponse(
        collection=target_collection,
        total_files=len(files),
        succeeded=succeeded,
        duplicates=duplicates,
        failed=failed,
        results=results,
    )


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List registered documents with pagination and filters",
)
def list_documents(
    collection: str | None = Query(default=None),
    filename: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    registry: DocumentRegistry = Depends(get_configured_registry),
    user: UserContext = Depends(get_user_context),
) -> DocumentListResponse:
    """Return paginated document metadata records accessible to the caller."""
    manager = DocumentManagementService(registry=registry)
    return manager.list_documents(
        user=user,
        collection=collection,
        filename=filename,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentRecord,
    responses={403: {"model": APIErrorResponse}, 404: {"model": APIErrorResponse}},
    summary="Get metadata for a single registered document",
)
def get_document_metadata(
    document_id: str,
    registry: DocumentRegistry = Depends(get_configured_registry),
    audit_logger: AuditLogger = Depends(get_audit_logger),
    user: UserContext = Depends(get_user_context),
) -> DocumentRecord:
    """Return metadata for `document_id` if it exists and caller is authorized."""
    manager = DocumentManagementService(registry=registry)
    try:
        return manager.get_document(document_id, user)
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except AuthorizationError as exc:
        audit_logger.log_event(
            event_type="DOCUMENT_ACCESS_DENIED",
            actor_id=user.user_id,
            resource_id=document_id,
            outcome="denied",
            detail=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc


@router.get(
    "/{document_id}/status",
    response_model=DocumentIndexingStatusResponse,
    responses={
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
        503: {"model": APIErrorResponse},
    },
    summary="Check live Qdrant indexing status for a registered document",
)
def get_document_indexing_status(
    document_id: str,
    manager: DocumentManagementService = Depends(get_document_management_service),
    user: UserContext = Depends(get_user_context),
) -> DocumentIndexingStatusResponse:
    """Inspect expected chunks vs. indexed vectors in Qdrant for a document."""
    try:
        return manager.get_indexing_status(document_id, user)
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except AuthorizationError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Failed to check document indexing status: {exc}",
        ) from exc


@router.get(
    "/{document_id}/pages",
    response_model=DocumentPagesResponse,
    responses={403: {"model": APIErrorResponse}, 404: {"model": APIErrorResponse}},
    summary="Retrieve page-by-page extracted text for the Source Document Viewer",
)
def get_document_pages(
    document_id: str,
    registry: DocumentRegistry = Depends(get_configured_registry),
    user: UserContext = Depends(get_user_context),
) -> DocumentPagesResponse:
    """Return all extracted pages for an authorized document."""
    manager = DocumentManagementService(registry=registry)
    try:
        return manager.get_document_pages(document_id, user)
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except AuthorizationError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc


@router.get(
    "/{document_id}/file",
    responses={403: {"model": APIErrorResponse}, 404: {"model": APIErrorResponse}},
    summary="Download or preview the stored PDF file for an authorized document",
)
def get_document_file(
    document_id: str,
    registry: DocumentRegistry = Depends(get_configured_registry),
    audit_logger: AuditLogger = Depends(get_audit_logger),
    user: UserContext = Depends(get_user_context),
) -> FileResponse:
    """Stream the original stored PDF file if the caller is authorized."""
    manager = DocumentManagementService(registry=registry)
    try:
        record = manager.get_document(document_id, user)
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except AuthorizationError as exc:
        audit_logger.log_event(
            event_type="DOCUMENT_ACCESS_DENIED",
            actor_id=user.user_id,
            resource_id=document_id,
            outcome="denied",
            detail=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc

    pdf_path = Path(record.stored_path)
    if not pdf_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Stored PDF file for '{document_id}' not found on disk.",
        )

    audit_logger.log_event(
        event_type="DOCUMENT_ACCESSED",
        actor_id=user.user_id,
        resource_id=document_id,
        outcome="success",
        detail=f"Downloaded/viewed '{record.filename}'.",
    )
    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        filename=record.filename,
        headers={"X-Content-Type-Options": "nosniff"},
    )


@router.delete(
    "/{document_id}",
    response_model=DocumentRegistryDeleteResponse,
    responses={
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
        503: {"model": APIErrorResponse},
    },
    summary="Delete a document from Qdrant, local storage, and the registry",
)
def delete_registered_document(
    document_id: str,
    manager: DocumentManagementService = Depends(get_document_management_service),
    audit_logger: AuditLogger = Depends(get_audit_logger),
    user: UserContext = Depends(get_user_context),
) -> DocumentRegistryDeleteResponse:
    """Delete an authorized document across Qdrant, disk storage, and registry."""
    try:
        result = manager.delete_document(document_id, user)
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except AuthorizationError as exc:
        audit_logger.log_event(
            event_type="DOCUMENT_ACCESS_DENIED",
            actor_id=user.user_id,
            resource_id=document_id,
            outcome="denied",
            detail=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Failed to delete document: {exc}",
        ) from exc

    audit_logger.log_event(
        event_type="DOCUMENT_DELETED",
        actor_id=user.user_id,
        resource_id=document_id,
        outcome="success",
        detail=f"Deleted '{result.filename}' ({result.deleted_vectors} vectors).",
    )
    return result
