"""Domain exceptions for document ingestion and processing."""

from __future__ import annotations


class DocumentIngestionError(ValueError):
    """Base exception for PDF validation and extraction failures."""


class UnsupportedFileTypeError(DocumentIngestionError):
    """Raised when an uploaded file does not have a supported extension."""


class FileTooLargeError(DocumentIngestionError):
    """Raised when an uploaded file exceeds the configured maximum size."""


class InvalidPDFError(DocumentIngestionError):
    """Raised when a file cannot be parsed as a valid PDF."""


class EmptyPDFError(DocumentIngestionError):
    """Raised when a PDF is 0 bytes, has 0 pages, or contains no extractable text."""


class LLMServiceError(RuntimeError):
    """Raised when the configured LLM provider fails or is unreachable."""


class DuplicateDocumentError(DocumentIngestionError):
    """Raised when an identical PDF already exists in the target collection."""

    def __init__(self, message: str, existing_document_id: str) -> None:
        super().__init__(message)
        self.existing_document_id = existing_document_id


class DocumentNotFoundError(LookupError):
    """Raised when a requested document ID does not exist in the registry."""


class AuthorizationError(PermissionError):
    """Raised when a user lacks permission to access or modify a document."""


class AuthenticationError(PermissionError):
    """Raised when credentials, bearer tokens, or API keys are invalid or missing."""


class UserAlreadyExistsError(ValueError):
    """Raised when registering a username that already exists."""
