"""PyMuPDF-based text and page-level metadata extractor."""

from __future__ import annotations

import pymupdf

from rag_engine.core.exceptions import EmptyPDFError, InvalidPDFError
from rag_engine.core.logging import get_logger
from rag_engine.schemas.document import PageContent

logger = get_logger(__name__)


def extract_pdf_pages(file_bytes: bytes) -> list[PageContent]:
    """Extract text page by page from raw PDF bytes using PyMuPDF.

    Args:
        file_bytes: Raw bytes of an uploaded PDF file.

    Returns:
        Ordered list of PageContent items with 1-based page numbers.

    Raises:
        EmptyPDFError: If the file has 0 bytes, 0 pages, or no extractable text.
        InvalidPDFError: If the bytes cannot be parsed as a valid PDF or require a password.
    """
    if not file_bytes:
        raise EmptyPDFError("Uploaded PDF file is empty (0 bytes).")
    if not file_bytes.lstrip().startswith(b"%PDF-"):
        raise InvalidPDFError(
            "Invalid or unreadable PDF file: missing '%PDF-' magic header."
        )

    pages: list[PageContent] = []
    try:
        with pymupdf.open(stream=file_bytes, filetype="pdf") as document:
            if document.needs_pass:
                raise InvalidPDFError(
                    "Password-protected or encrypted PDFs are not supported."
                )
            if document.page_count == 0:
                raise EmptyPDFError("PDF document contains 0 pages.")

            for page_number, page in enumerate(document, start=1):
                extracted_text = page.get_text("text").strip()
                pages.append(
                    PageContent(
                        page_number=page_number,
                        text=extracted_text,
                        char_count=len(extracted_text),
                    )
                )
    except (EmptyPDFError, InvalidPDFError):
        raise
    except (pymupdf.FileDataError, RuntimeError, ValueError) as exc:
        logger.warning("Failed to parse PDF document: %s", exc)
        raise InvalidPDFError(f"Invalid or unreadable PDF file: {exc}") from exc

    total_characters = sum(page.char_count for page in pages)
    if total_characters == 0:
        raise EmptyPDFError(
            "PDF contains no extractable text. It may be blank or a scanned "
            "image-only PDF requiring OCR."
        )

    return pages
