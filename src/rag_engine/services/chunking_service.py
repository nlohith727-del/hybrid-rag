"""Document chunking service with overlap and page-level provenance metadata."""

from __future__ import annotations

import uuid

from rag_engine.core.logging import get_logger
from rag_engine.schemas.document import ChunkMetadata, DocumentChunk, PageContent

logger = get_logger(__name__)

_BOUNDARY_SEPARATORS: tuple[tuple[str, int], ...] = (
    ("\n\n", 0),
    ("\n", 0),
    (". ", 1),
    ("? ", 1),
    ("! ", 1),
    (" ", 0),
)


class TextChunkingService:
    """Splits extracted PDF pages into overlapping chunks with provenance metadata."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative.")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size.")

        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    @property
    def chunk_size(self) -> int:
        """Configured maximum chunk length in characters."""
        return self._chunk_size

    @property
    def chunk_overlap(self) -> int:
        """Configured overlap between consecutive chunks in characters."""
        return self._chunk_overlap

    @staticmethod
    def _find_split_end(text: str, max_end: int, min_end: int) -> int:
        """Prefer splitting on paragraph, sentence, or word boundaries."""
        if min_end >= max_end:
            return max_end

        for separator, offset in _BOUNDARY_SEPARATORS:
            pos = text.rfind(separator, min_end, max_end)
            if pos != -1:
                candidate = pos + offset
                if candidate >= min_end:
                    return candidate

        return max_end

    def chunk_pages(
        self,
        document_id: str,
        filename: str,
        pages: list[PageContent],
        collection: str = "default",
    ) -> list[DocumentChunk]:
        """Split extracted PDF pages into overlapping chunks while preserving metadata.

        Args:
            document_id: Unique parent document UUIDv4.
            filename: Sanitized source filename.
            pages: Ordered list of extracted PageContent objects.

        Returns:
            Ordered list of DocumentChunk items with unique IDs and page metadata.
        """
        chunks: list[DocumentChunk] = []
        chunk_index = 0

        for page in pages:
            page_text = page.text.strip()
            if not page_text:
                continue

            text_length = len(page_text)
            if text_length <= self._chunk_size:
                chunk_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"{document_id}:{page.page_number}:{chunk_index}:0:{text_length}",
                    )
                )
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        text=page_text,
                        metadata=ChunkMetadata(
                            document_id=document_id,
                            filename=filename,
                            collection=collection,
                            page_number=page.page_number,
                            chunk_index=chunk_index,
                            start_char=0,
                            end_char=text_length,
                            char_count=text_length,
                        ),
                    )
                )
                chunk_index += 1
                continue

            start = 0

            while start < text_length:
                raw_end = min(start + self._chunk_size, text_length)
                if raw_end == text_length:
                    end = text_length
                else:
                    min_end = max(
                        start + self._chunk_overlap + 1,
                        start + (self._chunk_size // 2),
                    )
                    end = self._find_split_end(page_text, raw_end, min_end)

                raw_slice = page_text[start:end]
                cleaned_text = raw_slice.strip()

                if cleaned_text:
                    leading_ws = len(raw_slice) - len(raw_slice.lstrip())
                    actual_start = start + leading_ws
                    actual_end = actual_start + len(cleaned_text)
                    chunk_id = str(
                        uuid.uuid5(
                            uuid.NAMESPACE_URL,
                            f"{document_id}:{chunk_index}",
                        )
                    )
                    chunks.append(
                        DocumentChunk(
                            chunk_id=chunk_id,
                            text=cleaned_text,
                            metadata=ChunkMetadata(
                                document_id=document_id,
                                filename=filename,
                                collection=collection,
                                page_number=page.page_number,
                                chunk_index=chunk_index,
                                start_char=actual_start,
                                end_char=actual_end,
                                char_count=len(cleaned_text),
                            ),
                        )
                    )
                    chunk_index += 1

                if raw_end == text_length:
                    break

                start = max(end - self._chunk_overlap, start + 1)

        logger.info(
            "Chunked document_id=%s pages=%d chunks=%d (size=%d, overlap=%d)",
            document_id,
            len(pages),
            len(chunks),
            self._chunk_size,
            self._chunk_overlap,
        )
        return chunks
