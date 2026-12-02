"""BM25 keyword retrieval service with code-aware tokenization."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from rag_engine.core.logging import get_logger
from rag_engine.schemas.document import DocumentChunk
from rag_engine.schemas.vector_store import BM25SearchHit

logger = get_logger(__name__)

_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*")
_SUBTOKEN_SPLIT_PATTERN = re.compile(r"[-_.]")
_BM25_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text while preserving compound IDs/codes and dropping stopwords.

    Example:
        "See policy ERR-4042 and ISO_27001."
        -> ["see", "policy", "err-4042", "err", "4042", "iso_27001", "iso", "27001"]
    """
    tokens: list[str] = []
    for match in _TOKEN_PATTERN.finditer(text.lower()):
        whole_token = match.group(0)
        if whole_token in _BM25_STOPWORDS:
            continue
        tokens.append(whole_token)

        if any(sep in whole_token for sep in ("-", "_", ".")):
            for part in _SUBTOKEN_SPLIT_PATTERN.split(whole_token):
                if part and part not in _BM25_STOPWORDS:
                    tokens.append(part)
    return tokens


class PositiveBM25Okapi(BM25Okapi):
    """BM25Okapi using Lucene's strictly non-negative IDF formula.

    Standard Okapi IDF can become zero or negative on very small corpora
    (e.g., 1-2 chunks). Using ln(1 + (N - df + 0.5) / (df + 0.5)) preserves
    relative rarity ranking while keeping positive scores for matching chunks
    and 0.0 for non-matching chunks.
    """

    def _calc_idf(self, nd: dict[str, int]) -> None:
        for word, freq in nd.items():
            self.idf[word] = math.log(
                1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5)
            )


class BM25SearchService:
    """In-memory BM25 keyword search index over DocumentChunk objects."""

    def __init__(self, chunks: Sequence[DocumentChunk] | None = None) -> None:
        self._chunks: list[DocumentChunk] = []
        self._tokenized_corpus: list[list[str]] = []
        self._token_sets: list[set[str]] = []
        self._bm25: PositiveBM25Okapi | None = None

        if chunks is not None:
            self.build_index(chunks)

    @property
    def indexed_count(self) -> int:
        """Number of chunks currently indexed for BM25 search."""
        return len(self._chunks)

    def build_index(self, chunks: Sequence[DocumentChunk]) -> int:
        """Tokenize chunks and construct a searchable BM25 index."""
        self._chunks = list(chunks)
        self._tokenized_corpus = [
            tokenize_for_bm25(chunk.text) for chunk in self._chunks
        ]
        self._token_sets = [set(tokens) for tokens in self._tokenized_corpus]

        if not self._chunks or not any(self._tokenized_corpus):
            self._bm25 = None
            return 0

        self._bm25 = PositiveBM25Okapi(self._tokenized_corpus)
        logger.info("Built BM25 index over %d chunks", len(self._chunks))
        return len(self._chunks)

    def search(
        self,
        query: str,
        limit: int = 5,
        document_id: str | None = None,
        filename: str | None = None,
        collection: str | None = None,
        allowed_document_ids: set[str] | None = None,
    ) -> list[BM25SearchHit]:
        """Retrieve top chunks matching exact query keywords and rare terms."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Search query cannot be empty.")
        if limit <= 0:
            raise ValueError("limit must be a positive integer.")

        if self._bm25 is None or not self._chunks:
            return []
        if allowed_document_ids is not None and not allowed_document_ids:
            return []

        query_tokens = tokenize_for_bm25(cleaned_query)
        if not query_tokens:
            return []

        query_token_set = set(query_tokens)
        scores = self._bm25.get_scores(query_tokens)

        scored_indices: list[tuple[int, float]] = []
        for idx, raw_score in enumerate(scores):
            score = float(raw_score)
            if score <= 0.0:
                continue
            chunk = self._chunks[idx]
            if (
                allowed_document_ids is not None
                and chunk.metadata.document_id not in allowed_document_ids
            ):
                continue
            if document_id and chunk.metadata.document_id != document_id:
                continue
            if filename and chunk.metadata.filename != filename:
                continue
            if collection and chunk.metadata.collection != collection:
                continue
            scored_indices.append((idx, score))

        scored_indices.sort(key=lambda item: item[1], reverse=True)

        hits: list[BM25SearchHit] = []
        for idx, score in scored_indices[:limit]:
            chunk = self._chunks[idx]
            matched = sorted(query_token_set.intersection(self._token_sets[idx]))
            hits.append(
                BM25SearchHit(
                    chunk_id=chunk.chunk_id,
                    score=score,
                    text=chunk.text,
                    document_id=chunk.metadata.document_id,
                    filename=chunk.metadata.filename,
                    collection=chunk.metadata.collection,
                    page_number=chunk.metadata.page_number,
                    chunk_index=chunk.metadata.chunk_index,
                    matched_terms=matched,
                )
            )
        return hits
