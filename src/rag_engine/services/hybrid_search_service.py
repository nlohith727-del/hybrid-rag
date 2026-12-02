"""Hybrid retrieval service combining Dense search and BM25 via Reciprocal Rank Fusion."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

from rag_engine.core.logging import get_logger
from rag_engine.schemas.vector_store import (
    BM25SearchHit,
    HybridSearchHit,
    VectorSearchHit,
)
from rag_engine.services.bm25_service import BM25SearchService
from rag_engine.services.embedding_service import EmbeddingService
from rag_engine.services.vector_store_service import QdrantVectorStoreService

logger = get_logger(__name__)

_BM25_CACHE_LOCK = threading.Lock()
_BM25_CORPUS_CACHE: OrderedDict[tuple[object, int], BM25SearchService] = OrderedDict()
_MAX_BM25_CACHE_ENTRIES = 8


def get_cached_bm25_service(
    vector_store: QdrantVectorStoreService,
) -> BM25SearchService:
    """Return a cached BM25SearchService for the collection's current corpus version."""
    corpus_key = getattr(vector_store, "corpus_key", None)
    corpus_version = getattr(vector_store, "corpus_version", None)
    if corpus_key is None or corpus_version is None:
        return BM25SearchService(vector_store.list_chunks())

    cache_id = (corpus_key, int(corpus_version))
    with _BM25_CACHE_LOCK:
        cached = _BM25_CORPUS_CACHE.get(cache_id)
        if cached is not None:
            _BM25_CORPUS_CACHE.move_to_end(cache_id)
            return cached

    chunks = vector_store.list_chunks()
    service = BM25SearchService(chunks)

    with _BM25_CACHE_LOCK:
        _BM25_CORPUS_CACHE[cache_id] = service
        _BM25_CORPUS_CACHE.move_to_end(cache_id)
        while len(_BM25_CORPUS_CACHE) > _MAX_BM25_CACHE_ENTRIES:
            _BM25_CORPUS_CACHE.popitem(last=False)
    return service


def reciprocal_rank_fusion(
    dense_hits: Sequence[VectorSearchHit],
    bm25_hits: Sequence[BM25SearchHit],
    limit: int = 5,
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[HybridSearchHit]:
    """Fuse dense and BM25 ranked lists using weighted Reciprocal Rank Fusion (RRF).

    Score formula per chunk `d`:
        RRF(d) = dense_weight / (rrf_k + dense_rank(d))
               + bm25_weight  / (rrf_k + bm25_rank(d))

    Chunks appearing in both lists are deduplicated by `chunk_id`, accumulate
    contributions from both retrievers, and preserve full metadata and ranks.
    """
    if limit <= 0:
        raise ValueError("limit must be a positive integer.")
    if rrf_k <= 0:
        raise ValueError("rrf_k must be a positive integer.")
    if dense_weight < 0.0 or bm25_weight < 0.0:
        raise ValueError("Retriever weights must be non-negative.")
    if dense_weight == 0.0 and bm25_weight == 0.0:
        raise ValueError("At least one retriever weight must be greater than zero.")

    merged: dict[str, dict[str, Any]] = {}

    if dense_weight > 0.0:
        for rank, hit in enumerate(dense_hits, start=1):
            entry = merged.setdefault(
                hit.chunk_id,
                {
                    "chunk_id": hit.chunk_id,
                    "rrf_score": 0.0,
                    "text": hit.text,
                    "document_id": hit.document_id,
                    "filename": hit.filename,
                    "collection": hit.collection,
                    "page_number": hit.page_number,
                    "chunk_index": hit.chunk_index,
                    "dense_rank": None,
                    "dense_score": None,
                    "bm25_rank": None,
                    "bm25_score": None,
                    "matched_terms": [],
                },
            )
            entry["rrf_score"] += dense_weight / (rrf_k + rank)
            entry["dense_rank"] = rank
            entry["dense_score"] = hit.score

    if bm25_weight > 0.0:
        for rank, hit in enumerate(bm25_hits, start=1):
            entry = merged.setdefault(
                hit.chunk_id,
                {
                    "chunk_id": hit.chunk_id,
                    "rrf_score": 0.0,
                    "text": hit.text,
                    "document_id": hit.document_id,
                    "filename": hit.filename,
                    "collection": hit.collection,
                    "page_number": hit.page_number,
                    "chunk_index": hit.chunk_index,
                    "dense_rank": None,
                    "dense_score": None,
                    "bm25_rank": None,
                    "bm25_score": None,
                    "matched_terms": [],
                },
            )
            entry["rrf_score"] += bm25_weight / (rrf_k + rank)
            entry["bm25_rank"] = rank
            entry["bm25_score"] = hit.score
            entry["matched_terms"] = list(hit.matched_terms)

    ranked_entries = sorted(
        merged.values(),
        key=lambda item: (
            -item["rrf_score"],
            item["dense_rank"] if item["dense_rank"] is not None else 10**9,
            item["bm25_rank"] if item["bm25_rank"] is not None else 10**9,
            item["chunk_id"],
        ),
    )

    return [HybridSearchHit(**entry) for entry in ranked_entries[:limit]]


class HybridSearchService:
    """Executes dense semantic search and BM25 keyword search, fusing results with RRF."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: QdrantVectorStoreService,
        rrf_k: int = 60,
        candidate_multiplier: int = 3,
        bm25_service: BM25SearchService | None = None,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be a positive integer.")
        if candidate_multiplier <= 0:
            raise ValueError("candidate_multiplier must be a positive integer.")

        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self._rrf_k = rrf_k
        self._candidate_multiplier = candidate_multiplier
        self._bm25_service = bm25_service

    @property
    def rrf_k(self) -> int:
        """Configured RRF rank damping constant."""
        return self._rrf_k

    def search(
        self,
        query: str,
        limit: int = 5,
        document_id: str | None = None,
        filename: str | None = None,
        collection: str | None = None,
        allowed_document_ids: set[str] | None = None,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> list[HybridSearchHit]:
        """Run dense + BM25 retrieval and return deduplicated top-k RRF results."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Search query cannot be empty.")
        if limit <= 0:
            raise ValueError("limit must be a positive integer.")
        if allowed_document_ids is not None and not allowed_document_ids:
            return []

        candidate_limit = max(limit * self._candidate_multiplier, limit)

        dense_hits: list[VectorSearchHit] = []
        if dense_weight > 0.0:
            query_vector = self._embedding_service.embed_query(cleaned_query)
            dense_hits = self._vector_store.search(
                query_vector=query_vector,
                limit=candidate_limit,
                document_id=document_id,
                filename=filename,
                collection=collection,
                allowed_document_ids=allowed_document_ids,
            )

        bm25_hits: list[BM25SearchHit] = []
        if bm25_weight > 0.0:
            bm25 = self._bm25_service
            if bm25 is None:
                if getattr(self._vector_store, "corpus_key", None) is not None:
                    bm25 = get_cached_bm25_service(self._vector_store)
                else:
                    chunks = self._vector_store.list_chunks(
                        document_id=document_id,
                        filename=filename,
                        collection=collection,
                        allowed_document_ids=allowed_document_ids,
                    )
                    bm25 = BM25SearchService(chunks)
            bm25_hits = bm25.search(
                query=cleaned_query,
                limit=candidate_limit,
                document_id=document_id,
                filename=filename,
                collection=collection,
                allowed_document_ids=allowed_document_ids,
            )

        fused = reciprocal_rank_fusion(
            dense_hits=dense_hits,
            bm25_hits=bm25_hits,
            limit=limit,
            rrf_k=self._rrf_k,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
        )
        logger.info(
            "Hybrid search query=%r dense=%d bm25=%d fused=%d",
            cleaned_query,
            len(dense_hits),
            len(bm25_hits),
            len(fused),
        )
        return fused
