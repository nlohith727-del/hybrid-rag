"""Qdrant vector store service for collection setup, upsert, search, and deletion."""

from __future__ import annotations

import threading
from collections.abc import Sequence

from qdrant_client import QdrantClient
from qdrant_client.http import models

from rag_engine.core.logging import get_logger
from rag_engine.schemas.document import ChunkMetadata, DocumentChunk
from rag_engine.schemas.vector_store import (
    CollectionInspectionResponse,
    VectorSearchHit,
)

logger = get_logger(__name__)

_STATE_LOCK = threading.Lock()
_VERIFIED_COLLECTIONS: set[tuple[str | int, str]] = set()
_CORPUS_VERSIONS: dict[tuple[str | int, str], int] = {}


def _collection_cache_key(client: QdrantClient, collection_name: str) -> tuple[str | int, str]:
    rest_uri = getattr(getattr(client, "_client", None), "rest_uri", None)
    endpoint: str | int = str(rest_uri) if rest_uri else id(client)
    return (endpoint, collection_name)


class QdrantVectorStoreService:
    """Manages dense vector storage, semantic retrieval, inspection, and deletion."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        vector_size: int = 384,
        distance: models.Distance = models.Distance.COSINE,
    ) -> None:
        if vector_size <= 0:
            raise ValueError("vector_size must be a positive integer.")

        self._client = client
        self._collection_name = collection_name
        self._vector_size = vector_size
        self._distance = distance

    @property
    def collection_name(self) -> str:
        """Target Qdrant collection name."""
        return self._collection_name

    @property
    def corpus_key(self) -> tuple[str | int, str]:
        """Cache key identifying `(endpoint, collection_name)`."""
        return _collection_cache_key(self._client, self._collection_name)

    @property
    def corpus_version(self) -> int:
        """Monotonic mutation counter incremented on vector upsert or deletion."""
        key = self.corpus_key
        with _STATE_LOCK:
            return _CORPUS_VERSIONS.get(key, 0)

    def _bump_corpus_version(self) -> None:
        key = self.corpus_key
        with _STATE_LOCK:
            _CORPUS_VERSIONS[key] = _CORPUS_VERSIONS.get(key, 0) + 1

    def _collection_is_ready(self) -> bool:
        key = self.corpus_key
        with _STATE_LOCK:
            if key in _VERIFIED_COLLECTIONS:
                return True
        if self._client.collection_exists(self._collection_name):
            with _STATE_LOCK:
                _VERIFIED_COLLECTIONS.add(key)
            return True
        return False

    def ensure_collection(self) -> bool:
        """Create the Qdrant collection with tuned HNSW/payload settings if missing.

        Returns:
            True if a new collection was created, False if it already existed.
        """
        key = self.corpus_key
        with _STATE_LOCK:
            already_verified = key in _VERIFIED_COLLECTIONS
        if already_verified:
            return False

        if self._client.collection_exists(self._collection_name):
            info = self._client.get_collection(self._collection_name)
            vectors_cfg = info.config.params.vectors
            existing_size = getattr(vectors_cfg, "size", None)
            if existing_size is not None and existing_size != self._vector_size:
                raise ValueError(
                    f"Collection '{self._collection_name}' expects vector dimension "
                    f"{existing_size}, but configured embedding dimension is {self._vector_size}."
                )
            with _STATE_LOCK:
                _VERIFIED_COLLECTIONS.add(key)
            return False

        self._client.create_collection(
            collection_name=self._collection_name,
            vectors_config=models.VectorParams(
                size=self._vector_size,
                distance=self._distance,
                hnsw_config=models.HnswConfigDiff(m=16, ef_construct=128),
                on_disk=False,
            ),
            optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10000),
            on_disk_payload=True,
        )
        for field_name in ("document_id", "filename", "collection"):
            self._client.create_payload_index(
                collection_name=self._collection_name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=False,
            )
        with _STATE_LOCK:
            _VERIFIED_COLLECTIONS.add(key)
        logger.info(
            "Created Qdrant collection '%s' (size=%d, distance=%s, hnsw_m=16)",
            self._collection_name,
            self._vector_size,
            self._distance.value,
        )
        return True

    def upsert_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        vectors: Sequence[Sequence[float]],
        batch_size: int = 128,
    ) -> int:
        """Store chunk vectors alongside original text and provenance metadata."""
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match vector count ({len(vectors)})."
            )
        if not chunks:
            return 0

        self.ensure_collection()

        points: list[models.PointStruct] = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            if len(vector) != self._vector_size:
                raise ValueError(
                    f"Vector for chunk '{chunk.chunk_id}' has dimension {len(vector)}, "
                    f"expected {self._vector_size}."
                )
            points.append(
                models.PointStruct(
                    id=chunk.chunk_id,
                    vector=[float(v) for v in vector],
                    payload={
                        "text": chunk.text,
                        "document_id": chunk.metadata.document_id,
                        "filename": chunk.metadata.filename,
                        "collection": chunk.metadata.collection,
                        "page_number": chunk.metadata.page_number,
                        "chunk_index": chunk.metadata.chunk_index,
                        "start_char": chunk.metadata.start_char,
                        "end_char": chunk.metadata.end_char,
                        "char_count": chunk.metadata.char_count,
                    },
                )
            )

        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]
            self._client.upsert(
                collection_name=self._collection_name,
                points=batch,
                wait=True,
            )

        self._bump_corpus_version()
        logger.info(
            "Upserted %d vectors into Qdrant collection '%s'",
            len(points),
            self._collection_name,
        )
        return len(points)

    @staticmethod
    def _build_filter(
        document_id: str | None = None,
        filename: str | None = None,
        collection: str | None = None,
        allowed_document_ids: set[str] | None = None,
    ) -> tuple[bool, models.Filter | None]:
        """Build a Qdrant payload Filter, returning `(is_empty_acl, filter)`."""
        conditions: list[models.Condition] = []
        if allowed_document_ids is not None:
            if not allowed_document_ids:
                return True, None
            if document_id and document_id not in allowed_document_ids:
                return True, None
            conditions.append(
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchAny(any=sorted(allowed_document_ids)),
                )
            )
        if document_id:
            conditions.append(
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            )
        if filename:
            conditions.append(
                models.FieldCondition(
                    key="filename",
                    match=models.MatchValue(value=filename),
                )
            )
        if collection:
            conditions.append(
                models.FieldCondition(
                    key="collection",
                    match=models.MatchValue(value=collection),
                )
            )
        if not conditions:
            return False, None
        return False, models.Filter(must=conditions)

    def search(
        self,
        query_vector: Sequence[float],
        limit: int = 5,
        document_id: str | None = None,
        filename: str | None = None,
        collection: str | None = None,
        allowed_document_ids: set[str] | None = None,
        score_threshold: float | None = None,
    ) -> list[VectorSearchHit]:
        """Search Qdrant for the most semantically similar chunks."""
        if len(query_vector) != self._vector_size:
            raise ValueError(
                f"Query vector dimension {len(query_vector)} does not match "
                f"expected dimension {self._vector_size}."
            )
        if not self._collection_is_ready():
            return []

        empty_acl, query_filter = self._build_filter(
            document_id=document_id,
            filename=filename,
            collection=collection,
            allowed_document_ids=allowed_document_ids,
        )
        if empty_acl:
            return []

        try:
            response = self._client.query_points(
                collection_name=self._collection_name,
                query=[float(v) for v in query_vector],
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
                score_threshold=score_threshold,
            )
        except Exception:
            with _STATE_LOCK:
                _VERIFIED_COLLECTIONS.discard(self.corpus_key)
            if not self._client.collection_exists(self._collection_name):
                return []
            raise

        hits: list[VectorSearchHit] = []
        for point in response.points:
            payload = point.payload or {}
            hits.append(
                VectorSearchHit(
                    chunk_id=str(point.id),
                    score=float(point.score),
                    text=str(payload.get("text", "")),
                    document_id=str(payload.get("document_id", "")),
                    filename=str(payload.get("filename", "")),
                    collection=str(payload.get("collection", "default")),
                    page_number=int(payload.get("page_number", 1)),
                    chunk_index=int(payload.get("chunk_index", 0)),
                )
            )
        return hits

    def delete_document(self, document_id: str) -> int:
        """Delete all stored vectors belonging to a specific document ID."""
        if not self._client.collection_exists(self._collection_name):
            return 0

        doc_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        )
        count_result = self._client.count(
            collection_name=self._collection_name,
            count_filter=doc_filter,
            exact=True,
        )
        points_to_delete = int(count_result.count)
        if points_to_delete == 0:
            return 0

        self._client.delete(
            collection_name=self._collection_name,
            points_selector=models.FilterSelector(filter=doc_filter),
            wait=True,
        )
        self._bump_corpus_version()
        logger.info(
            "Deleted %d vectors for document_id=%s from '%s'",
            points_to_delete,
            document_id,
            self._collection_name,
        )
        return points_to_delete

    def count_document_vectors(self, document_id: str) -> int:
        """Return the number of vectors currently stored in Qdrant for a document."""
        if not self._client.collection_exists(self._collection_name):
            return 0

        _, doc_filter = self._build_filter(document_id=document_id)
        count_result = self._client.count(
            collection_name=self._collection_name,
            count_filter=doc_filter,
            exact=True,
        )
        return int(count_result.count)

    def inspect_collection(self) -> CollectionInspectionResponse:
        """Return current Qdrant collection status, vector config, and point counts."""
        if not self._client.collection_exists(self._collection_name):
            return CollectionInspectionResponse(
                collection_name=self._collection_name,
                exists=False,
                status="not_created",
                points_count=0,
                indexed_vectors_count=0,
                vector_size=self._vector_size,
                distance=self._distance.value,
            )

        info = self._client.get_collection(self._collection_name)
        vectors_cfg = info.config.params.vectors
        vector_size = getattr(vectors_cfg, "size", None)
        distance_obj = getattr(vectors_cfg, "distance", None)
        distance_str = (
            distance_obj.value
            if hasattr(distance_obj, "value")
            else str(distance_obj) if distance_obj is not None else None
        )
        status_str = (
            info.status.value if hasattr(info.status, "value") else str(info.status)
        )

        return CollectionInspectionResponse(
            collection_name=self._collection_name,
            exists=True,
            status=status_str,
            points_count=int(info.points_count or 0),
            indexed_vectors_count=int(info.indexed_vectors_count or 0),
            vector_size=int(vector_size) if vector_size is not None else None,
            distance=distance_str,
        )

    def list_chunks(
        self,
        document_id: str | None = None,
        filename: str | None = None,
        collection: str | None = None,
        allowed_document_ids: set[str] | None = None,
        batch_size: int = 250,
    ) -> list[DocumentChunk]:
        """Load stored chunks and metadata from Qdrant for lexical indexing."""
        if not self._collection_is_ready():
            return []

        empty_acl, scroll_filter = self._build_filter(
            document_id=document_id,
            filename=filename,
            collection=collection,
            allowed_document_ids=allowed_document_ids,
        )
        if empty_acl:
            return []

        chunks: list[DocumentChunk] = []
        offset = None

        while True:
            records, next_offset = self._client.scroll(
                collection_name=self._collection_name,
                scroll_filter=scroll_filter,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                payload = record.payload or {}
                text = str(payload.get("text", ""))
                if not text:
                    continue
                chunks.append(
                    DocumentChunk(
                        chunk_id=str(record.id),
                        text=text,
                        metadata=ChunkMetadata(
                            document_id=str(payload.get("document_id", "")),
                            filename=str(payload.get("filename", "")),
                            collection=str(payload.get("collection", "default")),
                            page_number=int(payload.get("page_number", 1)),
                            chunk_index=int(payload.get("chunk_index", 0)),
                            start_char=int(payload.get("start_char", 0)),
                            end_char=int(payload.get("end_char", len(text))),
                            char_count=int(payload.get("char_count", len(text))),
                        ),
                    )
                )

            if next_offset is None:
                break
            offset = next_offset

        return chunks
