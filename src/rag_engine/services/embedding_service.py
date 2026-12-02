"""Local dense vector embedding service powered by FastEmbed (ONNX Runtime)."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from fastembed import TextEmbedding

from rag_engine.core.config import Settings
from rag_engine.core.logging import get_logger
from rag_engine.schemas.document import DocumentChunk

logger = get_logger(__name__)


class EmbeddingService:
    """Converts text passages, chunks, and search queries into dense vectors locally."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        expected_dimension: int = 384,
        model: Any | None = None,
        batch_size: int = 16,
        cache_size: int = 512,
    ) -> None:
        if expected_dimension <= 0:
            raise ValueError("expected_dimension must be a positive integer.")
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if cache_size < 0:
            raise ValueError("cache_size must be non-negative.")

        self._model_name = model_name
        self._expected_dimension = expected_dimension
        self._model = model
        self._batch_size = batch_size
        self._cache_size = cache_size
        self._cache_lock = threading.Lock()
        self._query_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._passage_cache: OrderedDict[str, list[float]] = OrderedDict()

    @property
    def model_name(self) -> str:
        """Configured local embedding model name."""
        return self._model_name

    @property
    def dimension(self) -> int:
        """Expected output vector dimension."""
        return self._expected_dimension

    @property
    def batch_size(self) -> int:
        """Configured ONNX inference batch size."""
        return self._batch_size

    def _get_model(self) -> Any:
        """Lazily load and cache the local ONNX embedding model."""
        if self._model is None:
            logger.info("Loading local embedding model '%s'...", self._model_name)
            self._model = TextEmbedding(model_name=self._model_name)
            logger.info("Loaded local embedding model '%s'", self._model_name)
        return self._model

    def _validate_and_convert(self, raw_vectors: Sequence[Any]) -> list[list[float]]:
        """Convert model outputs to Python float lists and verify vector dimensions."""
        vectors: list[list[float]] = []
        for raw_vec in raw_vectors:
            if hasattr(raw_vec, "tolist"):
                vec = raw_vec.tolist()
            else:
                vec = [float(value) for value in raw_vec]
            if len(vec) != self._expected_dimension:
                raise ValueError(
                    f"Embedding dimension mismatch: expected {self._expected_dimension}, "
                    f"got {len(vec)} from model '{self._model_name}'."
                )
            vectors.append(vec)
        return vectors

    def _cache_get(
        self, cache: OrderedDict[str, list[float]], key: str
    ) -> list[float] | None:
        if self._cache_size == 0:
            return None
        with self._cache_lock:
            value = cache.get(key)
            if value is not None:
                cache.move_to_end(key)
            return value

    def _cache_put(
        self, cache: OrderedDict[str, list[float]], key: str, value: list[float]
    ) -> None:
        if self._cache_size == 0:
            return
        with self._cache_lock:
            cache[key] = value
            cache.move_to_end(key)
            while len(cache) > self._cache_size:
                cache.popitem(last=False)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document passage strings with bounded ONNX batching and LRU cache."""
        if not texts:
            return []

        cleaned_texts = [text.strip() for text in texts]
        if any(not text for text in cleaned_texts):
            raise ValueError("Cannot embed empty or whitespace-only text passages.")

        results: list[list[float] | None] = [None] * len(cleaned_texts)
        missing_indices: list[int] = []
        missing_keys: list[str] = []
        missing_texts: list[str] = []

        for idx, passage in enumerate(cleaned_texts):
            cache_key = hashlib.sha256(passage.encode("utf-8")).hexdigest()
            cached = self._cache_get(self._passage_cache, cache_key)
            if cached is not None:
                results[idx] = cached
            else:
                missing_indices.append(idx)
                missing_keys.append(cache_key)
                missing_texts.append(passage)

        if missing_texts:
            model = self._get_model()
            try:
                raw_vectors = list(
                    model.passage_embed(missing_texts, batch_size=self._batch_size)
                )
            except TypeError:
                raw_vectors = list(model.passage_embed(missing_texts))

            computed = self._validate_and_convert(raw_vectors)
            for idx, key, vec in zip(
                missing_indices, missing_keys, computed, strict=True
            ):
                self._cache_put(self._passage_cache, key, vec)
                results[idx] = vec

        return [vec for vec in results if vec is not None]

    def embed_chunks(self, chunks: Sequence[DocumentChunk]) -> list[list[float]]:
        """Embed an ordered sequence of DocumentChunk objects."""
        if not chunks:
            return []
        return self.embed_texts([chunk.text for chunk in chunks])

    def embed_query(self, query: str) -> list[float]:
        """Embed a user search query with LRU caching for repeated queries."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Search query cannot be empty.")

        cached = self._cache_get(self._query_cache, cleaned_query)
        if cached is not None:
            return list(cached)

        model = self._get_model()
        raw_vectors = list(model.query_embed([cleaned_query]))
        vector = self._validate_and_convert(raw_vectors)[0]
        self._cache_put(self._query_cache, cleaned_query, vector)
        return list(vector)


@lru_cache
def _cached_embedding_service(
    model_name: str,
    expected_dimension: int,
    batch_size: int,
    cache_size: int,
) -> EmbeddingService:
    """Cache a shared EmbeddingService instance per model configuration."""
    return EmbeddingService(
        model_name=model_name,
        expected_dimension=expected_dimension,
        batch_size=batch_size,
        cache_size=cache_size,
    )


def get_embedding_service(settings: Settings) -> EmbeddingService:
    """Return a cached EmbeddingService configured from application settings."""
    return _cached_embedding_service(
        model_name=settings.embedding_model_name,
        expected_dimension=settings.embedding_dimension,
        batch_size=settings.embedding_batch_size,
        cache_size=settings.embedding_cache_size,
    )
