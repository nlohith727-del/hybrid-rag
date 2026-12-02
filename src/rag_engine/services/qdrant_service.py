"""Service layer for managing and verifying Qdrant connectivity."""

from __future__ import annotations

from qdrant_client import QdrantClient

from rag_engine.core.logging import get_logger

logger = get_logger(__name__)


class QdrantConnectionError(RuntimeError):
    """Raised when the application cannot communicate with Qdrant."""


class QdrantConnectionService:
    """Reusable service that verifies connectivity to a Qdrant instance."""

    def __init__(self, client: QdrantClient) -> None:
        self._client = client

    def verify_connection(self) -> list[str]:
        """Query Qdrant collections to confirm the database is reachable.

        Returns:
            List of existing collection names in Qdrant.

        Raises:
            QdrantConnectionError: If Qdrant is unreachable or returns an error.
        """
        try:
            response = self._client.get_collections()
        except Exception as exc:
            logger.error("Failed to connect to Qdrant: %s", exc)
            raise QdrantConnectionError(f"Unable to connect to Qdrant: {exc}") from exc

        collection_names = [col.name for col in response.collections]
        logger.info(
            "Connected to Qdrant successfully (%d collections found)",
            len(collection_names),
        )
        return collection_names

    def is_healthy(self) -> bool:
        """Return True if Qdrant responds cleanly, otherwise False."""
        try:
            self.verify_connection()
            return True
        except QdrantConnectionError:
            return False
