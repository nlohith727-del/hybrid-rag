"""Enterprise Hybrid RAG & Document Verification Engine package."""

from __future__ import annotations

__version__: str = "0.1.0"
APP_NAME: str = "Enterprise Hybrid RAG & Document Verification Engine"


def get_package_info() -> dict[str, str]:
    """Return basic metadata about the rag_engine package."""
    return {
        "name": APP_NAME,
        "version": __version__,
    }
