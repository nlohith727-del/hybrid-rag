"""SQLite-backed document registry for metadata, collections, ACLs, and deduplication."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from rag_engine.core.exceptions import DuplicateDocumentError
from rag_engine.core.logging import get_logger
from rag_engine.schemas.registry import DocumentRecord

logger = get_logger(__name__)

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    collection TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    allowed_roles TEXT NOT NULL,
    allowed_users TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    page_count INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(content_hash, collection)
);
"""


class DocumentRegistry:
    """Persists and queries document metadata, collection membership, and ACLs."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    @property
    def db_path(self) -> Path:
        """Path to the SQLite registry database file."""
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        conn.execute(_CREATE_TABLE_SQL)
        return conn

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            document_id=str(row["document_id"]),
            filename=str(row["filename"]),
            content_hash=str(row["content_hash"]),
            collection=str(row["collection"]),
            owner_id=str(row["owner_id"]),
            allowed_roles=list(json.loads(str(row["allowed_roles"]))),
            allowed_users=list(json.loads(str(row["allowed_users"]))),
            stored_path=str(row["stored_path"]),
            file_size_bytes=int(row["file_size_bytes"]),
            page_count=int(row["page_count"]),
            chunk_count=int(row["chunk_count"]),
            created_at=str(row["created_at"]),
        )

    def find_by_hash(
        self, content_hash: str, collection: str = "default"
    ) -> DocumentRecord | None:
        """Return an existing DocumentRecord if content_hash exists in collection."""
        if not self._db_path.exists():
            return None

        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE content_hash = ? AND collection = ?",
                (content_hash, collection),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def register(self, record: DocumentRecord) -> DocumentRecord:
        """Persist a new DocumentRecord, rejecting duplicate content in a collection."""
        existing = self.find_by_hash(record.content_hash, record.collection)
        if existing is not None:
            raise DuplicateDocumentError(
                f"Duplicate document: '{record.filename}' matches existing document "
                f"'{existing.document_id}' in collection '{record.collection}'.",
                existing_document_id=existing.document_id,
            )

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    document_id, filename, content_hash, collection, owner_id,
                    allowed_roles, allowed_users, stored_path, file_size_bytes,
                    page_count, chunk_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.document_id,
                    record.filename,
                    record.content_hash,
                    record.collection,
                    record.owner_id,
                    json.dumps(record.allowed_roles),
                    json.dumps(record.allowed_users),
                    record.stored_path,
                    record.file_size_bytes,
                    record.page_count,
                    record.chunk_count,
                    record.created_at,
                ),
            )
            conn.commit()

        logger.info(
            "Registered document_id=%s filename=%s collection=%s",
            record.document_id,
            record.filename,
            record.collection,
        )
        return record

    def get(self, document_id: str) -> DocumentRecord | None:
        """Fetch a registered document by its UUID."""
        if not self._db_path.exists():
            return None

        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def list_documents(
        self,
        collection: str | None = None,
        filename: str | None = None,
    ) -> list[DocumentRecord]:
        """List registered documents optionally filtered by collection or filename."""
        if not self._db_path.exists():
            return []

        clauses: list[str] = []
        params: list[str] = []
        if collection:
            clauses.append("collection = ?")
            params.append(collection)
        if filename:
            clauses.append("filename = ?")
            params.append(filename)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM documents {where_sql} ORDER BY created_at DESC"

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_record(row) for row in rows]

    def delete(self, document_id: str) -> bool:
        """Remove a document record from the registry by ID."""
        if not self._db_path.exists():
            return False

        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM documents WHERE document_id = ?",
                (document_id,),
            )
            conn.commit()
        return cursor.rowcount > 0
