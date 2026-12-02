"""Append-only SQLite security and access audit logger."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from rag_engine.core.logging import get_logger
from rag_engine.schemas.auth import AuditLogEntry

logger = get_logger("rag_engine.audit")

_AUDIT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS audit_events (
    event_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    resource_id TEXT,
    outcome TEXT NOT NULL,
    detail TEXT NOT NULL,
    client_ip TEXT
);
"""


class AuditLogger:
    """Records immutable security, auth, access, and deletion audit events."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    def _connect(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        conn.execute(_AUDIT_SCHEMA_SQL)
        return conn

    def log_event(
        self,
        event_type: str,
        actor_id: str,
        outcome: str,
        detail: str,
        resource_id: str | None = None,
        client_ip: str | None = None,
    ) -> AuditLogEntry:
        """Persist an audit event to SQLite and emit a structured log line."""
        entry = AuditLogEntry(
            event_id=str(uuid.uuid4()),
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_type=event_type,
            actor_id=actor_id,
            resource_id=resource_id,
            outcome=outcome,
            detail=detail,
            client_ip=client_ip,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_events (
                    event_id, timestamp, event_type, actor_id, resource_id,
                    outcome, detail, client_ip
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.event_id,
                    entry.timestamp,
                    entry.event_type,
                    entry.actor_id,
                    entry.resource_id,
                    entry.outcome,
                    entry.detail,
                    entry.client_ip,
                ),
            )
            conn.commit()

        logger.info(
            "AUDIT event=%s actor=%s resource=%s outcome=%s detail=%s",
            entry.event_type,
            entry.actor_id,
            entry.resource_id or "-",
            entry.outcome,
            entry.detail,
        )
        return entry

    def list_events(
        self,
        limit: int = 50,
        offset: int = 0,
        event_type: str | None = None,
        actor_id: str | None = None,
    ) -> tuple[int, list[AuditLogEntry]]:
        """Query audit events with optional filtering and pagination."""
        if not self._db_path.exists():
            return 0, []

        clauses: list[str] = []
        params: list[str] = []
        if event_type:
            clauses.append("event_type = ?")
            params.append(event_type)
        if actor_id:
            clauses.append("actor_id = ?")
            params.append(actor_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            total = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM audit_events {where_sql}",
                    params,
                ).fetchone()[0]
            )
            rows = conn.execute(
                f"SELECT * FROM audit_events {where_sql} ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()

        events = [
            AuditLogEntry(
                event_id=str(row["event_id"]),
                timestamp=str(row["timestamp"]),
                event_type=str(row["event_type"]),
                actor_id=str(row["actor_id"]),
                resource_id=str(row["resource_id"]) if row["resource_id"] else None,
                outcome=str(row["outcome"]),
                detail=str(row["detail"]),
                client_ip=str(row["client_ip"]) if row["client_ip"] else None,
            )
            for row in rows
        ]
        return total, events
