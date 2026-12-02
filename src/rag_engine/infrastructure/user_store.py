"""SQLite store for user accounts and hashed API keys."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from rag_engine.core.exceptions import UserAlreadyExistsError
from rag_engine.schemas.auth import APIKeyRecord, UserProfile

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    salt TEXT NOT NULL,
    roles TEXT NOT NULL,
    is_active INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS api_keys (
    key_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    key_prefix TEXT NOT NULL,
    key_hash TEXT UNIQUE NOT NULL,
    user_id TEXT NOT NULL,
    roles TEXT NOT NULL,
    scopes TEXT NOT NULL,
    revoked INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class StoredUser:
    """Internal user record including password hash and salt."""

    user_id: str
    username: str
    password_hash: str
    salt: str
    roles: list[str]
    is_active: bool
    created_at: str

    def to_profile(self) -> UserProfile:
        return UserProfile(
            user_id=self.user_id,
            username=self.username,
            roles=self.roles,
            is_active=self.is_active,
            created_at=self.created_at,
        )


class UserStore:
    """Persists users and hashed API keys in SQLite."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    def _connect(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        conn.executescript(_SCHEMA_SQL)
        return conn

    @staticmethod
    def _row_to_user(row: sqlite3.Row) -> StoredUser:
        return StoredUser(
            user_id=str(row["user_id"]),
            username=str(row["username"]),
            password_hash=str(row["password_hash"]),
            salt=str(row["salt"]),
            roles=list(json.loads(str(row["roles"]))),
            is_active=bool(row["is_active"]),
            created_at=str(row["created_at"]),
        )

    @staticmethod
    def _row_to_api_key(row: sqlite3.Row) -> APIKeyRecord:
        return APIKeyRecord(
            key_id=str(row["key_id"]),
            name=str(row["name"]),
            key_prefix=str(row["key_prefix"]),
            user_id=str(row["user_id"]),
            roles=list(json.loads(str(row["roles"]))),
            scopes=list(json.loads(str(row["scopes"]))),
            revoked=bool(row["revoked"]),
            created_at=str(row["created_at"]),
        )

    def create_user(self, user: StoredUser) -> UserProfile:
        """Persist a new user account, rejecting duplicate usernames."""
        if self.get_user_by_username(user.username) is not None:
            raise UserAlreadyExistsError(
                f"Username '{user.username}' is already registered."
            )

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO users (
                    user_id, username, password_hash, salt, roles, is_active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user.user_id,
                    user.username,
                    user.password_hash,
                    user.salt,
                    json.dumps(user.roles),
                    1 if user.is_active else 0,
                    user.created_at,
                ),
            )
            conn.commit()
        return user.to_profile()

    def get_user_by_username(self, username: str) -> StoredUser | None:
        if not self._db_path.exists():
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ?",
                (username,),
            ).fetchone()
        return self._row_to_user(row) if row is not None else None

    def get_user_by_id(self, user_id: str) -> StoredUser | None:
        if not self._db_path.exists():
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        return self._row_to_user(row) if row is not None else None

    def save_api_key(self, record: APIKeyRecord, key_hash: str) -> APIKeyRecord:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO api_keys (
                    key_id, name, key_prefix, key_hash, user_id, roles, scopes, revoked, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.key_id,
                    record.name,
                    record.key_prefix,
                    key_hash,
                    record.user_id,
                    json.dumps(record.roles),
                    json.dumps(record.scopes),
                    1 if record.revoked else 0,
                    record.created_at,
                ),
            )
            conn.commit()
        return record

    def get_api_key_by_hash(self, key_hash: str) -> APIKeyRecord | None:
        if not self._db_path.exists():
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM api_keys WHERE key_hash = ?",
                (key_hash,),
            ).fetchone()
        return self._row_to_api_key(row) if row is not None else None

    def list_api_keys(self, user_id: str) -> list[APIKeyRecord]:
        if not self._db_path.exists():
            return []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM api_keys WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
        return [self._row_to_api_key(row) for row in rows]

    def revoke_api_key(
        self, key_id: str, user_id: str, is_admin: bool = False
    ) -> bool:
        if not self._db_path.exists():
            return False
        with self._connect() as conn:
            if is_admin:
                cursor = conn.execute(
                    "UPDATE api_keys SET revoked = 1 WHERE key_id = ?",
                    (key_id,),
                )
            else:
                cursor = conn.execute(
                    "UPDATE api_keys SET revoked = 1 WHERE key_id = ? AND user_id = ?",
                    (key_id, user_id),
                )
            conn.commit()
        return cursor.rowcount > 0
