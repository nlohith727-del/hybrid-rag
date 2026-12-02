"""Pydantic schemas for authentication, user accounts, API keys, and audit logs."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field, field_validator

_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,50}$")


class UserRegisterRequest(BaseModel):
    """Request payload for creating a new user account."""

    username: str = Field(min_length=3, max_length=50)
    password: str = Field(min_length=8, max_length=128)
    roles: list[str] = Field(
        default_factory=lambda: ["reader"],
        description="Requested non-privileged workspace roles",
    )

    @field_validator("username")
    @classmethod
    def _validate_username(cls, value: str) -> str:
        cleaned = value.strip()
        if not _USERNAME_RE.match(cleaned):
            raise ValueError(
                "Username must be 3-50 characters using letters, digits, '.', '_', or '-'."
            )
        return cleaned


class UserLoginRequest(BaseModel):
    """Request payload for password-based authentication."""

    username: str = Field(min_length=1)
    password: str = Field(min_length=1)


class UserProfile(BaseModel):
    """Public user account metadata (never includes password hashes)."""

    user_id: str
    username: str
    roles: list[str]
    is_active: bool
    created_at: str


class TokenResponse(BaseModel):
    """Signed Bearer access token returned after login."""

    access_token: str
    token_type: str = "bearer"
    expires_in_seconds: int
    user: UserProfile


class APIKeyCreateRequest(BaseModel):
    """Request payload for issuing a scoped API key."""

    name: str = Field(min_length=2, max_length=60)
    scopes: list[str] = Field(default_factory=lambda: ["read", "write"])


class APIKeyRecord(BaseModel):
    """Stored API key metadata (never returns key_hash)."""

    key_id: str
    name: str
    key_prefix: str
    user_id: str
    roles: list[str]
    scopes: list[str]
    revoked: bool
    created_at: str


class APIKeyCreateResponse(BaseModel):
    """Response returned ONCE when an API key is generated."""

    key: APIKeyRecord
    api_key: str = Field(
        description="Plaintext API key shown once; store securely."
    )


class AuditLogEntry(BaseModel):
    """Immutable security and access audit event."""

    event_id: str
    timestamp: str
    event_type: str
    actor_id: str
    resource_id: str | None = None
    outcome: str
    detail: str
    client_ip: str | None = None


class AuditLogListResponse(BaseModel):
    """Paginated security audit log response."""

    total: int = Field(ge=0)
    events: list[AuditLogEntry] = Field(default_factory=list)
