"""Authentication resolution and document-level access control (RBAC + ACL)."""

from __future__ import annotations

from collections.abc import Sequence

from fastapi import Depends, Header, HTTPException, status

from rag_engine.core.config import Settings, get_settings
from rag_engine.core.exceptions import AuthenticationError, AuthorizationError
from rag_engine.infrastructure.audit_logger import AuditLogger
from rag_engine.infrastructure.document_registry import DocumentRegistry
from rag_engine.infrastructure.user_store import UserStore
from rag_engine.schemas.registry import DocumentRecord, UserContext
from rag_engine.services.auth_service import AuthService


def parse_csv_list(raw_value: str | None) -> list[str]:
    """Parse a comma-separated string into normalized non-empty tokens."""
    if not raw_value:
        return []
    return [item.strip() for item in raw_value.split(",") if item.strip()]


def get_auth_service(settings: Settings = Depends(get_settings)) -> AuthService:
    """FastAPI dependency returning AuthService configured from Settings."""
    return AuthService(
        user_store=UserStore(db_path=settings.resolved_auth_db_path),
        signing_secret=settings.get_signing_secret(),
        token_expire_minutes=settings.auth_token_expire_minutes,
    )


def get_audit_logger(settings: Settings = Depends(get_settings)) -> AuditLogger:
    """FastAPI dependency returning AuditLogger configured from Settings."""
    return AuditLogger(db_path=settings.resolved_audit_db_path)


def get_user_context(
    authorization: str | None = Header(default=None, alias="Authorization"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_user_id: str | None = Header(default=None, alias="X-User-Id"),
    x_user_roles: str | None = Header(default=None, alias="X-User-Roles"),
    settings: Settings = Depends(get_settings),
    auth_service: AuthService = Depends(get_auth_service),
) -> UserContext:
    """Resolve verified caller identity from Bearer JWT, X-API-Key, or dev headers."""
    if authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid Authorization header; expected 'Bearer <token>'.",
            )
        try:
            return auth_service.verify_bearer_token(token)
        except AuthenticationError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(exc),
            ) from exc

    if x_api_key:
        try:
            return auth_service.verify_api_key(x_api_key)
        except AuthenticationError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(exc),
            ) from exc

    if settings.require_auth:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required (provide Bearer token or X-API-Key).",
        )

    if settings.allow_dev_header_auth:
        user_id = x_user_id.strip() if x_user_id and x_user_id.strip() else "anonymous"
        roles = [role.lower() for role in parse_csv_list(x_user_roles)]
        return UserContext(user_id=user_id, roles=roles)

    return UserContext(user_id="anonymous", roles=[])


class AccessControlService:
    """Enforces document-level read and delete permissions."""

    @staticmethod
    def can_read(record: DocumentRecord, user: UserContext) -> bool:
        """Return True if the user is authorized to read/retrieve from this document."""
        normalized_roles = {role.lower() for role in user.roles}
        allowed_roles = {role.lower() for role in record.allowed_roles}

        if "*" in allowed_roles:
            return True
        if "admin" in normalized_roles:
            return True
        if user.user_id != "anonymous" and user.user_id == record.owner_id:
            return True
        if user.user_id != "anonymous" and user.user_id in record.allowed_users:
            return True
        return bool(normalized_roles & allowed_roles)

    @staticmethod
    def can_delete(record: DocumentRecord, user: UserContext) -> bool:
        """Return True if the user is authorized to delete this document."""
        normalized_roles = {role.lower() for role in user.roles}
        allowed_roles = {role.lower() for role in record.allowed_roles}

        if "admin" in normalized_roles:
            return True
        if user.user_id != "anonymous" and user.user_id == record.owner_id:
            return True
        return "*" in allowed_roles and record.owner_id == "system"

    @classmethod
    def filter_accessible_documents(
        cls,
        records: Sequence[DocumentRecord],
        user: UserContext,
    ) -> list[DocumentRecord]:
        """Return only the documents that `user` is permitted to read."""
        return [rec for rec in records if cls.can_read(rec, user)]

    @classmethod
    def assert_can_read(cls, record: DocumentRecord, user: UserContext) -> None:
        """Raise AuthorizationError if `user` cannot read the document."""
        if not cls.can_read(record, user):
            raise AuthorizationError(
                f"User '{user.user_id}' is not authorized to access document "
                f"'{record.document_id}'."
            )

    @classmethod
    def assert_can_delete(cls, record: DocumentRecord, user: UserContext) -> None:
        """Raise AuthorizationError if `user` cannot delete the document."""
        if not cls.can_delete(record, user):
            raise AuthorizationError(
                f"User '{user.user_id}' is not authorized to delete document "
                f"'{record.document_id}'."
            )


def get_configured_registry(
    settings: Settings = Depends(get_settings),
) -> DocumentRegistry:
    """FastAPI dependency returning the configured SQLite DocumentRegistry."""
    return DocumentRegistry(db_path=settings.resolved_registry_db_path)


def resolve_allowed_document_ids(
    registry: DocumentRegistry,
    user: UserContext,
) -> set[str] | None:
    """Return authorized document IDs when registry has records, else None."""
    all_records = registry.list_documents()
    if not all_records:
        return None
    accessible = AccessControlService.filter_accessible_documents(all_records, user)
    return {record.document_id for record in accessible}
