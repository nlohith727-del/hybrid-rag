"""Authentication, user registration, login, and API key management routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from rag_engine.core.exceptions import AuthenticationError, UserAlreadyExistsError
from rag_engine.infrastructure.audit_logger import AuditLogger
from rag_engine.infrastructure.user_store import UserStore
from rag_engine.schemas.auth import (
    APIKeyCreateRequest,
    APIKeyCreateResponse,
    APIKeyRecord,
    TokenResponse,
    UserLoginRequest,
    UserProfile,
    UserRegisterRequest,
)
from rag_engine.schemas.errors import APIErrorResponse
from rag_engine.schemas.registry import UserContext
from rag_engine.services.access_control import (
    get_audit_logger,
    get_auth_service,
    get_user_context,
)
from rag_engine.services.auth_service import AuthService

router = APIRouter(prefix="/api/v1/auth", tags=["Authentication"])


def _client_ip(request: Request) -> str | None:
    return request.client.host if request.client else None


def _require_authenticated(user: UserContext) -> None:
    if user.user_id == "anonymous":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required for this endpoint.",
        )


@router.post(
    "/register",
    response_model=UserProfile,
    status_code=status.HTTP_201_CREATED,
    responses={409: {"model": APIErrorResponse}, 422: {"model": APIErrorResponse}},
    summary="Register a new user account",
)
def register_user(
    payload: UserRegisterRequest,
    request: Request,
    auth_service: AuthService = Depends(get_auth_service),
    audit_logger: AuditLogger = Depends(get_audit_logger),
) -> UserProfile:
    """Create a user account with salted scrypt password hashing."""
    try:
        profile = auth_service.register_user(
            username=payload.username,
            password=payload.password,
            roles=payload.roles,
            allow_privileged_roles=False,
        )
    except UserAlreadyExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    audit_logger.log_event(
        event_type="USER_REGISTERED",
        actor_id=profile.user_id,
        resource_id=profile.username,
        outcome="success",
        detail=f"Registered user '{profile.username}' with roles={profile.roles}",
        client_ip=_client_ip(request),
    )
    return profile


@router.post(
    "/login",
    response_model=TokenResponse,
    responses={401: {"model": APIErrorResponse}},
    summary="Authenticate with username and password to receive a Bearer token",
)
def login_user(
    payload: UserLoginRequest,
    request: Request,
    auth_service: AuthService = Depends(get_auth_service),
    audit_logger: AuditLogger = Depends(get_audit_logger),
) -> TokenResponse:
    """Verify credentials and issue a signed HS256 Bearer token."""
    try:
        token_response = auth_service.authenticate_user(
            username=payload.username,
            password=payload.password,
        )
    except AuthenticationError as exc:
        audit_logger.log_event(
            event_type="USER_LOGIN_FAILED",
            actor_id=payload.username,
            outcome="denied",
            detail=str(exc),
            client_ip=_client_ip(request),
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
        ) from exc

    audit_logger.log_event(
        event_type="USER_LOGIN_SUCCESS",
        actor_id=token_response.user.user_id,
        resource_id=token_response.user.username,
        outcome="success",
        detail="Issued Bearer access token.",
        client_ip=_client_ip(request),
    )
    return token_response


@router.get(
    "/me",
    response_model=UserContext,
    responses={401: {"model": APIErrorResponse}},
    summary="Return current authenticated caller identity and roles",
)
def get_current_user(user: UserContext = Depends(get_user_context)) -> UserContext:
    """Return verified user_id and roles for the active credentials."""
    _require_authenticated(user)
    return user


@router.post(
    "/api-keys",
    response_model=APIKeyCreateResponse,
    status_code=status.HTTP_201_CREATED,
    responses={401: {"model": APIErrorResponse}},
    summary="Issue a new scoped API key (plaintext shown once)",
)
def create_api_key(
    payload: APIKeyCreateRequest,
    request: Request,
    user: UserContext = Depends(get_user_context),
    auth_service: AuthService = Depends(get_auth_service),
    audit_logger: AuditLogger = Depends(get_audit_logger),
) -> APIKeyCreateResponse:
    """Create a hashed API key bound to the authenticated caller."""
    _require_authenticated(user)
    created = auth_service.create_api_key(
        user=user,
        name=payload.name,
        scopes=payload.scopes,
    )
    audit_logger.log_event(
        event_type="API_KEY_CREATED",
        actor_id=user.user_id,
        resource_id=created.key.key_id,
        outcome="success",
        detail=f"Created API key '{created.key.name}' ({created.key.key_prefix}...)",
        client_ip=_client_ip(request),
    )
    return created


@router.get(
    "/api-keys",
    response_model=list[APIKeyRecord],
    responses={401: {"model": APIErrorResponse}},
    summary="List API key metadata for the current user",
)
def list_api_keys(
    user: UserContext = Depends(get_user_context),
    auth_service: AuthService = Depends(get_auth_service),
) -> list[APIKeyRecord]:
    """List caller's API key metadata (hashes and plaintext are never exposed)."""
    _require_authenticated(user)
    store: UserStore = auth_service._store  # noqa: SLF001
    return store.list_api_keys(user.user_id)


@router.delete(
    "/api-keys/{key_id}",
    status_code=status.HTTP_200_OK,
    responses={401: {"model": APIErrorResponse}, 404: {"model": APIErrorResponse}},
    summary="Revoke an API key by ID",
)
def revoke_api_key(
    key_id: str,
    request: Request,
    user: UserContext = Depends(get_user_context),
    auth_service: AuthService = Depends(get_auth_service),
    audit_logger: AuditLogger = Depends(get_audit_logger),
) -> dict[str, str | bool]:
    """Revoke an owned API key (or any key for admins)."""
    _require_authenticated(user)
    store: UserStore = auth_service._store  # noqa: SLF001
    revoked = store.revoke_api_key(
        key_id=key_id,
        user_id=user.user_id,
        is_admin="admin" in user.roles,
    )
    if not revoked:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"API key '{key_id}' not found.",
        )

    audit_logger.log_event(
        event_type="API_KEY_REVOKED",
        actor_id=user.user_id,
        resource_id=key_id,
        outcome="success",
        detail="Revoked API key.",
        client_ip=_client_ip(request),
    )
    return {"key_id": key_id, "revoked": True}
