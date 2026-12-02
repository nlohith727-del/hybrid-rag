"""Admin-only security audit log inspection API route."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status

from rag_engine.infrastructure.audit_logger import AuditLogger
from rag_engine.schemas.auth import AuditLogListResponse
from rag_engine.schemas.errors import APIErrorResponse
from rag_engine.schemas.registry import UserContext
from rag_engine.services.access_control import get_audit_logger, get_user_context

router = APIRouter(prefix="/api/v1/audit", tags=["Audit"])


@router.get(
    "/logs",
    response_model=AuditLogListResponse,
    responses={403: {"model": APIErrorResponse}},
    summary="Query immutable security audit logs (admin role required)",
)
def get_audit_logs(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    event_type: str | None = Query(default=None),
    actor_id: str | None = Query(default=None),
    user: UserContext = Depends(get_user_context),
    audit_logger: AuditLogger = Depends(get_audit_logger),
) -> AuditLogListResponse:
    """Return security and document access audit events for administrators."""
    if "admin" not in {r.lower() for r in user.roles}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin role is required to inspect audit logs.",
        )

    total, events = audit_logger.list_events(
        limit=limit,
        offset=offset,
        event_type=event_type,
        actor_id=actor_id,
    )
    return AuditLogListResponse(total=total, events=events)
