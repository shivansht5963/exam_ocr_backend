"""FastAPI dependency injection helpers for DB sessions, auth, RBAC, and storage."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from uuid import UUID, uuid4

from fastapi import Depends, Header, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.config import Settings, get_settings
from backend.app.core.errors import AppError
from backend.app.db.models import Session, Teacher
from backend.app.services.auth_service import authenticate_bearer_token, verify_class_access
from backend.app.services.storage_service import StorageBackend, get_storage_backend
from shared.schemas import UserRole

_bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class Principal:
    teacher: Teacher
    session: Session

    @property
    def school_id(self) -> UUID:
        return self.teacher.school_id

    @property
    def teacher_id(self) -> UUID:
        return self.teacher.id

    @property
    def role(self) -> UserRole:
        return self.teacher.role


def get_request_id(request: Request) -> str:
    req_id = getattr(request.state, "request_id", None)
    if req_id:
        return str(req_id)
    return request.headers.get("X-Request-Id") or str(uuid4())


async def get_db(request: Request) -> AsyncIterator[AsyncSession]:
    """Yield an AsyncSession from app.state.session_maker."""
    session_maker = request.app.state.session_maker
    async with session_maker() as session:
        yield session


def get_storage(settings: Settings = Depends(get_settings)) -> StorageBackend:
    return get_storage_backend(settings)


async def get_current_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> Principal:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise AppError(401, "UNAUTHORIZED", "Missing Bearer authentication token.")
    teacher, sess = await authenticate_bearer_token(
        db,
        token=credentials.credentials,
        settings=settings,
    )
    return Principal(teacher=teacher, session=sess)


async def require_admin(
    principal: Principal = Depends(get_current_principal),
) -> Principal:
    if principal.role != UserRole.SCHOOL_ADMIN:
        raise AppError(403, "FORBIDDEN", "School administrator role required.")
    return principal


def get_idempotency_key(
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> str | None:
    if idempotency_key is None:
        return None
    cleaned = idempotency_key.strip()
    return cleaned or None


async def require_assigned_class(
    class_id: UUID,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
) -> UUID:
    await verify_class_access(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        class_id=class_id,
        allow_admin=False,
    )
    return class_id
