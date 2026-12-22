"""Authentication endpoints: login, refresh, logout, and /me."""

from __future__ import annotations

from fastapi import APIRouter, Body, Depends, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import Principal, get_current_principal, get_db, get_request_id
from backend.app.config import Settings, get_settings
from backend.app.schemas.auth import (
    AssignedClassInfo,
    LoginRequest,
    LogoutRequest,
    MeResponse,
    RefreshRequest,
    TeacherSummary,
    TokenResponse,
)
from backend.app.services.auth_service import (
    get_teacher_assigned_classes,
    login_teacher,
    logout_session,
    refresh_session,
)

router = APIRouter(tags=["auth"])


def _teacher_summary(teacher) -> TeacherSummary:
    return TeacherSummary(
        id=teacher.id,
        school_id=teacher.school_id,
        email=teacher.email_normalized,
        full_name=teacher.full_name,
        role=teacher.role,
        is_active=teacher.is_active,
        created_at=teacher.created_at,
    )


@router.post("/auth/login", response_model=TokenResponse)
async def login(
    payload: LoginRequest,
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
    request_id: str = Depends(get_request_id),
) -> TokenResponse:
    access_token, refresh_token, expires_in, teacher = await login_teacher(
        db,
        email=payload.email,
        password=payload.password,
        school_slug=payload.school_slug,
        settings=settings,
        request_id=request_id,
    )
    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_in=expires_in,
        teacher=_teacher_summary(teacher),
    )


@router.post("/auth/refresh", response_model=TokenResponse)
async def refresh(
    payload: RefreshRequest,
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
    request_id: str = Depends(get_request_id),
) -> TokenResponse:
    access_token, refresh_token, expires_in, teacher = await refresh_session(
        db,
        refresh_token=payload.refresh_token,
        settings=settings,
        request_id=request_id,
    )
    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_in=expires_in,
        teacher=_teacher_summary(teacher),
    )


@router.post("/auth/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(
    payload: LogoutRequest | None = Body(default=None),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> Response:
    await logout_session(
        db,
        school_id=principal.school_id,
        teacher_id=principal.teacher_id,
        session_id=principal.session.id,
        refresh_token=payload.refresh_token if payload else None,
        request_id=request_id,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/me", response_model=MeResponse)
async def get_me(
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
) -> MeResponse:
    pairs = await get_teacher_assigned_classes(
        db,
        school_id=principal.school_id,
        teacher_id=principal.teacher_id,
    )
    return MeResponse(
        teacher=_teacher_summary(principal.teacher),
        classes=[
            AssignedClassInfo(
                class_id=sc.id,
                class_name=sc.name,
                division=sc.division,
                term=sc.term,
                subject_id=subj.id,
                subject_code=subj.code,
                subject_name=subj.name,
            )
            for sc, subj in pairs
        ],
    )
