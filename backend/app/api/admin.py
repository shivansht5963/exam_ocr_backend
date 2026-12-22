"""School administrator routes: teachers, assignments, audit log, retention purge."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Body, Depends, Query, status
from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import (
    Principal,
    get_db,
    get_request_id,
    get_storage,
    require_admin,
)
from backend.app.db.models import AuditLog, SchoolClass, Subject, Teacher, TeacherClass
from backend.app.schemas.auth import (
    AdminCreateTeacherRequest,
    AdminPatchTeacherRequest,
    AssignClassTeachersRequest,
    AssignClassTeachersResponse,
    AssignedClassInfo,
    AuditLogItem,
    TeacherSummary,
)
from backend.app.schemas.common import CursorPage, decode_cursor, encode_cursor
from backend.app.schemas.media import RetentionPurgeRequest, RetentionPurgeResponse
from backend.app.services.auth_service import (
    assign_class_teachers,
    create_teacher_account,
    update_teacher_account,
)
from backend.app.services.storage_service import (
    StorageBackend,
    purge_expired_media_and_staging,
)

router = APIRouter(tags=["admin"])


def _to_teacher_summary(t) -> TeacherSummary:
    return TeacherSummary(
        id=t.id,
        school_id=t.school_id,
        email=t.email_normalized,
        full_name=t.full_name,
        role=t.role,
        is_active=t.is_active,
        created_at=t.created_at,
    )


@router.get("/admin/teachers", response_model=CursorPage[TeacherSummary])
async def list_teachers(
    is_active: bool | None = Query(default=None),
    cursor: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    principal: Principal = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
) -> CursorPage[TeacherSummary]:
    stmt = select(Teacher).where(Teacher.school_id == principal.school_id)
    if is_active is not None:
        stmt = stmt.where(Teacher.is_active.is_(is_active))
    if cursor:
        ts, tid = decode_cursor(cursor)
        stmt = stmt.where(
            or_(
                Teacher.created_at > ts,
                and_(Teacher.created_at == ts, Teacher.id > tid),
            )
        )
    stmt = stmt.order_by(Teacher.created_at.asc(), Teacher.id.asc()).limit(limit + 1)
    rows = list((await db.scalars(stmt)).all())
    has_more = len(rows) > limit
    page_rows = rows[:limit]
    next_cursor = (
        encode_cursor(page_rows[-1].created_at, page_rows[-1].id)
        if has_more and page_rows
        else None
    )
    return CursorPage(
        items=[_to_teacher_summary(t) for t in page_rows],
        next_cursor=next_cursor,
    )


@router.post("/admin/teachers", response_model=TeacherSummary, status_code=status.HTTP_201_CREATED)
async def create_teacher(
    payload: AdminCreateTeacherRequest,
    principal: Principal = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> TeacherSummary:
    teacher = await create_teacher_account(
        db,
        school_id=principal.school_id,
        actor_id=principal.teacher_id,
        email=payload.email,
        password=payload.password,
        full_name=payload.full_name,
        role=payload.role,
        reason=payload.reason,
        request_id=request_id,
    )
    return _to_teacher_summary(teacher)


@router.patch("/admin/teachers/{teacher_id}", response_model=TeacherSummary)
async def patch_teacher(
    teacher_id: UUID,
    payload: AdminPatchTeacherRequest,
    principal: Principal = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> TeacherSummary:
    teacher = await update_teacher_account(
        db,
        school_id=principal.school_id,
        actor_id=principal.teacher_id,
        target_teacher_id=teacher_id,
        full_name=payload.full_name,
        role=payload.role,
        is_active=payload.is_active,
        reason=payload.reason,
        request_id=request_id,
    )
    return _to_teacher_summary(teacher)


@router.put("/classes/{class_id}/teachers", response_model=AssignClassTeachersResponse)
async def set_class_teachers(
    class_id: UUID,
    payload: AssignClassTeachersRequest,
    principal: Principal = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> AssignClassTeachersResponse:
    await assign_class_teachers(
        db,
        school_id=principal.school_id,
        actor_id=principal.teacher_id,
        class_id=class_id,
        assignments=[(a.teacher_id, a.subject_id) for a in payload.assignments],
        reason=payload.reason,
        request_id=request_id,
    )
    rows = (
        await db.execute(
            select(SchoolClass, Subject)
            .join(
                TeacherClass,
                (TeacherClass.school_id == SchoolClass.school_id)
                & (TeacherClass.class_id == SchoolClass.id),
            )
            .join(
                Subject,
                (Subject.school_id == TeacherClass.school_id)
                & (Subject.id == TeacherClass.subject_id),
            )
            .where(
                TeacherClass.school_id == principal.school_id,
                TeacherClass.class_id == class_id,
            )
        )
    ).all()
    return AssignClassTeachersResponse(
        class_id=class_id,
        assignments=[
            AssignedClassInfo(
                class_id=sc.id,
                class_name=sc.name,
                division=sc.division,
                term=sc.term,
                subject_id=subj.id,
                subject_code=subj.code,
                subject_name=subj.name,
            )
            for sc, subj in rows
        ],
    )


@router.get("/admin/audit", response_model=CursorPage[AuditLogItem])
async def list_audit_log(
    cursor: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    principal: Principal = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
) -> CursorPage[AuditLogItem]:
    stmt = select(AuditLog).where(AuditLog.school_id == principal.school_id)
    if cursor:
        ts, cid = decode_cursor(cursor)
        stmt = stmt.where(
            or_(
                AuditLog.created_at < ts,
                and_(AuditLog.created_at == ts, AuditLog.id < cid),
            )
        )
    stmt = stmt.order_by(AuditLog.created_at.desc(), AuditLog.id.desc()).limit(limit + 1)
    rows = list((await db.scalars(stmt)).all())
    has_more = len(rows) > limit
    page_rows = rows[:limit]
    next_cursor = (
        encode_cursor(page_rows[-1].created_at, page_rows[-1].id)
        if has_more and page_rows
        else None
    )
    return CursorPage(
        items=[
            AuditLogItem(
                id=r.id,
                school_id=r.school_id,
                actor_type=r.actor_type,
                actor_id=r.actor_id,
                action=r.action,
                resource_type=r.resource_type,
                resource_id=r.resource_id,
                revision=r.revision,
                reason=r.reason,
                request_id=r.request_id,
                metadata=r.metadata_json,
                created_at=r.created_at,
            )
            for r in page_rows
        ],
        next_cursor=next_cursor,
    )


@router.post("/admin/retention/purge", response_model=RetentionPurgeResponse)
async def trigger_retention_purge(
    payload: RetentionPurgeRequest | None = Body(default=None),
    principal: Principal = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
    request_id: str = Depends(get_request_id),
) -> RetentionPurgeResponse:
    summary = await purge_expired_media_and_staging(
        db,
        storage,
        school_id=principal.school_id,
        actor_id=principal.teacher_id,
        request_id=request_id,
        reason=payload.reason if payload else "Admin-triggered retention purge",
    )
    return RetentionPurgeResponse(**summary)
