"""Authentication, refresh token rotation/family revocation, and RBAC helpers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.config import Settings
from backend.app.core.errors import AppError
from backend.app.core.security import (
    create_access_token,
    decode_access_token,
    generate_opaque_token,
    hash_password,
    hash_token,
    verify_password,
)
from backend.app.db.models import (
    School,
    SchoolClass,
    Session,
    Subject,
    Teacher,
    TeacherClass,
)
from backend.app.services.audit_service import write_audit_log
from shared.schemas import UserRole


def _ensure_aware_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


async def login_teacher(
    session: AsyncSession,
    *,
    email: str,
    password: str,
    school_slug: str | None,
    settings: Settings,
    request_id: str,
) -> tuple[str, str, int, Teacher]:
    """Authenticate teacher via Argon2id and issue JWT + refresh token session."""
    email_norm = email.strip().lower()
    stmt = (
        select(Teacher, School)
        .join(School, School.id == Teacher.school_id)
        .where(Teacher.email_normalized == email_norm)
    )
    if school_slug:
        stmt = stmt.where(School.slug == school_slug.strip().lower())

    rows = (await session.execute(stmt)).all()
    if not rows:
        raise AppError(401, "INVALID_CREDENTIALS", "Invalid email or password.")
    if len(rows) > 1:
        raise AppError(
            400,
            "AMBIGUOUS_SCHOOL",
            "Multiple schools match this email; specify school_slug.",
        )

    teacher, school = rows[0]
    if not teacher.is_active or school.status != "ACTIVE":
        raise AppError(401, "ACCOUNT_INACTIVE", "Account or school is inactive.")
    if not verify_password(password, teacher.password_hash):
        raise AppError(401, "INVALID_CREDENTIALS", "Invalid email or password.")

    now = datetime.now(timezone.utc)
    refresh_token = generate_opaque_token(32)
    refresh_hash = hash_token(refresh_token)
    family_id = uuid4()
    db_sess = Session(
        school_id=teacher.school_id,
        teacher_id=teacher.id,
        refresh_token_hash=refresh_hash,
        family_id=family_id,
        expires_at=now + timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS),
    )
    session.add(db_sess)
    await session.flush()

    access_token, expires_in = create_access_token(
        teacher_id=teacher.id,
        school_id=teacher.school_id,
        role=teacher.role.value,
        session_id=db_sess.id,
        secret=settings.JWT_SECRET,
        algorithm=settings.JWT_ALGORITHM,
        expires_minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES,
        now=now,
    )

    await write_audit_log(
        session,
        school_id=teacher.school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="AUTH_LOGIN",
        resource_type="sessions",
        resource_id=db_sess.id,
        request_id=request_id,
    )
    await session.commit()
    return access_token, refresh_token, expires_in, teacher


async def refresh_session(
    session: AsyncSession,
    *,
    refresh_token: str,
    settings: Settings,
    request_id: str,
) -> tuple[str, str, int, Teacher]:
    """Rotate refresh token; revoke entire family immediately on reuse."""
    token_hash = hash_token(refresh_token)
    db_sess = await session.scalar(
        select(Session).where(Session.refresh_token_hash == token_hash)
    )
    if db_sess is None:
        raise AppError(401, "INVALID_REFRESH_TOKEN", "Invalid refresh token.")

    now = datetime.now(timezone.utc)
    if db_sess.revoked_at is not None or db_sess.rotated_at is not None:
        # Refresh token reuse detected -> revoke entire token family immediately
        await session.execute(
            update(Session)
            .where(Session.family_id == db_sess.family_id, Session.revoked_at.is_(None))
            .values(revoked_at=now)
        )
        await write_audit_log(
            session,
            school_id=db_sess.school_id,
            actor_type="SYSTEM",
            actor_id=db_sess.teacher_id,
            action="AUTH_REFRESH_REUSE_REVOKED",
            resource_type="sessions",
            resource_id=db_sess.id,
            reason="Refresh token reuse detected",
            request_id=request_id,
        )
        await session.commit()
        raise AppError(
            401,
            "REFRESH_TOKEN_REUSED",
            "Refresh token reuse detected; session family revoked.",
        )

    if _ensure_aware_utc(db_sess.expires_at) <= now:
        db_sess.revoked_at = now
        await session.commit()
        raise AppError(401, "REFRESH_TOKEN_EXPIRED", "Refresh token has expired.")

    teacher = await session.scalar(
        select(Teacher).where(
            Teacher.school_id == db_sess.school_id,
            Teacher.id == db_sess.teacher_id,
        )
    )
    school = await session.scalar(select(School).where(School.id == db_sess.school_id))
    if teacher is None or not teacher.is_active or school is None or school.status != "ACTIVE":
        db_sess.revoked_at = now
        await session.commit()
        raise AppError(401, "ACCOUNT_INACTIVE", "Account or school is inactive.")

    db_sess.rotated_at = now
    new_refresh_token = generate_opaque_token(32)
    new_sess = Session(
        school_id=db_sess.school_id,
        teacher_id=db_sess.teacher_id,
        refresh_token_hash=hash_token(new_refresh_token),
        family_id=db_sess.family_id,
        expires_at=now + timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS),
    )
    session.add(new_sess)
    await session.flush()

    access_token, expires_in = create_access_token(
        teacher_id=teacher.id,
        school_id=teacher.school_id,
        role=teacher.role.value,
        session_id=new_sess.id,
        secret=settings.JWT_SECRET,
        algorithm=settings.JWT_ALGORITHM,
        expires_minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES,
        now=now,
    )

    await write_audit_log(
        session,
        school_id=teacher.school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="AUTH_REFRESH",
        resource_type="sessions",
        resource_id=new_sess.id,
        request_id=request_id,
    )
    await session.commit()
    return access_token, new_refresh_token, expires_in, teacher


async def logout_session(
    session: AsyncSession,
    *,
    school_id: UUID,
    teacher_id: UUID,
    session_id: UUID,
    refresh_token: str | None,
    request_id: str,
) -> None:
    """Immediately revoke the current session (and optional refresh token)."""
    now = datetime.now(timezone.utc)
    await session.execute(
        update(Session)
        .where(
            Session.school_id == school_id,
            Session.teacher_id == teacher_id,
            Session.id == session_id,
            Session.revoked_at.is_(None),
        )
        .values(revoked_at=now)
    )
    if refresh_token:
        await session.execute(
            update(Session)
            .where(
                Session.school_id == school_id,
                Session.teacher_id == teacher_id,
                Session.refresh_token_hash == hash_token(refresh_token),
                Session.revoked_at.is_(None),
            )
            .values(revoked_at=now)
        )
    await write_audit_log(
        session,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher_id,
        action="AUTH_LOGOUT",
        resource_type="sessions",
        resource_id=session_id,
        request_id=request_id,
    )
    await session.commit()


async def authenticate_bearer_token(
    session: AsyncSession,
    *,
    token: str,
    settings: Settings,
) -> tuple[Teacher, Session]:
    """Validate JWT signature/expiry AND confirm live DB session & teacher are active."""
    claims = decode_access_token(
        token,
        secret=settings.JWT_SECRET,
        algorithm=settings.JWT_ALGORITHM,
    )
    try:
        teacher_id = UUID(str(claims["sub"]))
        school_id = UUID(str(claims["school_id"]))
        session_id = UUID(str(claims["sid"]))
    except Exception as exc:
        raise AppError(401, "INVALID_TOKEN", "Malformed JWT claims.") from exc

    db_sess = await session.scalar(
        select(Session).where(
            Session.school_id == school_id,
            Session.id == session_id,
            Session.teacher_id == teacher_id,
        )
    )
    if db_sess is None or db_sess.revoked_at is not None:
        raise AppError(401, "SESSION_REVOKED", "Session has been revoked.")

    now = datetime.now(timezone.utc)
    if _ensure_aware_utc(db_sess.expires_at) <= now:
        raise AppError(401, "SESSION_EXPIRED", "Session has expired.")

    teacher = await session.scalar(
        select(Teacher).where(
            Teacher.school_id == school_id,
            Teacher.id == teacher_id,
        )
    )
    school = await session.scalar(select(School).where(School.id == school_id))
    if teacher is None or not teacher.is_active or school is None or school.status != "ACTIVE":
        raise AppError(401, "ACCOUNT_INACTIVE", "Teacher account or school is inactive.")

    return teacher, db_sess


async def get_teacher_assigned_classes(
    session: AsyncSession,
    *,
    school_id: UUID,
    teacher_id: UUID,
) -> list[tuple[SchoolClass, Subject]]:
    """Return all (SchoolClass, Subject) pairs assigned to teacher_id in school_id."""
    stmt = (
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
            TeacherClass.school_id == school_id,
            TeacherClass.teacher_id == teacher_id,
        )
        .order_by(SchoolClass.name.asc(), Subject.code.asc())
    )
    return list((await session.execute(stmt)).all())


async def get_assigned_class_ids(
    session: AsyncSession,
    *,
    school_id: UUID,
    teacher_id: UUID,
) -> set[UUID]:
    """Return the set of class_ids assigned to teacher_id in school_id."""
    rows = await session.scalars(
        select(TeacherClass.class_id).where(
            TeacherClass.school_id == school_id,
            TeacherClass.teacher_id == teacher_id,
        )
    )
    return set(rows.all())


async def verify_class_access(
    session: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    class_id: UUID,
    subject_id: UUID | None = None,
    allow_admin: bool = False,
) -> SchoolClass:
    """Deny-by-default check ensuring class exists in school_id and teacher is assigned.

    Returns 404 for cross-school/missing classes and 403 for unassigned same-school classes.
    """
    school_class = await session.scalar(
        select(SchoolClass).where(
            SchoolClass.school_id == school_id,
            SchoolClass.id == class_id,
        )
    )
    if school_class is None:
        raise AppError(404, "CLASS_NOT_FOUND", "Class not found.")

    if allow_admin and teacher.role == UserRole.SCHOOL_ADMIN:
        return school_class

    stmt = select(TeacherClass.id).where(
        TeacherClass.school_id == school_id,
        TeacherClass.teacher_id == teacher.id,
        TeacherClass.class_id == class_id,
    )
    if subject_id is not None:
        stmt = stmt.where(TeacherClass.subject_id == subject_id)

    assigned = await session.scalar(stmt.limit(1))
    if assigned is None:
        raise AppError(
            403,
            "CLASS_ACCESS_DENIED",
            "You are not assigned to this class.",
        )
    return school_class


async def create_teacher_account(
    session: AsyncSession,
    *,
    school_id: UUID,
    actor_id: UUID,
    email: str,
    password: str,
    full_name: str,
    role: UserRole,
    reason: str,
    request_id: str,
) -> Teacher:
    email_norm = email.strip().lower()
    existing = await session.scalar(
        select(Teacher).where(
            Teacher.school_id == school_id,
            Teacher.email_normalized == email_norm,
        )
    )
    if existing is not None:
        raise AppError(409, "TEACHER_EXISTS", "A teacher with this email already exists.")

    teacher = Teacher(
        school_id=school_id,
        email_normalized=email_norm,
        password_hash=hash_password(password),
        full_name=full_name.strip(),
        role=role,
        is_active=True,
    )
    session.add(teacher)
    await session.flush()

    await write_audit_log(
        session,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=actor_id,
        action="ADMIN_CREATE_TEACHER",
        resource_type="teachers",
        resource_id=teacher.id,
        reason=reason,
        request_id=request_id,
        metadata={"role": role.value},
    )
    await session.commit()
    return teacher


async def update_teacher_account(
    session: AsyncSession,
    *,
    school_id: UUID,
    actor_id: UUID,
    target_teacher_id: UUID,
    full_name: str | None,
    role: UserRole | None,
    is_active: bool | None,
    reason: str,
    request_id: str,
) -> Teacher:
    teacher = await session.scalar(
        select(Teacher).where(
            Teacher.school_id == school_id,
            Teacher.id == target_teacher_id,
        )
    )
    if teacher is None:
        raise AppError(404, "TEACHER_NOT_FOUND", "Teacher not found.")

    if full_name is not None:
        teacher.full_name = full_name.strip()
    if role is not None:
        teacher.role = role
    if is_active is not None:
        teacher.is_active = is_active
        if not is_active:
            now = datetime.now(timezone.utc)
            await session.execute(
                update(Session)
                .where(
                    Session.school_id == school_id,
                    Session.teacher_id == teacher.id,
                    Session.revoked_at.is_(None),
                )
                .values(revoked_at=now)
            )

    await write_audit_log(
        session,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=actor_id,
        action="ADMIN_UPDATE_TEACHER",
        resource_type="teachers",
        resource_id=teacher.id,
        reason=reason,
        request_id=request_id,
        metadata={"is_active": teacher.is_active, "role": teacher.role.value},
    )
    await session.commit()
    return teacher


async def assign_class_teachers(
    session: AsyncSession,
    *,
    school_id: UUID,
    actor_id: UUID,
    class_id: UUID,
    assignments: list[tuple[UUID, UUID]],
    reason: str,
    request_id: str,
) -> list[tuple[UUID, UUID]]:
    """Replace teacher_classes assignments for class_id within school_id."""
    school_class = await session.scalar(
        select(SchoolClass).where(
            SchoolClass.school_id == school_id,
            SchoolClass.id == class_id,
        )
    )
    if school_class is None:
        raise AppError(404, "CLASS_NOT_FOUND", "Class not found.")

    unique_pairs = list(dict.fromkeys(assignments))
    for teacher_id, subject_id in unique_pairs:
        t = await session.scalar(
            select(Teacher.id).where(Teacher.school_id == school_id, Teacher.id == teacher_id)
        )
        if t is None:
            raise AppError(404, "TEACHER_NOT_FOUND", f"Teacher {teacher_id} not found.")
        subj = await session.scalar(
            select(Subject.id).where(Subject.school_id == school_id, Subject.id == subject_id)
        )
        if subj is None:
            raise AppError(404, "SUBJECT_NOT_FOUND", f"Subject {subject_id} not found.")

    await session.execute(
        delete(TeacherClass).where(
            TeacherClass.school_id == school_id,
            TeacherClass.class_id == class_id,
        )
    )
    for teacher_id, subject_id in unique_pairs:
        session.add(
            TeacherClass(
                school_id=school_id,
                teacher_id=teacher_id,
                class_id=class_id,
                subject_id=subject_id,
                assigned_by_teacher_id=actor_id,
            )
        )

    await write_audit_log(
        session,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=actor_id,
        action="ADMIN_ASSIGN_CLASS_TEACHERS",
        resource_type="classes",
        resource_id=class_id,
        reason=reason,
        request_id=request_id,
        metadata={"assignment_count": len(unique_pairs)},
    )
    await session.commit()
    return unique_pairs
