"""Startup Alembic migration runner with advisory locking and idempotent seed."""

from __future__ import annotations

import asyncio
import hashlib
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from alembic import command
from alembic.config import Config
from sqlalchemy import Connection, func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from backend.app.config import Settings, get_settings
from backend.app.core.security import hash_password, hash_token
from backend.app.db.models import (
    Enrolment,
    School,
    SchoolClass,
    Student,
    Subject,
    Teacher,
    TeacherClass,
    Worker,
)
from backend.app.db.session import create_session_maker
from shared.schemas import TaskKind, UserRole

_SQLITE_ASYNC_LOCK = asyncio.Lock()
_PG_ADVISORY_LOCK_ID = 72839104


@contextmanager
def _file_lock(lock_path: Path) -> Iterator[None]:
    """Cross-process file lock for SQLite startup migrations/seeding."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+b") as fh:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            if fh.tell() == 0 and os.path.getsize(lock_path) == 0:
                fh.write(b"\0")
                fh.flush()
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _sqlite_lock_path(database_url: str) -> Path:
    digest = hashlib.sha256(database_url.encode("utf-8")).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f"ml_lite_exam_migrate_{digest}.lock"


def _run_alembic_upgrade_sync(sync_conn: Connection, database_url: str) -> None:
    backend_dir = Path(__file__).resolve().parents[2]
    alembic_ini = backend_dir / "alembic.ini"
    alembic_dir = Path(__file__).resolve().parent / "alembic"

    cfg = Config(str(alembic_ini))
    cfg.set_main_option("script_location", str(alembic_dir))
    cfg.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    cfg.attributes["connection"] = sync_conn
    cfg.attributes["skip_logging_config"] = True
    command.upgrade(cfg, "head")


async def seed_initial_data(session: AsyncSession, settings: Settings) -> None:
    """Idempotently seed demo school, admin, teacher, class, subject, students, and worker."""
    school_count = await session.scalar(select(func.count()).select_from(School))
    if school_count and school_count > 0:
        # Ensure configured WORKER_TOKEN is registered if workers table is empty
        worker_count = await session.scalar(select(func.count()).select_from(Worker))
        if not worker_count:
            first_school_id = await session.scalar(select(School.id).limit(1))
            token_hash = settings.WORKER_TOKEN_HASH or hash_token(settings.WORKER_TOKEN)
            if first_school_id and token_hash:
                session.add(
                    Worker(
                        school_id=first_school_id,
                        name="default-worker",
                        token_hash=token_hash,
                        allowed_skills_json=[
                    TaskKind.VERIFY_MEDIA.value,
                    TaskKind.EXTRACT_PDF_TEXT.value,
                    TaskKind.MAP_SUBMISSION_PAGES.value,
                    TaskKind.SLICE_CAPTURE_GRID.value,
                ],
                        is_active=True,
                    )
                )
                await session.commit()
        return

    school = School(
        name="Demo Public School",
        slug="demo-school",
        status="ACTIVE",
        policy_version="2026.1",
        retention_days=settings.DEFAULT_RETENTION_DAYS,
    )
    session.add(school)
    await session.flush()

    admin = Teacher(
        school_id=school.id,
        email_normalized="admin@demo.school",
        password_hash=hash_password(settings.SEED_ADMIN_PASSWORD),
        full_name="Demo Admin",
        role=UserRole.SCHOOL_ADMIN,
        is_active=True,
    )
    teacher = Teacher(
        school_id=school.id,
        email_normalized="teacher@demo.school",
        password_hash=hash_password(settings.SEED_TEACHER_PASSWORD),
        full_name="Demo Teacher",
        role=UserRole.TEACHER,
        is_active=True,
    )
    session.add_all([admin, teacher])
    await session.flush()

    school_class = SchoolClass(
        school_id=school.id,
        name="Class 10-A",
        division="A",
        term="2026-T1",
        academic_year="2026",
        is_active=True,
    )
    subject = Subject(
        school_id=school.id,
        code="CS101",
        name="Computer Science",
    )
    session.add_all([school_class, subject])
    await session.flush()

    session.add(
        TeacherClass(
            school_id=school.id,
            teacher_id=teacher.id,
            class_id=school_class.id,
            subject_id=subject.id,
            assigned_by_teacher_id=admin.id,
        )
    )

    for roll in ("101", "102", "103"):
        student = Student(
            school_id=school.id,
            display_name=f"Student {roll}",
            school_record_id=f"DEMO-{roll}",
            is_active=True,
        )
        session.add(student)
        await session.flush()
        session.add(
            Enrolment(
                school_id=school.id,
                student_id=student.id,
                class_id=school_class.id,
                term="2026-T1",
                roll_number=roll,
                status="ACTIVE",
            )
        )

    worker_token_hash = settings.WORKER_TOKEN_HASH or hash_token(settings.WORKER_TOKEN)
    session.add(
        Worker(
            school_id=school.id,
            name="default-worker",
            token_hash=worker_token_hash,
            allowed_skills_json=[
                    TaskKind.VERIFY_MEDIA.value,
                    TaskKind.EXTRACT_PDF_TEXT.value,
                    TaskKind.MAP_SUBMISSION_PAGES.value,
                    TaskKind.SLICE_CAPTURE_GRID.value,
                ],
            is_active=True,
        )
    )

    await session.commit()


async def run_startup_migrations_and_seed(
    engine: AsyncEngine,
    settings: Settings | None = None,
) -> None:
    """Acquire dialect-appropriate advisory lock, run Alembic upgrade head, and seed."""
    cfg = settings or get_settings()
    db_url = str(engine.url.render_as_string(hide_password=False))
    is_postgres = engine.dialect.name == "postgresql"

    if is_postgres:
        async with engine.connect() as conn:
            await conn.execute(text(f"SELECT pg_advisory_lock({_PG_ADVISORY_LOCK_ID})"))
            try:
                await conn.run_sync(_run_alembic_upgrade_sync, db_url)
                await conn.commit()
                session_maker = create_session_maker(engine)
                async with session_maker() as session:
                    await seed_initial_data(session, cfg)
            finally:
                await conn.execute(text(f"SELECT pg_advisory_unlock({_PG_ADVISORY_LOCK_ID})"))
                await conn.commit()
        return

    async with _SQLITE_ASYNC_LOCK:
        with _file_lock(_sqlite_lock_path(db_url)):
            async with engine.begin() as conn:
                await conn.run_sync(_run_alembic_upgrade_sync, db_url)
            session_maker = create_session_maker(engine)
            async with session_maker() as session:
                await seed_initial_data(session, cfg)
