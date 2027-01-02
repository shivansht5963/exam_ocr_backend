"""Milestone M1b tests: health, schema/Alembic, T01 auth/RBAC, T02 media, T08 retention."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import jwt
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import ForeignKeyConstraint, UniqueConstraint, create_engine, inspect, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.config import Settings
from backend.app.core.concurrency import parse_if_match, verify_etag
from backend.app.core.errors import AppError
from backend.app.core.flags import require_feature
from backend.app.core.logging import RedactingFilter
from backend.app.core.security import hash_password, sign_storage_token
from backend.app.db.base import Base
from backend.app.db.models import (
    AIJob,
    Answer,
    AnswerRevision,
    AuditLog,
    Enrolment,
    Exam,
    ExamQuestion,
    ExamRoster,
    ExamVersion,
    GradeDecision,
    MediaObject,
    ReleaseItem,
    ResultRelease,
    School,
    SchoolClass,
    Student,
    Subject,
    Submission,
    SubmissionPage,
    Teacher,
)
from backend.app.db.seed import run_startup_migrations_and_seed
from backend.app.services.storage_service import (
    LocalObjectStorageBackend,
    MAX_IMAGE_BYTES,
    handle_verify_media_fail,
    handle_verify_media_result,
    purge_expired_media_and_staging,
)
from backend.tests.conftest import (
    auth_headers,
    login_user,
    make_jpeg_bytes,
    make_minimal_pdf_bytes,
    make_png_bytes,
)
from shared.schemas import (
    AttendanceStatus,
    CaptureMode,
    ExamState,
    JobStatus,
    MappingStatus,
    MediaLifecycleState,
    MediaPurpose,
    SubmissionState,
    TaskKind,
    UserRole,
)


pytestmark = pytest.mark.anyio


async def test_health_and_request_id(client: httpx.AsyncClient):
    resp = await client.get("/v1/health")
    assert resp.status_code == 200
    assert "X-Request-Id" in resp.headers
    body = resp.json()
    assert body["status"] == "ok"
    assert body["schema_ready"] is True
    assert body["cloud_ai_enabled"] is False
    assert resp.headers["cache-control"] == "no-store"
    assert body["flags"] == {
        "question_banks": True, "handwriting_profiles": True,
        "hf_ocr_configured": False,
        "kaggle_launch_configured": False, "kaggle_archive_configured": False,
    }


async def test_health_checks_live_connection_and_keeps_secrets_private(
    client, app_instance, test_settings, monkeypatch,
):
    test_settings.KAGGLE_LAUNCH_ENABLED = True
    test_settings.STORAGE_BACKEND = "kaggle"
    monkeypatch.setenv("KAGGLE_API_TOKEN", "private-test-value")
    response = await client.get("/v1/health")
    assert "private-test-value" not in response.text
    assert response.json()["flags"]["kaggle_launch_configured"]
    assert response.json()["flags"]["kaggle_archive_configured"]

    class FailedEngine:
        def connect(self):
            raise ConnectionError("private-test-value")

    monkeypatch.setattr(app_instance.state, "db_engine", FailedEngine())
    failed = await client.get("/v1/health")
    assert failed.status_code == 503 and "DATABASE_UNAVAILABLE" in failed.text
    assert "private-test-value" not in failed.text


def test_schema_has_40_tables_composite_uniques_and_alembic_upgrade(tmp_path: Path):
    assert len(Base.metadata.tables) == 40

    # Verify all 39 school-owned tables declare UniqueConstraint("school_id", "id")
    for table_name, table in Base.metadata.tables.items():
        if table_name == "schools":
            continue
        has_uq = any(
            isinstance(c, UniqueConstraint) and {col.name for col in c.columns} == {"school_id", "id"}
            for c in table.constraints
        )
        assert has_uq, f"Table {table_name} missing UniqueConstraint('school_id', 'id')"

    # Verify the 5 circular pointer columns do NOT have DB-level FKs
    circular_cols = {
        ("questions", "current_version_id"),
        ("exams", "current_version_id"),
        ("exams", "latest_release_id"),
        ("answers", "current_draft_id"),
        ("answers", "current_decision_id"),
    }
    for tbl_name, col_name in circular_cols:
        tbl = Base.metadata.tables[tbl_name]
        for fk in tbl.constraints:
            if isinstance(fk, ForeignKeyConstraint):
                assert col_name not in {c.name for c in fk.columns}

    # Run Alembic upgrade head against a fresh SQLite DB
    db_path = tmp_path / "alembic_check.db"
    backend_dir = Path(__file__).resolve().parents[1]
    cfg = Config(str(backend_dir / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_dir / "app" / "db" / "alembic"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite+aiosqlite:///{db_path.as_posix()}")
    cfg.attributes["skip_logging_config"] = True
    command.upgrade(cfg, "head")

    sync_engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    inspector = inspect(sync_engine)
    tables = set(inspector.get_table_names())
    sync_engine.dispose()
    assert len(tables - {"alembic_version"}) == 40


async def test_startup_seed_is_idempotent(app_instance, test_settings: Settings, db_session: AsyncSession):
    await run_startup_migrations_and_seed(app_instance.state.db_engine, test_settings)
    schools = (await db_session.scalars(select(School))).all()
    assert len(schools) == 1
    assert schools[0].slug == "demo-school"
    enrolments = (await db_session.scalars(select(Enrolment))).all()
    assert {e.roll_number for e in enrolments} == {"101", "102", "103"}


async def test_t01_tenant_class_isolation_session_revocation_and_refresh_reuse(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    admin_auth: dict,
    teacher_auth: dict,
    test_settings: Settings,
):
    # 1. Verify /v1/me and JWT claims
    claims = jwt.decode(
        teacher_auth["access_token"],
        test_settings.JWT_SECRET,
        algorithms=["HS256"],
    )
    for key in ("sub", "school_id", "role", "sid", "iat", "exp", "jti"):
        assert key in claims

    me_resp = await client.get("/v1/me", headers=auth_headers(teacher_auth["access_token"]))
    assert me_resp.status_code == 200
    me_data = me_resp.json()
    assert me_data["teacher"]["email"] == "teacher@demo.school"
    assert len(me_data["classes"]) == 1
    class_a_id = me_data["classes"][0]["class_id"]
    subject_id = me_data["classes"][0]["subject_id"]

    # 2. Admin creates Teacher B and Class B, assigns Teacher B to Class B only
    t_b_resp = await client.post(
        "/v1/admin/teachers",
        headers=auth_headers(admin_auth["access_token"]),
        json={
            "email": "teacher_b@demo.school",
            "password": "TeacherB!2026",
            "full_name": "Teacher B",
            "role": "TEACHER",
            "reason": "Onboard Teacher B",
        },
    )
    assert t_b_resp.status_code == 201, t_b_resp.text
    teacher_b_id = t_b_resp.json()["id"]

    cls_b_resp = await client.post(
        "/v1/classes",
        headers=auth_headers(admin_auth["access_token"]),
        json={
            "name": "Class 10-B",
            "division": "B",
            "term": "2026-T1",
            "academic_year": "2026",
        },
    )
    assert cls_b_resp.status_code == 201
    class_b_id = cls_b_resp.json()["id"]

    assign_resp = await client.put(
        f"/v1/classes/{class_b_id}/teachers",
        headers=auth_headers(admin_auth["access_token"]),
        json={
            "assignments": [{"teacher_id": teacher_b_id, "subject_id": subject_id}],
            "reason": "Assign Teacher B to Class 10-B",
        },
    )
    assert assign_resp.status_code == 200

    teacher_b_auth = await login_user(client, "teacher_b@demo.school", "TeacherB!2026")
    b_headers = auth_headers(teacher_b_auth["access_token"])

    # Teacher A enrols/lists students in Class A and records consent for student 101
    a_students = await client.get(
        f"/v1/classes/{class_a_id}/students",
        headers=auth_headers(teacher_auth["access_token"]),
    )
    assert a_students.status_code == 200
    student_101_id = a_students.json()["items"][0]["student_id"]

    c_resp = await client.post(
        f"/v1/students/{student_101_id}/consents",
        headers=auth_headers(teacher_auth["access_token"]),
        json={"purpose": "EXAM_MARKING", "policy_revision": "2026.1"},
    )
    assert c_resp.status_code == 201

    # Teacher B is DENIED Teacher A's class, students, consents, and media
    assert (await client.get(f"/v1/classes/{class_a_id}/students", headers=b_headers)).status_code == 403
    assert (
        await client.post(
            f"/v1/classes/{class_a_id}/students",
            headers=b_headers,
            json={
                "display_name": "Intruder",
                "school_record_id": "INTR-1",
                "roll_number": "999",
            },
        )
    ).status_code == 403
    assert (
        await client.get(f"/v1/students/{student_101_id}/consents", headers=b_headers)
    ).status_code == 403
    b_student_list = await client.get("/v1/students", headers=b_headers)
    assert b_student_list.status_code == 200
    assert b_student_list.json()["items"] == []

    # Teacher A uploads media -> Teacher B is denied access
    presign_a = await client.post(
        "/v1/uploads/presign",
        headers=auth_headers(teacher_auth["access_token"]),
        json={"purpose": "SUBMISSION_PAGE", "mime_type": "image/png", "size_bytes": 100},
    )
    assert presign_a.status_code == 201
    media_a_id = presign_a.json()["media_id"]
    put_resp = await client.put(
        presign_a.json()["upload_url"],
        content=make_png_bytes(),
        headers={"Content-Type": "image/png"},
    )
    assert put_resp.status_code == 200
    conf_a = await client.post(
        f"/v1/uploads/{media_a_id}/confirm",
        headers=auth_headers(teacher_auth["access_token"]),
    )
    assert conf_a.status_code == 200
    assert (await client.get(f"/v1/media/{media_a_id}/access", headers=b_headers)).status_code == 403
    assert (await client.get(f"/v1/uploads/{media_a_id}", headers=b_headers)).status_code == 403

    # 3. Cross-school tenant isolation -> 404 without metadata leak
    school2 = School(name="Other School", slug="other-school", status="ACTIVE")
    db_session.add(school2)
    await db_session.flush()
    other_teacher = Teacher(
        school_id=school2.id,
        email_normalized="other@other.school",
        password_hash=hash_password("OtherPass!2026"),
        full_name="Other Teacher",
        role=UserRole.TEACHER,
        is_active=True,
    )
    db_session.add(other_teacher)
    await db_session.commit()

    other_auth = await login_user(client, "other@other.school", "OtherPass!2026")
    o_headers = auth_headers(other_auth["access_token"])
    assert (await client.get(f"/v1/classes/{class_a_id}/students", headers=o_headers)).status_code == 404
    assert (await client.get(f"/v1/media/{media_a_id}/access", headers=o_headers)).status_code == 404

    # 4. Refresh token rotation and reuse family revocation
    r1 = teacher_b_auth["refresh_token"]
    ref_resp = await client.post("/v1/auth/refresh", json={"refresh_token": r1})
    assert ref_resp.status_code == 200
    r2 = ref_resp.json()["refresh_token"]
    a2 = ref_resp.json()["access_token"]
    assert r2 != r1

    # Replay r1 -> must return 401 and revoke entire family including r2/a2!
    reuse_resp = await client.post("/v1/auth/refresh", json={"refresh_token": r1})
    assert reuse_resp.status_code == 401
    assert reuse_resp.json()["error_code"] == "REFRESH_TOKEN_REUSED"
    assert (await client.post("/v1/auth/refresh", json={"refresh_token": r2})).status_code == 401
    assert (await client.get("/v1/me", headers=auth_headers(a2))).status_code == 401

    # 5. Logout immediately revokes access token
    fresh_a = await login_user(client, "teacher@demo.school", test_settings.SEED_TEACHER_PASSWORD)
    a_tok = fresh_a["access_token"]
    assert (await client.get("/v1/me", headers=auth_headers(a_tok))).status_code == 200
    logout_resp = await client.post("/v1/auth/logout", headers=auth_headers(a_tok))
    assert logout_resp.status_code == 204
    assert (await client.get("/v1/me", headers=auth_headers(a_tok))).status_code == 401

    # 6. Admin disabling teacher revokes all active sessions immediately
    t_b2 = await login_user(client, "teacher_b@demo.school", "TeacherB!2026")
    assert (await client.get("/v1/me", headers=auth_headers(t_b2["access_token"]))).status_code == 200
    disable_resp = await client.patch(
        f"/v1/admin/teachers/{teacher_b_id}",
        headers=auth_headers(admin_auth["access_token"]),
        json={"is_active": False, "reason": "Left school"},
    )
    assert disable_resp.status_code == 200
    assert (await client.get("/v1/me", headers=auth_headers(t_b2["access_token"]))).status_code == 401


async def test_t02_upload_verification_idempotency_dedup_and_bad_files(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    teacher_auth: dict,
    test_settings: Settings,
):
    headers = auth_headers(teacher_auth["access_token"])
    png_bytes = make_png_bytes(40, 24)

    # 1. Presign idempotency replay & conflict
    presign_body = {
        "purpose": "SUBMISSION_PAGE",
        "mime_type": "image/png",
        "size_bytes": len(png_bytes),
    }
    p1 = await client.post(
        "/v1/uploads/presign",
        headers={**headers, "Idempotency-Key": "presign-key-1"},
        json=presign_body,
    )
    p2 = await client.post(
        "/v1/uploads/presign",
        headers={**headers, "Idempotency-Key": "presign-key-1"},
        json=presign_body,
    )
    assert p1.status_code == 201 and p2.status_code == 201
    assert p1.json()["media_id"] == p2.json()["media_id"]

    p_conflict = await client.post(
        "/v1/uploads/presign",
        headers={**headers, "Idempotency-Key": "presign-key-1"},
        json={**presign_body, "size_bytes": len(png_bytes) + 10},
    )
    assert p_conflict.status_code == 409
    assert p_conflict.json()["error_code"] == "IDEMPOTENCY_CONFLICT"

    media_id = p1.json()["media_id"]
    upload_url = p1.json()["upload_url"]

    # Local storage security checks: bad token, path traversal token, wrong content type
    assert (await client.put("/v1/storage/local/tampered.sig", content=b"abc")).status_code == 403
    bad_tok = sign_storage_token(
        {
            "bucket": "local",
            "key": "../escape.png",
            "op": "PUT",
            "exp": int((datetime.now(timezone.utc) + timedelta(minutes=5)).timestamp()),
            "content_type": "image/png",
            "max_bytes": 1024,
        },
        test_settings.STORAGE_SIGNING_SECRET,
    )
    assert (await client.put(f"/v1/storage/local/{bad_tok}", content=png_bytes)).status_code == 403
    assert (
        await client.put(upload_url, content=png_bytes, headers={"Content-Type": "application/pdf"})
    ).status_code == 415

    # Upload real PNG & confirm twice (state-idempotent & Idempotency-Key)
    assert (
        await client.put(upload_url, content=png_bytes, headers={"Content-Type": "image/png"})
    ).status_code == 200

    c1 = await client.post(
        f"/v1/uploads/{media_id}/confirm",
        headers={**headers, "Idempotency-Key": "confirm-key-1"},
    )
    c2 = await client.post(f"/v1/uploads/{media_id}/confirm", headers=headers)
    assert c1.status_code == 200 and c2.status_code == 200
    assert c1.json()["lifecycle_state"] == "READY"
    assert c1.json()["width_px"] == 40
    assert c1.json()["height_px"] == 24
    assert c1.json()["final_key"].endswith(f"{media_id}.png")

    storage_root = Path(test_settings.LOCAL_STORAGE_DIR)
    assert (storage_root / c1.json()["final_key"]).is_file()
    assert not (storage_root / f"staging/{media_id}").exists()

    # Access signed GET URL returns exact bytes
    acc = await client.get(f"/v1/media/{media_id}/access", headers=headers)
    assert acc.status_code == 200
    dl = await client.get(acc.json()["access_url"])
    assert dl.status_code == 200
    assert dl.content == png_bytes

    # 2. Deduplication check: identical bytes uploaded again -> canonical_media_id set + unique final_key
    p_dup = await client.post("/v1/uploads/presign", headers=headers, json=presign_body)
    dup_id = p_dup.json()["media_id"]
    await client.put(p_dup.json()["upload_url"], content=png_bytes, headers={"Content-Type": "image/png"})
    c_dup = await client.post(f"/v1/uploads/{dup_id}/confirm", headers=headers)
    assert c_dup.status_code == 200
    assert c_dup.json()["canonical_media_id"] == media_id
    assert "DUPLICATE_UPLOAD_DETECTED" in c_dup.json()["warnings"]
    assert c_dup.json()["final_key"] != c1.json()["final_key"]
    assert (storage_root / c_dup.json()["final_key"]).is_file()

    # 3. Spoofed magic header rejected cleanly (422) with zero AI jobs
    p_spoof = await client.post("/v1/uploads/presign", headers=headers, json=presign_body)
    spoof_id = p_spoof.json()["media_id"]
    await client.put(
        p_spoof.json()["upload_url"],
        content=b"%PDF-1.4 spoofed payload",
        headers={"Content-Type": "image/png"},
    )
    c_spoof = await client.post(f"/v1/uploads/{spoof_id}/confirm", headers=headers)
    assert c_spoof.status_code == 422
    assert c_spoof.json()["error_code"] == "SPOOFED_MAGIC_BYTES"
    assert not (storage_root / f"staging/{spoof_id}").exists()
    jobs_count = len((await db_session.scalars(select(AIJob))).all())
    assert jobs_count == 0

    # 4. >10 MB image rejected cleanly (413) with zero AI jobs
    p_big = await client.post("/v1/uploads/presign", headers=headers, json=presign_body)
    big_id = p_big.json()["media_id"]
    oversized_path = storage_root / "staging" / big_id
    oversized_path.parent.mkdir(parents=True, exist_ok=True)
    oversized_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * (MAX_IMAGE_BYTES + 1024))
    c_big = await client.post(f"/v1/uploads/{big_id}/confirm", headers=headers)
    assert c_big.status_code == 413
    assert not oversized_path.exists()
    assert len((await db_session.scalars(select(AIJob))).all()) == 0

    # 5. PDF upload queues single VERIFY_MEDIA job & handlers work
    pdf_bytes = make_minimal_pdf_bytes()
    p_pdf = await client.post(
        "/v1/uploads/presign",
        headers=headers,
        json={"purpose": "QUESTION_BANK_FILE", "mime_type": "application/pdf", "size_bytes": len(pdf_bytes)},
    )
    assert p_pdf.status_code == 201
    pdf_id = p_pdf.json()["media_id"]
    await client.put(
        p_pdf.json()["upload_url"],
        content=pdf_bytes,
        headers={"Content-Type": "application/pdf"},
    )
    c_pdf = await client.post(f"/v1/uploads/{pdf_id}/confirm", headers=headers)
    assert c_pdf.status_code == 202
    assert c_pdf.json()["lifecycle_state"] == "VERIFYING"
    job_id = c_pdf.json()["job_id"]
    assert job_id is not None

    # Confirming again returns 202 without duplicate jobs
    c_pdf2 = await client.post(f"/v1/uploads/{pdf_id}/confirm", headers=headers)
    assert c_pdf2.status_code == 202
    assert c_pdf2.json()["job_id"] == job_id

    job = await db_session.scalar(select(AIJob).where(AIJob.id == uuid4() if False else AIJob.kind == TaskKind.VERIFY_MEDIA))
    assert job is not None
    storage_backend = LocalObjectStorageBackend(
        test_settings.LOCAL_STORAGE_DIR, test_settings.STORAGE_SIGNING_SECRET
    )
    final_pdf_key = f"final/{job.school_id}/QUESTION_BANK_FILE/{pdf_id}.pdf"
    storage_backend.put_bytes(final_pdf_key, pdf_bytes, "application/pdf")
    await handle_verify_media_result(
        db_session,
        job,
        {
            "media_id": pdf_id,
            "verified_size_bytes": len(pdf_bytes),
            "verified_sha256": "a" * 64,
            "mime_type": "application/pdf",
            "page_count": 1,
            "final_key": final_pdf_key,
        },
        storage=storage_backend,
    )
    await db_session.commit()
    st_resp = await client.get(f"/v1/uploads/{pdf_id}", headers=headers)
    assert st_resp.status_code == 200
    assert st_resp.json()["lifecycle_state"] == "READY"
    assert st_resp.json()["page_count"] == 1

    # Also check handle_verify_media_fail cleans up staging & marks REJECTED
    p_bad_pdf = await client.post(
        "/v1/uploads/presign",
        headers=headers,
        json={"purpose": "QUESTION_BANK_FILE", "mime_type": "application/pdf", "size_bytes": len(pdf_bytes)},
    )
    bad_pdf_id = p_bad_pdf.json()["media_id"]
    await client.put(
        p_bad_pdf.json()["upload_url"],
        content=pdf_bytes,
        headers={"Content-Type": "application/pdf"},
    )
    c_bad_pdf = await client.post(f"/v1/uploads/{bad_pdf_id}/confirm", headers=headers)
    assert c_bad_pdf.status_code == 202
    bad_job = await db_session.scalar(
        select(AIJob).where(AIJob.target_entity_id == UUID(c_bad_pdf.json()["media_id"]))
    )
    await handle_verify_media_fail(
        db_session,
        bad_job,
        "CORRUPT_PDF",
        "Failed to parse PDF",
        storage=storage_backend,
    )
    await db_session.commit()
    assert not (storage_root / f"staging/{bad_pdf_id}").exists()
    bad_status = await client.get(f"/v1/uploads/{bad_pdf_id}", headers=headers)
    assert bad_status.json()["lifecycle_state"] == "REJECTED"
    assert bad_status.json()["rejection_code"] == "CORRUPT_PDF"


async def test_t08_staging_and_retention_purge_preserves_verified_grades(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    admin_auth: dict,
    teacher_auth: dict,
    test_settings: Settings,
):
    storage_backend = LocalObjectStorageBackend(
        test_settings.LOCAL_STORAGE_DIR, test_settings.STORAGE_SIGNING_SECRET
    )
    t_headers = auth_headers(teacher_auth["access_token"])
    a_headers = auth_headers(admin_auth["access_token"])
    school_id = (await db_session.scalar(select(School))).id
    teacher = await db_session.scalar(
        select(Teacher).where(Teacher.email_normalized == "teacher@demo.school")
    )
    school_class = await db_session.scalar(select(SchoolClass).where(SchoolClass.school_id == school_id))
    subject = await db_session.scalar(select(Subject).where(Subject.school_id == school_id))
    enrolment = await db_session.scalar(
        select(Enrolment).where(Enrolment.school_id == school_id, Enrolment.roll_number == "101")
    )

    # 1. Create an expired >24h staging upload
    p_stale = await client.post(
        "/v1/uploads/presign",
        headers=t_headers,
        json={"purpose": "SUBMISSION_PAGE", "mime_type": "image/jpeg", "size_bytes": 500},
    )
    stale_id = p_stale.json()["media_id"]
    await client.put(
        p_stale.json()["upload_url"],
        content=make_jpeg_bytes(),
        headers={"Content-Type": "image/jpeg"},
    )
    stale_obj = await db_session.scalar(select(MediaObject).where(MediaObject.id == UUID(stale_id)))
    stale_obj.created_at = datetime.now(timezone.utc) - timedelta(hours=25)
    stale_obj.retention_until = datetime.now(timezone.utc) + timedelta(days=29)

    # 2. Create a READY media past 30d retention linked to an approved submission & release
    p_old = await client.post(
        "/v1/uploads/presign",
        headers=t_headers,
        json={"purpose": "SUBMISSION_PAGE", "mime_type": "image/png", "size_bytes": 500},
    )
    old_id = p_old.json()["media_id"]
    await client.put(
        p_old.json()["upload_url"],
        content=make_png_bytes(),
        headers={"Content-Type": "image/png"},
    )
    c_old = await client.post(f"/v1/uploads/{old_id}/confirm", headers=t_headers)
    assert c_old.status_code == 200
    old_final_key = c_old.json()["final_key"]
    old_obj = await db_session.scalar(select(MediaObject).where(MediaObject.id == UUID(old_id)))
    old_obj.retention_until = datetime.now(timezone.utc) - timedelta(hours=1)

    # 3. Create a fresh READY media that must NOT be purged
    p_fresh = await client.post(
        "/v1/uploads/presign",
        headers=t_headers,
        json={"purpose": "SUBMISSION_PAGE", "mime_type": "image/png", "size_bytes": 500},
    )
    fresh_id = p_fresh.json()["media_id"]
    await client.put(
        p_fresh.json()["upload_url"],
        content=make_png_bytes(16, 16),
        headers={"Content-Type": "image/png"},
    )
    c_fresh = await client.post(f"/v1/uploads/{fresh_id}/confirm", headers=t_headers)
    fresh_final_key = c_fresh.json()["final_key"]

    # Build minimal exam -> submission -> grade_decision -> result_release linked to old_obj
    exam = Exam(
        school_id=school_id,
        class_id=school_class.id,
        subject_id=subject.id,
        created_by_teacher_id=teacher.id,
        title="Midterm",
        capture_mode=CaptureMode.TEMPLATE_FIRST,
        total_marks=Decimal("5.00"),
        state=ExamState.CLOSED,
    )
    db_session.add(exam)
    await db_session.flush()

    ev = ExamVersion(
        school_id=school_id,
        exam_id=exam.id,
        paper_revision=1,
        capture_mode=CaptureMode.TEMPLATE_FIRST,
        total_marks=Decimal("5.00"),
    )
    db_session.add(ev)
    await db_session.flush()

    eq = ExamQuestion(
        school_id=school_id,
        exam_version_id=ev.id,
        display_order=1,
        label="Q1",
        prompt_text="Explain stacks.",
        max_marks=Decimal("5.00"),
        mark_step=Decimal("0.50"),
    )
    er = ExamRoster(
        school_id=school_id,
        exam_version_id=ev.id,
        enrolment_id=enrolment.id,
        student_id=enrolment.student_id,
        roll_number="101",
        attendance_status=AttendanceStatus.PRESENT,
    )
    db_session.add_all([eq, er])
    await db_session.flush()

    sub = Submission(
        school_id=school_id,
        exam_id=exam.id,
        exam_version_id=ev.id,
        exam_roster_id=er.id,
        attempt_number=1,
        revision=1,
        state=SubmissionState.APPROVED,
        capture_mode=CaptureMode.TEMPLATE_FIRST,
        uploaded_by_teacher_id=teacher.id,
        total_awarded_marks=Decimal("4.50"),
    )
    db_session.add(sub)
    await db_session.flush()

    sp = SubmissionPage(
        school_id=school_id,
        submission_id=sub.id,
        page_number=1,
        page_revision=1,
        raw_media_id=old_obj.id,
        is_active=True,
    )
    ans = Answer(
        school_id=school_id,
        submission_id=sub.id,
        exam_question_id=eq.id,
        current_revision_num=1,
        mapping_status=MappingStatus.MAPPED,
    )
    db_session.add_all([sp, ans])
    await db_session.flush()

    ar = AnswerRevision(
        school_id=school_id,
        answer_id=ans.id,
        revision_num=1,
        transcript_text="LIFO structure",
        editor_teacher_id=teacher.id,
    )
    db_session.add(ar)
    await db_session.flush()

    gd = GradeDecision(
        school_id=school_id,
        answer_id=ans.id,
        answer_revision_id=ar.id,
        is_counted=True,
        criterion_marks_json=[{"id": "c1", "marks": "4.5"}],
        total_marks=Decimal("4.50"),
        reviewer_teacher_id=teacher.id,
        is_current=True,
    )
    rel = ResultRelease(
        school_id=school_id,
        exam_id=exam.id,
        exam_version_id=ev.id,
        release_revision=1,
        released_by_teacher_id=teacher.id,
    )
    db_session.add_all([gd, rel])
    await db_session.flush()

    ri = ReleaseItem(
        school_id=school_id,
        result_release_id=rel.id,
        exam_roster_id=er.id,
        submission_id=sub.id,
        roll_number="101",
        attendance_status=AttendanceStatus.PRESENT,
        per_question_marks_json={"Q1": "4.5"},
        total_marks=Decimal("4.50"),
        max_marks=Decimal("5.00"),
        decision_ids_json=[str(gd.id)],
    )
    db_session.add(ri)
    await db_session.commit()

    # Trigger retention purge via admin API
    purge_resp = await client.post(
        "/v1/admin/retention/purge",
        headers=a_headers,
        json={"reason": "30-day retention test"},
    )
    assert purge_resp.status_code == 200
    summary = purge_resp.json()
    assert summary["expired_staging_count"] == 1
    assert summary["purged_retention_count"] == 1

    # Verify storage objects removed for stale staging and expired final, preserved for fresh
    assert not storage_backend.exists(f"staging/{stale_id}")
    assert not storage_backend.exists(old_final_key)
    assert storage_backend.exists(fresh_final_key)

    # Verify DB states and preserved grade/release integrity
    gd_id = gd.id
    ri_id = ri.id
    db_session.expire_all()
    stale_after = await db_session.scalar(select(MediaObject).where(MediaObject.id == UUID(stale_id)))
    old_after = await db_session.scalar(select(MediaObject).where(MediaObject.id == UUID(old_id)))
    assert stale_after.lifecycle_state == MediaLifecycleState.EXPIRED
    assert old_after.lifecycle_state == MediaLifecycleState.PURGED

    gd_after = await db_session.scalar(select(GradeDecision).where(GradeDecision.id == gd_id))
    ri_after = await db_session.scalar(select(ReleaseItem).where(ReleaseItem.id == ri_id))
    assert gd_after is not None and gd_after.total_marks == Decimal("4.50")
    assert ri_after is not None and ri_after.total_marks == Decimal("4.50")


async def test_roster_import_flags_concurrency_and_redaction(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    admin_auth: dict,
    teacher_auth: dict,
):
    t_headers = auth_headers(teacher_auth["access_token"])
    a_headers = auth_headers(admin_auth["access_token"])

    # Feature flag disabled -> 404 FEATURE_DISABLED
    dep = require_feature("ENABLE_QUESTION_BANKS")
    with pytest.raises(AppError) as exc_info:
        dep(Settings(ENABLE_QUESTION_BANKS=False))
    assert exc_info.value.status_code == 404
    assert exc_info.value.error_code == "FEATURE_DISABLED"

    # ETag / If-Match parser normalization
    assert parse_if_match('W/"1"') == 1
    assert parse_if_match('"2"') == 2
    assert parse_if_match(None, 3) == 3
    assert parse_if_match('W/"4"', 9) == 4
    with pytest.raises(AppError) as etag_err:
        parse_if_match("not-an-etag")
    assert etag_err.value.status_code == 412
    with pytest.raises(AppError) as mismatch_err:
        verify_etag(2, 'W/"1"')
    assert mismatch_err.value.status_code == 412

    # CSV roster import preview + duplicate active roll rejection + clean commit
    me = (await client.get("/v1/me", headers=t_headers)).json()
    class_id = me["classes"][0]["class_id"]
    bad_csv = "roll_number,display_name,school_record_id\n101,Dup Roll,DEMO-999\n104,Good,DEMO-104\n"
    prev = await client.post(
        f"/v1/classes/{class_id}/imports",
        headers=t_headers,
        json={"mode": "preview", "csv_text": bad_csv},
    )
    assert prev.status_code == 200
    assert prev.json()["error_count"] == 1
    assert prev.json()["valid_count"] == 1

    bad_commit = await client.post(
        f"/v1/classes/{class_id}/imports",
        headers=t_headers,
        json={"mode": "commit", "csv_text": bad_csv},
    )
    assert bad_commit.status_code == 409

    good_csv = "roll_number,display_name,school_record_id\n104,Student 104,DEMO-104\n"
    good_commit = await client.post(
        f"/v1/classes/{class_id}/imports",
        headers=t_headers,
        json={"mode": "commit", "csv_text": good_csv},
    )
    assert good_commit.status_code == 200
    assert good_commit.json()["committed_count"] == 1

    # Logging redaction filter test
    filt = RedactingFilter()
    rec = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig12345 /v1/storage/local/abc.def password=secret123",
        args=(),
        exc_info=None,
    )
    filt.filter(rec)
    assert "eyJhbGci" not in rec.msg
    assert "abc.def" not in rec.msg
    assert "secret123" not in rec.msg

    # Audit log pagination and scrubbing
    audit_resp = await client.get("/v1/admin/audit?limit=5", headers=a_headers)
    assert audit_resp.status_code == 200
    assert "items" in audit_resp.json()
    for item in audit_resp.json()["items"]:
        meta = item.get("metadata") or {}
        assert "signed_url" not in meta
        assert "password" not in meta


async def test_roster_query_filters_and_csv_preview_active_student_conflict(
    client: httpx.AsyncClient,
    admin_auth: dict,
    teacher_auth: dict,
):
    a_headers = auth_headers(admin_auth["access_token"])
    t_headers = auth_headers(teacher_auth["access_token"])

    # Create another class in a distinct term + subject + teacher to test filters and RBAC
    cls_t2 = await client.post(
        "/v1/classes",
        headers=a_headers,
        json={
            "name": "Class Filter B",
            "division": "B",
            "term": "2026-T2",
            "academic_year": "2026",
        },
    )
    assert cls_t2.status_code == 201, cls_t2.text
    cls_t2_id = cls_t2.json()["id"]

    subj_t2 = await client.post(
        "/v1/subjects",
        headers=a_headers,
        json={"code": "CHEM2", "name": "Chemistry II"},
    )
    assert subj_t2.status_code == 201, subj_t2.text

    teacher2 = await client.post(
        "/v1/admin/teachers",
        headers=a_headers,
        json={
            "email": "teacher.filter@demo.school",
            "full_name": "Filter Teacher",
            "password": "FilterPass!2026",
            "role": "TEACHER",
            "reason": "Test teacher for roster filter isolation",
        },
    )
    assert teacher2.status_code == 201, teacher2.text

    assign = await client.put(
        f"/v1/classes/{cls_t2_id}/teachers",
        headers=a_headers,
        json={
            "assignments": [
                {
                    "teacher_id": teacher2.json()["id"],
                    "subject_id": subj_t2.json()["id"],
                }
            ],
            "reason": "Assign Class Filter B",
        },
    )
    assert assign.status_code == 200, assign.text

    me = (await client.get("/v1/me", headers=t_headers)).json()
    cls_t1_id = me["classes"][0]["class_id"]

    # GET /v1/classes?term= filters by term cleanly
    c_t2 = await client.get("/v1/classes?term=2026-T2", headers=a_headers)
    assert c_t2.status_code == 200
    assert [c["id"] for c in c_t2.json()["items"]] == [cls_t2_id]

    c_t1_teacher = await client.get("/v1/classes?term=2026-T1", headers=t_headers)
    assert c_t1_teacher.status_code == 200
    assert [c["id"] for c in c_t1_teacher.json()["items"]] == [cls_t1_id]

    # GET /v1/subjects?class_id=&term= filters subjects and denies unassigned class_id
    s_t2 = await client.get(f"/v1/subjects?class_id={cls_t2_id}&term=2026-T2", headers=a_headers)
    assert s_t2.status_code == 200
    assert [s["code"] for s in s_t2.json()["items"]] == ["CHEM2"]
    assert (
        await client.get(f"/v1/subjects?class_id={cls_t2_id}", headers=t_headers)
    ).status_code == 403

    # GET /v1/students?class_id=&term= filters students and denies unassigned class_id
    st_t1 = await client.get(f"/v1/students?class_id={cls_t1_id}&term=2026-T1", headers=t_headers)
    assert st_t1.status_code == 200
    assert len(st_t1.json()["items"]) == 3
    st_empty = await client.get(f"/v1/students?class_id={cls_t1_id}&term=2026-T2", headers=t_headers)
    assert st_empty.status_code == 200
    assert st_empty.json()["items"] == []
    assert (
        await client.get(f"/v1/students?class_id={cls_t2_id}", headers=t_headers)
    ).status_code == 403

    # CSV preview catches student already actively enrolled even with a brand-new roll_number
    dup_student_csv = (
        "roll_number,display_name,school_record_id\n"
        "888,Student 101 Dup,DEMO-101\n"
        "889,Brand New Student,DEMO-889\n"
    )
    prev = await client.post(
        f"/v1/classes/{cls_t1_id}/imports",
        headers=t_headers,
        json={"mode": "preview", "csv_text": dup_student_csv},
    )
    assert prev.status_code == 200, prev.text
    assert prev.json()["error_count"] == 1
    assert prev.json()["valid_count"] == 1
    assert prev.json()["rows"][0]["action"] == "ERROR"
    assert "active enrolment" in prev.json()["rows"][0]["error"].lower()
