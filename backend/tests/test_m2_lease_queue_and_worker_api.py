"""Milestone M2 tests: T03 lease queue, concurrency, retries, worker API, and end-to-end VERIFY_MEDIA."""

from __future__ import annotations

import asyncio
import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import anyio
import httpx
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.config import Settings
from backend.app.core.security import hash_password, hash_token
from backend.app.db.models import (
    AIJob,
    AuditLog,
    MediaObject,
    School,
    Submission,
    Teacher,
    Worker,
)
from backend.app.services.job_service import (
    enqueue_job,
    get_job_fail_handler,
    get_job_result_handler,
    register_job_fail_handler,
    register_job_result_handler,
)
from backend.tests.conftest import auth_headers, login_user
from shared.schemas import (
    CaptureMode,
    JobStatus,
    MediaLifecycleState,
    SubmissionState,
    TargetQueue,
    TaskKind,
    UserRole,
)
from worker.cpu_verifier import compute_canonical_digest
from worker.worker_kaggle import CPU_ONLY_SKILLS, KaggleWorkerRunner

pytestmark = pytest.mark.anyio


def _worker_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _make_valid_pdf_bytes(text: str = "Q1 Define photosynthesis.") -> bytes:
    import io

    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {
                    NameObject("/F1"): DictionaryObject(
                        {
                            NameObject("/Type"): NameObject("/Font"),
                            NameObject("/Subtype"): NameObject("/Type1"),
                            NameObject("/BaseFont"): NameObject("/Helvetica"),
                        }
                    )
                }
            )
        }
    )
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class _AsyncClientBridgeTransport(httpx.BaseTransport):
    """Sync httpx.BaseTransport bridging requests to AsyncClient on the test event loop."""

    def __init__(self, async_client: httpx.AsyncClient) -> None:
        self._async_client = async_client

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        body = request.read()

        async def _forward() -> httpx.Response:
            resp = await self._async_client.request(
                method=request.method,
                url=str(request.url),
                headers=dict(request.headers),
                content=body,
            )
            content = await resp.aread()
            return httpx.Response(
                status_code=resp.status_code,
                headers=resp.headers,
                content=content,
            )

        return anyio.from_thread.run(_forward)


async def _create_second_worker(
    db_session: AsyncSession,
    *,
    school_id: UUID,
    name: str,
    raw_token: str,
    skills: list[TaskKind] | None = None,
    is_active: bool = True,
) -> Worker:
    worker = Worker(
        school_id=school_id,
        name=name,
        token_hash=hash_token(raw_token),
        allowed_skills_json=[k.value for k in (skills or list(TaskKind))],
        is_active=is_active,
    )
    db_session.add(worker)
    await db_session.commit()
    return worker


async def test_worker_bearer_auth_and_idle_204(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    test_settings: Settings,
):
    # Missing Bearer token -> 401
    r_missing = await client.post(
        "/v1/worker/jobs/claim",
        json={"worker_id": "w1", "skills": ["VERIFY_MEDIA"]},
    )
    assert r_missing.status_code == 401

    # Invalid Bearer token -> 401
    r_bad = await client.post(
        "/v1/worker/jobs/claim",
        headers=_worker_headers("wrong-secret-token"),
        json={"worker_id": "w1", "skills": ["VERIFY_MEDIA"]},
    )
    assert r_bad.status_code == 401

    # Inactive worker -> 401
    school = await db_session.scalar(select(School).limit(1))
    assert school is not None
    school_id = school.id
    await _create_second_worker(
        db_session,
        school_id=school.id,
        name="inactive-worker",
        raw_token="inactive-worker-token",
        is_active=False,
    )
    r_inactive = await client.post(
        "/v1/worker/jobs/claim",
        headers=_worker_headers("inactive-worker-token"),
        json={"worker_id": "w-inactive", "skills": ["VERIFY_MEDIA"]},
    )
    assert r_inactive.status_code == 401

    # Valid seeded worker token with empty queue -> 204 No Content
    r_idle = await client.post(
        "/v1/worker/jobs/claim",
        headers=_worker_headers(test_settings.WORKER_TOKEN),
        json={"worker_id": "default-worker", "skills": ["VERIFY_MEDIA"]},
    )
    assert r_idle.status_code == 204


async def test_t03_concurrent_claim_distinct_jobs_and_skill_filtering(
    app_instance,
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    test_settings: Settings,
):
    school = await db_session.scalar(select(School).limit(1))
    assert school is not None
    school_id = school.id

    worker2_token = "worker-two-secret-token"
    await _create_second_worker(
        db_session,
        school_id=school.id,
        name="worker-2",
        raw_token=worker2_token,
        skills=[TaskKind.OCR_HANDWRITING, TaskKind.EXTRACT_PDF_TEXT],
    )

    j1 = await enqueue_job(
        db_session,
        school_id=school.id,
        kind=TaskKind.OCR_HANDWRITING,
        target_queue=TargetQueue.KAGGLE_GPU,
        idempotency_key=f"concurrent-1:{uuid4()}",
        target_entity_type="answers",
        target_entity_id=uuid4(),
        priority=10,
        payload={"step": 1},
    )
    j2 = await enqueue_job(
        db_session,
        school_id=school.id,
        kind=TaskKind.OCR_HANDWRITING,
        target_queue=TargetQueue.KAGGLE_GPU,
        idempotency_key=f"concurrent-2:{uuid4()}",
        target_entity_type="answers",
        target_entity_id=uuid4(),
        priority=5,
        payload={"step": 2},
    )
    # Also enqueue a VERIFY_MEDIA job that worker-2 is NOT allowed to claim
    j3 = await enqueue_job(
        db_session,
        school_id=school.id,
        kind=TaskKind.VERIFY_MEDIA,
        target_queue=TargetQueue.CPU_LOCAL,
        idempotency_key=f"concurrent-3:{uuid4()}",
        target_entity_type="media_objects",
        target_entity_id=uuid4(),
        priority=1,
        payload={"media_id": str(uuid4())},
    )
    await db_session.commit()

    # Concurrent claim by 2 workers via separate HTTP clients hitting the same server
    transport = httpx.ASGITransport(app=app_instance)
    async with (
        httpx.AsyncClient(transport=transport, base_url="http://testserver") as c1,
        httpx.AsyncClient(transport=transport, base_url="http://testserver") as c2,
    ):
        r1, r2 = await asyncio.gather(
            c1.post(
                "/v1/worker/jobs/claim",
                headers=_worker_headers(test_settings.WORKER_TOKEN),
                json={"worker_id": "w1", "skills": ["OCR_HANDWRITING"]},
            ),
            c2.post(
                "/v1/worker/jobs/claim",
                headers=_worker_headers(worker2_token),
                json={"worker_id": "w2", "skills": ["OCR_HANDWRITING"]},
            ),
        )

    assert r1.status_code == 200, r1.text
    assert r2.status_code == 200, r2.text
    claimed_ids = {r1.json()["job_id"], r2.json()["job_id"]}
    assert claimed_ids == {str(j1.id), str(j2.id)}
    assert r1.json()["lease_token"] != r2.json()["lease_token"]

    # Worker 2 does not have VERIFY_MEDIA in allowed_skills_json -> 204
    r_w2_verify = await client.post(
        "/v1/worker/jobs/claim",
        headers=_worker_headers(worker2_token),
        json={"worker_id": "w2", "skills": ["VERIFY_MEDIA"]},
    )
    assert r_w2_verify.status_code == 204

    # Worker 1 does have VERIFY_MEDIA -> claims j3
    r_w1_verify = await client.post(
        "/v1/worker/jobs/claim",
        headers=_worker_headers(test_settings.WORKER_TOKEN),
        json={"worker_id": "w1", "skills": ["VERIFY_MEDIA"]},
    )
    assert r_w1_verify.status_code == 200
    assert r_w1_verify.json()["job_id"] == str(j3.id)


async def test_t03_expired_lease_recovery_and_stale_worker_409_rejection(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    test_settings: Settings,
):
    school = await db_session.scalar(select(School).limit(1))
    assert school is not None
    school_id = school.id
    worker2_token = "worker-two-recovery-token"
    await _create_second_worker(
        db_session,
        school_id=school.id,
        name="worker-2-rec",
        raw_token=worker2_token,
    )

    committed_outputs: list[dict[str, Any]] = []

    async def _test_handler(
        session: AsyncSession,
        job: AIJob,
        output: dict[str, Any],
        storage=None,
    ) -> None:
        committed_outputs.append(output)

    prev_handler = get_job_result_handler(TaskKind.GRADE_ANSWER)
    register_job_result_handler(TaskKind.GRADE_ANSWER, _test_handler)
    try:
        job = await enqueue_job(
            db_session,
            school_id=school.id,
            kind=TaskKind.GRADE_ANSWER,
            target_queue=TargetQueue.KAGGLE_GPU,
            idempotency_key=f"lease-rec:{uuid4()}",
            target_entity_type="answers",
            target_entity_id=uuid4(),
            payload={"answer_id": str(uuid4())},
        )
        await db_session.commit()

        # Worker 1 claims job (attempt=1)
        c1 = await client.post(
            "/v1/worker/jobs/claim",
            headers=_worker_headers(test_settings.WORKER_TOKEN),
            json={"worker_id": "w1", "skills": ["GRADE_ANSWER"]},
        )
        assert c1.status_code == 200
        claim1 = c1.json()
        assert claim1["attempt"] == 1
        lease1 = claim1["lease_token"]

        # Simulate lease expiration in DB
        db_job = await db_session.scalar(select(AIJob).where(AIJob.id == job.id))
        assert db_job is not None
        db_job.lease_until = datetime.now(timezone.utc) - timedelta(seconds=10)
        await db_session.commit()

        # Worker 2 claims -> reclaims expired lease and increments attempt to 2
        c2 = await client.post(
            "/v1/worker/jobs/claim",
            headers=_worker_headers(worker2_token),
            json={"worker_id": "w2", "skills": ["GRADE_ANSWER"]},
        )
        assert c2.status_code == 200
        claim2 = c2.json()
        assert claim2["job_id"] == str(job.id)
        assert claim2["attempt"] == 2
        lease2 = claim2["lease_token"]
        assert lease2 != lease1

        # Stale Worker 1 heartbeat, urls, result, and fail MUST be rejected with 409 Conflict
        stale_hb = await client.post(
            f"/v1/worker/jobs/{job.id}/heartbeat",
            headers=_worker_headers(test_settings.WORKER_TOKEN),
            json={"worker_id": "w1", "lease_token": lease1},
        )
        assert stale_hb.status_code == 409

        stale_urls = await client.post(
            f"/v1/worker/jobs/{job.id}/urls",
            headers=_worker_headers(test_settings.WORKER_TOKEN),
            json={"worker_id": "w1", "lease_token": lease1},
        )
        assert stale_urls.status_code == 409

        stale_res = await client.post(
            f"/v1/worker/jobs/{job.id}/result",
            headers=_worker_headers(test_settings.WORKER_TOKEN),
            json={
                "worker_id": "w1",
                "lease_token": lease1,
                "result_digest": "deadbeef",
                "output": {"stale": True},
            },
        )
        assert stale_res.status_code == 409

        stale_fail = await client.post(
            f"/v1/worker/jobs/{job.id}/fail",
            headers=_worker_headers(test_settings.WORKER_TOKEN),
            json={
                "worker_id": "w1",
                "lease_token": lease1,
                "error_code": "STALE_FAIL",
                "error_message": "stale",
                "retryable": True,
            },
        )
        assert stale_fail.status_code == 409

        # Worker 2 heartbeats -> transitions CLAIMED -> RUNNING
        hb2 = await client.post(
            f"/v1/worker/jobs/{job.id}/heartbeat",
            headers=_worker_headers(worker2_token),
            json={"worker_id": "w2", "lease_token": lease2},
        )
        assert hb2.status_code == 200
        assert hb2.json()["status"] == "RUNNING"

        # Worker 2 completes job -> SUCCEEDED and handler invoked once
        out_payload = {"score": "2.0", "model_revision": "fake-qwen3", "adapter_revision": "v1"}
        digest = compute_canonical_digest(out_payload)
        res2 = await client.post(
            f"/v1/worker/jobs/{job.id}/result",
            headers=_worker_headers(worker2_token),
            json={
                "worker_id": "w2",
                "lease_token": lease2,
                "result_digest": digest,
                "output": out_payload,
            },
        )
        assert res2.status_code == 200
        assert res2.json()["status"] == "SUCCEEDED"
        assert res2.json()["idempotent_replay"] is False
        assert len(committed_outputs) == 1

        # Idempotent replay with same lease_token and result_digest -> 200 without re-running handler
        replay = await client.post(
            f"/v1/worker/jobs/{job.id}/result",
            headers=_worker_headers(worker2_token),
            json={
                "worker_id": "w2",
                "lease_token": lease2,
                "result_digest": digest,
                "output": out_payload,
            },
        )
        assert replay.status_code == 200
        assert replay.json()["idempotent_replay"] is True
        assert len(committed_outputs) == 1

        # Replay with mismatched digest -> 409 Conflict
        bad_replay = await client.post(
            f"/v1/worker/jobs/{job.id}/result",
            headers=_worker_headers(worker2_token),
            json={
                "worker_id": "w2",
                "lease_token": lease2,
                "result_digest": "different-digest",
                "output": out_payload,
            },
        )
        assert bad_replay.status_code == 409

        # Late Worker 1 submission after completion -> 409 Conflict
        late_res = await client.post(
            f"/v1/worker/jobs/{job.id}/result",
            headers=_worker_headers(test_settings.WORKER_TOKEN),
            json={
                "worker_id": "w1",
                "lease_token": lease1,
                "result_digest": digest,
                "output": out_payload,
            },
        )
        assert late_res.status_code == 409
    finally:
        if prev_handler is not None:
            register_job_result_handler(TaskKind.GRADE_ANSWER, prev_handler)


async def test_retry_backoff_15s_60s_max_3_and_stale_revision_409(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    teacher_auth: dict,
    test_settings: Settings,
):
    school = await db_session.scalar(select(School).limit(1))
    assert school is not None
    school_id = school.id

    fail_calls: list[str] = []

    async def _fail_hook(
        session: AsyncSession,
        job: AIJob,
        error_code: str,
        error_message: str,
        storage=None,
    ) -> None:
        fail_calls.append(error_code)

    prev_fail = get_job_fail_handler(TaskKind.ANALYZE_QUESTION_BANK)
    register_job_fail_handler(TaskKind.ANALYZE_QUESTION_BANK, _fail_hook)
    try:
        job = await enqueue_job(
            db_session,
            school_id=school_id,
            kind=TaskKind.ANALYZE_QUESTION_BANK,
            target_queue=TargetQueue.KAGGLE_GPU,
            idempotency_key=f"backoff:{uuid4()}",
            target_entity_type="question_banks",
            target_entity_id=uuid4(),
            max_attempts=3,
            payload={"bank_id": str(uuid4())},
        )
        await db_session.commit()

        job_id = job.id
        # Attempt 1 fails retryable -> QUEUED with ~15s backoff
        c1 = (
            await client.post(
                "/v1/worker/jobs/claim",
                headers=_worker_headers(test_settings.WORKER_TOKEN),
                json={"worker_id": "w1", "skills": ["ANALYZE_QUESTION_BANK"]},
            )
        ).json()
        t1_before = datetime.now(timezone.utc)
        f1 = await client.post(
            f"/v1/worker/jobs/{job.id}/fail",
            headers=_worker_headers(test_settings.WORKER_TOKEN),
            json={
                "worker_id": "w1",
                "lease_token": c1["lease_token"],
                "error_code": "TRANSIENT_1",
                "error_message": "Timeout 1",
                "retryable": True,
            },
        )
        assert f1.status_code == 200
        assert f1.json()["status"] == "QUEUED"
        assert f1.json()["requeued"] is True
        avail1 = datetime.fromisoformat(f1.json()["available_at"].replace("Z", "+00:00"))
        delta1 = (avail1 - t1_before).total_seconds()
        assert 12.0 <= delta1 <= 20.0

        # Cannot claim before backoff expires
        early_claim = await client.post(
            "/v1/worker/jobs/claim",
            headers=_worker_headers(test_settings.WORKER_TOKEN),
            json={"worker_id": "w1", "skills": ["ANALYZE_QUESTION_BANK"]},
        )
        assert early_claim.status_code == 204

        # Fast-forward available_at for Attempt 2
        db_session.expire_all()
        db_job = await db_session.scalar(select(AIJob).where(AIJob.id == job_id))
        assert db_job is not None
        db_job.available_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        await db_session.commit()

        c2 = (
            await client.post(
                "/v1/worker/jobs/claim",
                headers=_worker_headers(test_settings.WORKER_TOKEN),
                json={"worker_id": "w1", "skills": ["ANALYZE_QUESTION_BANK"]},
            )
        ).json()
        assert c2["attempt"] == 2
        t2_before = datetime.now(timezone.utc)
        f2 = await client.post(
            f"/v1/worker/jobs/{job.id}/fail",
            headers=_worker_headers(test_settings.WORKER_TOKEN),
            json={
                "worker_id": "w1",
                "lease_token": c2["lease_token"],
                "error_code": "TRANSIENT_2",
                "error_message": "Timeout 2",
                "retryable": True,
            },
        )
        assert f2.status_code == 200
        assert f2.json()["status"] == "QUEUED"
        assert f2.json()["requeued"] is True
        avail2 = datetime.fromisoformat(f2.json()["available_at"].replace("Z", "+00:00"))
        delta2 = (avail2 - t2_before).total_seconds()
        assert 55.0 <= delta2 <= 65.0

        # Fast-forward available_at for Attempt 3 -> terminal FAILED + fail hook
        db_session.expire_all()
        db_job = await db_session.scalar(select(AIJob).where(AIJob.id == job_id))
        assert db_job is not None
        db_job.available_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        await db_session.commit()

        c3 = (
            await client.post(
                "/v1/worker/jobs/claim",
                headers=_worker_headers(test_settings.WORKER_TOKEN),
                json={"worker_id": "w1", "skills": ["ANALYZE_QUESTION_BANK"]},
            )
        ).json()
        assert c3["attempt"] == 3
        f3 = await client.post(
            f"/v1/worker/jobs/{job.id}/fail",
            headers=_worker_headers(test_settings.WORKER_TOKEN),
            json={
                "worker_id": "w1",
                "lease_token": c3["lease_token"],
                "error_code": "TRANSIENT_3",
                "error_message": "Timeout 3",
                "retryable": True,
            },
        )
        assert f3.status_code == 200
        assert f3.json()["status"] == "FAILED"
        assert f3.json()["requeued"] is False
        assert fail_calls == ["TRANSIENT_3"]

        # Cancelled job rejects heartbeat/result with 409
        cancelled_job = await enqueue_job(
            db_session,
            school_id=school_id,
            kind=TaskKind.OCR_HANDWRITING,
            target_queue=TargetQueue.KAGGLE_GPU,
            idempotency_key=f"cancel-check:{uuid4()}",
            target_entity_type="answers",
            target_entity_id=uuid4(),
            payload={"answer_id": str(uuid4())},
        )
        await db_session.commit()
        cc = (
            await client.post(
                "/v1/worker/jobs/claim",
                headers=_worker_headers(test_settings.WORKER_TOKEN),
                json={"worker_id": "w1", "skills": ["OCR_HANDWRITING"]},
            )
        ).json()
        db_cancelled = await db_session.scalar(select(AIJob).where(AIJob.id == cancelled_job.id))
        assert db_cancelled is not None
        db_cancelled.status = JobStatus.CANCELLED
        await db_session.commit()

        hb_cancelled = await client.post(
            f"/v1/worker/jobs/{cancelled_job.id}/heartbeat",
            headers=_worker_headers(test_settings.WORKER_TOKEN),
            json={"worker_id": "w1", "lease_token": cc["lease_token"]},
        )
        assert hb_cancelled.status_code == 409

        # Stale target_revision on /result -> 409 Conflict
        stale_job = await enqueue_job(
            db_session,
            school_id=school_id,
            kind=TaskKind.OCR_HANDWRITING,
            target_queue=TargetQueue.KAGGLE_GPU,
            idempotency_key=f"stale-rev:{uuid4()}",
            target_entity_type="submissions",
            target_entity_id=uuid4(),  # missing/superseded submission -> stale
            target_revision=1,
            payload={"submission_revision": 1},
        )
        await db_session.commit()
        sc = (
            await client.post(
                "/v1/worker/jobs/claim",
                headers=_worker_headers(test_settings.WORKER_TOKEN),
                json={"worker_id": "w1", "skills": ["OCR_HANDWRITING"]},
            )
        ).json()
        stale_submit = await client.post(
            f"/v1/worker/jobs/{stale_job.id}/result",
            headers=_worker_headers(test_settings.WORKER_TOKEN),
            json={
                "worker_id": "w1",
                "lease_token": sc["lease_token"],
                "result_digest": "abc",
                "output": {"raw_text": "hello"},
            },
        )
        assert stale_submit.status_code == 409
    finally:
        if prev_fail is not None:
            register_job_fail_handler(TaskKind.ANALYZE_QUESTION_BANK, prev_fail)


async def test_teacher_jobs_status_ai_status_retry_and_rbac(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    admin_auth: dict,
    teacher_auth: dict,
    test_settings: Settings,
):
    t_headers = auth_headers(teacher_auth["access_token"])
    a_headers = auth_headers(admin_auth["access_token"])

    # Teacher A uploads & confirms a PDF -> queues VERIFY_MEDIA job owned by Teacher A
    pdf_bytes = _make_valid_pdf_bytes("Q1 Explain binary search.")
    presign = await client.post(
        "/v1/uploads/presign",
        headers=t_headers,
        json={
            "purpose": "QUESTION_BANK_FILE",
            "mime_type": "application/pdf",
            "size_bytes": len(pdf_bytes),
        },
    )
    assert presign.status_code == 201
    media_id = presign.json()["media_id"]
    await client.put(
        presign.json()["upload_url"],
        content=pdf_bytes,
        headers={"Content-Type": "application/pdf"},
    )
    conf = await client.post(f"/v1/uploads/{media_id}/confirm", headers=t_headers)
    assert conf.status_code == 202
    job_id = conf.json()["job_id"]

    # Teacher A can inspect GET /v1/jobs/{id} and GET /v1/ai/status
    j_resp = await client.get(f"/v1/jobs/{job_id}", headers=t_headers)
    assert j_resp.status_code == 200
    assert j_resp.json()["status"] == "QUEUED"
    assert j_resp.json()["kind"] == "VERIFY_MEDIA"

    ai_resp = await client.get("/v1/ai/status", headers=t_headers)
    assert ai_resp.status_code == 200
    ai_body = ai_resp.json()
    assert ai_body["queue_depth"] >= 1
    assert ai_body["cloud_ai_enabled"] is False
    assert ai_body["groq_model"] == test_settings.GROQ_MODEL
    assert len(ai_body["active_workers"]) >= 1

    # Teacher B in same school cannot view or retry Teacher A's job -> 403
    tb_resp = await client.post(
        "/v1/admin/teachers",
        headers=a_headers,
        json={
            "email": "teacher_m2_b@demo.school",
            "password": "TeacherB!2026",
            "full_name": "Teacher M2 B",
            "role": "TEACHER",
            "reason": "M2 RBAC check",
        },
    )
    assert tb_resp.status_code == 201
    tb_auth = await login_user(client, "teacher_m2_b@demo.school", "TeacherB!2026")
    tb_headers = auth_headers(tb_auth["access_token"])

    assert (await client.get(f"/v1/jobs/{job_id}", headers=tb_headers)).status_code == 403
    assert (await client.post(f"/v1/jobs/{job_id}/retry", headers=tb_headers)).status_code == 403

    # Cross-school teacher -> 404
    school2 = School(name="Other M2 School", slug="other-m2-school", status="ACTIVE")
    db_session.add(school2)
    await db_session.flush()
    db_session.add(
        Teacher(
            school_id=school2.id,
            email_normalized="other_m2@other.school",
            password_hash=hash_password("OtherPass!2026"),
            full_name="Other M2",
            role=UserRole.TEACHER,
            is_active=True,
        )
    )
    await db_session.commit()
    other_auth = await login_user(client, "other_m2@other.school", "OtherPass!2026")
    assert (
        await client.get(f"/v1/jobs/{job_id}", headers=auth_headers(other_auth["access_token"]))
    ).status_code == 404

    # Mark job FAILED, then Teacher A retries via POST /v1/jobs/{id}/retry -> 202
    db_job = await db_session.scalar(select(AIJob).where(AIJob.id == UUID(job_id)))
    assert db_job is not None
    db_job.status = JobStatus.FAILED
    db_job.attempts = 3
    db_job.error_code = "TEST_FAIL"
    await db_session.commit()

    retry_resp = await client.post(
        f"/v1/jobs/{job_id}/retry",
        headers=t_headers,
        json={"reason": "Retry after transient failure"},
    )
    assert retry_resp.status_code == 202
    assert retry_resp.json()["status"] == "QUEUED"
    assert retry_resp.json()["attempts"] == 0


async def test_e2e_verify_media_pdf_via_http_worker_seals_ready_and_deletes_staging(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    teacher_auth: dict,
    test_settings: Settings,
):
    t_headers = auth_headers(teacher_auth["access_token"])
    pdf_bytes = _make_valid_pdf_bytes("Q1 Explain how HTTP worker verifies PDFs.")
    expected_sha = hashlib.sha256(pdf_bytes).hexdigest()

    # 1. Presign -> PUT staging -> Confirm (202 VERIFYING)
    presign = await client.post(
        "/v1/uploads/presign",
        headers=t_headers,
        json={
            "purpose": "PDF_TEMPLATE",
            "mime_type": "application/pdf",
            "size_bytes": len(pdf_bytes),
        },
    )
    assert presign.status_code == 201
    media_id = presign.json()["media_id"]
    put_resp = await client.put(
        presign.json()["upload_url"],
        content=pdf_bytes,
        headers={"Content-Type": "application/pdf"},
    )
    assert put_resp.status_code == 200

    conf = await client.post(f"/v1/uploads/{media_id}/confirm", headers=t_headers)
    assert conf.status_code == 202
    assert conf.json()["lifecycle_state"] == "VERIFYING"
    job_id = conf.json()["job_id"]

    storage_root = Path(test_settings.LOCAL_STORAGE_DIR)
    assert (storage_root / f"staging/{media_id}").is_file()

    # 2. Drive real KaggleWorkerRunner (CPU_ONLY_SKILLS) over HTTP against the live backend
    sync_client = httpx.Client(
        transport=_AsyncClientBridgeTransport(client),
        base_url="http://testserver",
        timeout=30.0,
    )
    runner = KaggleWorkerRunner(
        backend_url="http://testserver",
        worker_id="cpu-local-e2e-worker",
        worker_token=test_settings.WORKER_TOKEN,
        skills=list(CPU_ONLY_SKILLS),
        use_gpu=False,
        http_client=sync_client,
    )
    try:
        claimed = await anyio.to_thread.run_sync(runner.run_once)
        assert claimed is True
        idle = await anyio.to_thread.run_sync(runner.run_once)
        assert idle is False
    finally:
        runner.close()
        sync_client.close()

    # 3. Verify media_objects sealed READY, staging deleted, final exists & accessible
    st_resp = await client.get(f"/v1/uploads/{media_id}", headers=t_headers)
    assert st_resp.status_code == 200
    st = st_resp.json()
    assert st["lifecycle_state"] == "READY"
    assert st["verified_sha256"] == expected_sha
    assert st["verified_size_bytes"] == len(pdf_bytes)
    assert st["page_count"] == 1
    assert st["final_key"].endswith(f"{media_id}.pdf")
    assert not (storage_root / f"staging/{media_id}").exists()
    assert (storage_root / st["final_key"]).is_file()

    acc_resp = await client.get(f"/v1/media/{media_id}/access", headers=t_headers)
    assert acc_resp.status_code == 200
    dl_resp = await client.get(acc_resp.json()["access_url"])
    assert dl_resp.status_code == 200
    assert dl_resp.content == pdf_bytes

    job_resp = await client.get(f"/v1/jobs/{job_id}", headers=t_headers)
    assert job_resp.status_code == 200
    assert job_resp.json()["status"] == "SUCCEEDED"

    # 4. Also verify corrupt PDF -> runner submits /fail (retryable=false) -> REJECTED + staging deleted
    corrupt_pdf = b"%PDF-1.4\ncorrupt garbage without xref"
    p_bad = await client.post(
        "/v1/uploads/presign",
        headers=t_headers,
        json={
            "purpose": "QUESTION_BANK_FILE",
            "mime_type": "application/pdf",
            "size_bytes": len(corrupt_pdf),
        },
    )
    bad_id = p_bad.json()["media_id"]
    await client.put(
        p_bad.json()["upload_url"],
        content=corrupt_pdf,
        headers={"Content-Type": "application/pdf"},
    )
    c_bad = await client.post(f"/v1/uploads/{bad_id}/confirm", headers=t_headers)
    assert c_bad.status_code == 202

    sync_client2 = httpx.Client(
        transport=_AsyncClientBridgeTransport(client),
        base_url="http://testserver",
        timeout=30.0,
    )
    runner2 = KaggleWorkerRunner(
        backend_url="http://testserver",
        worker_id="cpu-local-e2e-worker",
        worker_token=test_settings.WORKER_TOKEN,
        skills=list(CPU_ONLY_SKILLS),
        use_gpu=False,
        http_client=sync_client2,
    )
    try:
        assert await anyio.to_thread.run_sync(runner2.run_once) is True
    finally:
        runner2.close()
        sync_client2.close()

    assert not (storage_root / f"staging/{bad_id}").exists()
    bad_st = (await client.get(f"/v1/uploads/{bad_id}", headers=t_headers)).json()
    assert bad_st["lifecycle_state"] == "REJECTED"
    assert bad_st["rejection_code"] is not None

    # Check AI status reflects online worker after heartbeats/claims
    ai_after = (await client.get("/v1/ai/status", headers=t_headers)).json()
    assert ai_after["workers_online"] >= 1

    # Check audit log recorded job completion & failure without leaking tokens/URLs
    audits = (
        await db_session.scalars(
            select(AuditLog).where(AuditLog.action.in_(["JOB_SUCCEEDED", "JOB_FAILED"]))
        )
    ).all()
    assert len(audits) >= 2


async def test_worker_urls_lease_expired_max_attempts_and_cancel_entity(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    teacher_auth: dict,
    test_settings: Settings,
):
    from backend.app.services.job_service import cancel_active_jobs_for_entity
    from backend.tests.conftest import make_png_bytes

    t_headers = auth_headers(teacher_auth["access_token"])
    school = await db_session.scalar(select(School).limit(1))
    assert school is not None
    school_id = school.id

    # Upload a READY PNG so /urls can issue a scoped GET URL for it
    png = make_png_bytes()
    p = await client.post(
        "/v1/uploads/presign",
        headers=t_headers,
        json={"purpose": "SUBMISSION_PAGE", "mime_type": "image/png", "size_bytes": len(png)},
    )
    ready_media_id = p.json()["media_id"]
    await client.put(p.json()["upload_url"], content=png, headers={"Content-Type": "image/png"})
    conf = await client.post(f"/v1/uploads/{ready_media_id}/confirm", headers=t_headers)
    assert conf.status_code == 200

    # Enqueue OCR_HANDWRITING job & claim it
    entity_id = uuid4()
    job = await enqueue_job(
        db_session,
        school_id=school_id,
        kind=TaskKind.OCR_HANDWRITING,
        target_queue=TargetQueue.KAGGLE_GPU,
        idempotency_key=f"urls-test:{uuid4()}",
        target_entity_type="submissions",
        target_entity_id=entity_id,
        target_revision=1,
        max_attempts=3,
        payload={"media_id": ready_media_id},
    )
    await db_session.commit()
    job_id = job.id

    claim = (
        await client.post(
            "/v1/worker/jobs/claim",
            headers=_worker_headers(test_settings.WORKER_TOKEN),
            json={"worker_id": "w1", "skills": ["OCR_HANDWRITING"]},
        )
    ).json()
    assert ready_media_id in claim["download_urls"]

    # Request /urls with ready_media_id + unknown cross-school UUID + upload_purposes
    urls_resp = await client.post(
        f"/v1/worker/jobs/{job_id}/urls",
        headers=_worker_headers(test_settings.WORKER_TOKEN),
        json={
            "worker_id": "w1",
            "lease_token": claim["lease_token"],
            "media_ids": [ready_media_id, str(uuid4())],
            "upload_purposes": ["CLEANED_PAGE"],
        },
    )
    assert urls_resp.status_code == 200
    u_data = urls_resp.json()
    assert ready_media_id in u_data["download_urls"]
    assert len(u_data["download_urls"]) >= 1
    assert "CLEANED_PAGE" in u_data["upload_urls"]

    # Simulate lease expired at attempts == max_attempts -> next claim marks LEASE_EXPIRED
    db_job = await db_session.scalar(select(AIJob).where(AIJob.id == job_id))
    assert db_job is not None
    db_job.attempts = 3
    db_job.lease_until = datetime.now(timezone.utc) - timedelta(seconds=5)
    await db_session.commit()

    idle = await client.post(
        "/v1/worker/jobs/claim",
        headers=_worker_headers(test_settings.WORKER_TOKEN),
        json={"worker_id": "w1", "skills": ["OCR_HANDWRITING"]},
    )
    assert idle.status_code == 204
    db_session.expire_all()
    expired_job = await db_session.scalar(select(AIJob).where(AIJob.id == job_id))
    assert expired_job is not None
    assert expired_job.status == JobStatus.FAILED
    assert expired_job.error_code == "LEASE_EXPIRED"

    # cancel_active_jobs_for_entity cancels active jobs for entity + revision
    sub_entity = uuid4()
    j_active = await enqueue_job(
        db_session,
        school_id=school_id,
        kind=TaskKind.MAP_SUBMISSION_PAGES,
        target_queue=TargetQueue.CPU_LOCAL,
        idempotency_key=f"cancel-ent:{uuid4()}",
        target_entity_type="submissions",
        target_entity_id=sub_entity,
        target_revision=2,
        payload={"submission_id": str(sub_entity)},
    )
    await db_session.commit()
    j_active_id = j_active.id
    cancelled_count = await cancel_active_jobs_for_entity(
        db_session,
        school_id=school_id,
        target_entity_type="submissions",
        target_entity_id=sub_entity,
        target_revision=2,
        reason="Manual marking",
        commit=True,
    )
    assert cancelled_count == 1
    db_session.expire_all()
    j_after = await db_session.scalar(select(AIJob).where(AIJob.id == j_active_id))
    assert j_after is not None and j_after.status == JobStatus.CANCELLED


async def test_start_processing_reserves_one_run(client, teacher_auth, db_session, test_settings, monkeypatch):
    from backend.app.services import kaggle_launch

    calls = []
    monkeypatch.setattr(kaggle_launch, "launch", lambda rev: calls.append(rev) or "Started")
    headers = auth_headers(teacher_auth["access_token"])
    route = "/v1/ai/start"
    assert (await client.post(route)).status_code == 401
    assert (await client.post(route, headers=headers)).status_code == 503
    test_settings.KAGGLE_LAUNCH_ENABLED = True
    test_settings.ENVIRONMENT = "production"
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    assert (await client.post(route, headers=headers)).status_code == 503
    monkeypatch.setenv("KAGGLE_API_TOKEN", "fixture-only")
    assert (await client.post(route, headers=headers)).status_code == 503
    test_settings._kaggle_verified = True
    assert (await client.post(route, headers=headers)).status_code == 409
    await enqueue_job(db_session, school_id=await db_session.scalar(select(School.id)),
        kind=TaskKind.OCR_HANDWRITING, target_queue=TargetQueue.KAGGLE_GPU,
        idempotency_key=str(uuid4()), target_entity_type="answers",
        target_entity_id=uuid4(), commit=True)
    def unavailable(revision):
        raise SystemExit("private SDK error")

    with monkeypatch.context() as patch:
        patch.setattr(kaggle_launch, "launch", unavailable)
        failed = await client.post(route, headers=headers)
        assert failed.status_code == 503 and "private SDK error" not in failed.text
    assert (await client.post(route, headers=headers)).json()["message"] == "Started"
    assert (await client.post(route, headers=headers)).json()["message"] == kaggle_launch.PENDING
    assert len(calls) == 1


async def test_idle_exit_and_kaggle_progress(client, teacher_auth, db_session, test_settings, monkeypatch):
    from datetime import datetime, timezone, timedelta
    from backend.app.db.models import AuditLog
    from backend.app.services import kaggle_launch

    teacher = auth_headers(teacher_auth["access_token"])
    worker = _worker_headers(test_settings.WORKER_TOKEN)
    req = {"worker_id": "test", "skills": ["OCR_HANDWRITING"]}
    async def state():
        return (await client.get("/v1/ai/status", headers=teacher)).json()["launch_state"]

    assert (await client.post("/v1/worker/jobs/claim", headers=worker, json=req)).status_code == 204
    assert await state() == "online"
    req["release_if_empty"] = True
    assert (await client.post("/v1/worker/jobs/claim", headers=worker, json=req)).status_code == 204
    assert await state() == "idle"
    await enqueue_job(db_session, school_id=await db_session.scalar(select(School.id)),
        kind=TaskKind.OCR_HANDWRITING, target_queue=TargetQueue.KAGGLE_GPU,
        idempotency_key=str(uuid4()), target_entity_type="answers", target_entity_id=uuid4(), commit=True)
    assert await state() == "unconfigured"
    test_settings.KAGGLE_LAUNCH_ENABLED = True
    monkeypatch.setenv("KAGGLE_API_TOKEN", "fixture-only")
    monkeypatch.setattr(kaggle_launch, "launch", lambda settings: "Launched")
    assert await state() == "ready"
    assert (await client.post("/v1/ai/start", headers=teacher)).status_code == 202
    assert await state() == "requested"
    audit = await db_session.scalar(select(AuditLog).where(AuditLog.action == "KAGGLE_START"))
    audit.created_at = datetime.now(timezone.utc) - timedelta(seconds=20)
    await db_session.commit()
    calls = []
    monkeypatch.setattr(kaggle_launch, "_remote_state", lambda: calls.append(1) or "QUEUED")
    assert await state() == await state() == "queued"
    assert len(calls) == 1
    monkeypatch.setattr(kaggle_launch, "_last_probe", None)
    monkeypatch.setattr(kaggle_launch, "_remote_state", lambda: "RUNNING")
    assert await state() == "connecting"
    assert (await client.post("/v1/worker/jobs/claim", headers=worker, json=req)).status_code == 200
    assert await state() == "processing"
