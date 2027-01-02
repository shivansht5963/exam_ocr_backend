"""Milestone M6 & M7 tests: feature flags OFF/ON, Question Banks workflow, and Handwriting Profiles + consent-gated research exports."""

from __future__ import annotations

import io
import json
from pathlib import Path
from uuid import UUID, uuid4

import anyio
import cv2
import httpx
import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.config import Settings
from backend.app.db.models import (
    AIJob,
    AnswerKey,
    CaptureSheet,
    CharacterSample,
    ExamQuestion,
    HandwritingProfile,
    MediaObject,
    QuestionBank,
    ResearchExport,
    WritingSample,
)
from backend.app.main import create_app
from backend.tests.conftest import auth_headers, login_user, make_png_bytes
from shared.schemas import JobStatus, TaskKind
from worker.grid_slicer import generate_synthetic_186_grid_sheet
from worker.worker_kaggle import KaggleWorkerRunner

pytestmark = pytest.mark.anyio


def _make_digital_pdf_bytes(lines: list[str]) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    ops: list[str] = ["BT", "/F1 12 Tf"]
    y = 740
    for line in lines:
        escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        ops.append(f"1 0 0 1 60 {y} Tm ({escaped}) Tj")
        y -= 20
    ops.append("ET")
    stream = DecodedStreamObject()
    stream.set_data("\n".join(ops).encode("latin-1"))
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
    """Sync httpx.BaseTransport bridging worker runner calls onto the async FastAPI app."""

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


def _drain_worker_once(client: httpx.AsyncClient, worker_token: str) -> int:
    """Run KaggleWorkerRunner synchronously in a worker thread until queue is empty."""
    bridge = _AsyncClientBridgeTransport(client)
    sync_client = httpx.Client(transport=bridge, base_url="http://testserver")
    runner = KaggleWorkerRunner(
        backend_url="http://testserver",
        worker_id="m6-m7-test-worker",
        worker_token=worker_token,
        skills=list(TaskKind),
        allow_fake_engine=True,
        http_client=sync_client,
    )
    processed = 0
    try:
        while runner.run_once():
            processed += 1
    finally:
        runner.close()
    return processed


async def _upload_ready_media(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    *,
    purpose: str,
    mime_type: str,
    content: bytes,
    worker_token: str,
) -> str:
    presign = await client.post(
        "/v1/uploads/presign",
        headers=headers,
        json={
            "purpose": purpose,
            "mime_type": mime_type,
            "size_bytes": len(content),
        },
    )
    assert presign.status_code == 201, presign.text
    media_id = presign.json()["media_id"]
    put_resp = await client.put(
        presign.json()["upload_url"],
        content=content,
        headers={"Content-Type": mime_type},
    )
    assert put_resp.status_code == 200, put_resp.text

    conf = await client.post(f"/v1/uploads/{media_id}/confirm", headers=headers)
    if mime_type == "application/pdf":
        assert conf.status_code == 202, conf.text
        await anyio.to_thread.run_sync(_drain_worker_once, client, worker_token)
        status_resp = await client.get(f"/v1/uploads/{media_id}", headers=headers)
        assert status_resp.status_code == 200
        assert status_resp.json()["lifecycle_state"] == "READY"
    else:
        assert conf.status_code == 200, conf.text
        assert conf.json()["lifecycle_state"] == "READY"
    return media_id


async def _get_teacher_context(client: httpx.AsyncClient, token: str) -> tuple[str, str, list[dict]]:
    headers = auth_headers(token)
    me = await client.get("/v1/me", headers=headers)
    assert me.status_code == 200, me.text
    cls = me.json()["classes"][0]
    students_resp = await client.get(f"/v1/classes/{cls['class_id']}/students", headers=headers)
    assert students_resp.status_code == 200, students_resp.text
    return cls["class_id"], cls["subject_id"], students_resp.json()["items"]


# ---------------------------------------------------------------------------
# 1. Feature Flags OFF (404 FEATURE_DISABLED) while Core PATCH /questions/{id} works
# ---------------------------------------------------------------------------


async def test_feature_flags_off_return_404_while_core_question_patch_works(
    tmp_path: Path,
    test_settings: Settings,
):
    db_file = tmp_path / "flags_off.db"
    storage_dir = tmp_path / "flags_off_storage"
    storage_dir.mkdir(parents=True, exist_ok=True)
    cfg = test_settings.model_copy(
        update={
            "DATABASE_URL": f"sqlite+aiosqlite:///{db_file.as_posix()}",
            "LOCAL_STORAGE_DIR": str(storage_dir),
            "ENABLE_QUESTION_BANKS": False,
            "ENABLE_HANDWRITING_PROFILES": False,
        }
    )
    app = create_app(settings_override=cfg)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            health = await client.get("/v1/health")
            assert health.status_code == 200
            assert health.json()["flags"] == {
                "question_banks": False,
                "handwriting_profiles": False,
                "hf_ocr_configured": False,
                "kaggle_launch_configured": False,
                "kaggle_archive_configured": False,
            }

            teacher = await login_user(client, "teacher@demo.school", cfg.SEED_TEACHER_PASSWORD)
            t_headers = auth_headers(teacher["access_token"])
            class_id, subject_id, students = await _get_teacher_context(
                client, teacher["access_token"]
            )
            student_id = students[0]["student_id"]
            dummy_id = str(uuid4())

            # All M6 Question Bank routes -> 404 FEATURE_DISABLED
            m6_calls = [
                client.post(
                    "/v1/question-banks",
                    headers=t_headers,
                    json={"subject_id": subject_id, "title": "Bank", "media_ids": [dummy_id]},
                ),
                client.post(f"/v1/question-banks/{dummy_id}/analyze", headers=t_headers),
                client.get(f"/v1/question-banks/{dummy_id}", headers=t_headers),
                client.post(f"/v1/question-banks/{dummy_id}/save", headers=t_headers, json={}),
                client.post(
                    f"/v1/exams/{dummy_id}/import-questions",
                    headers=t_headers,
                    json={"question_version_ids": [dummy_id]},
                ),
                client.post(f"/v1/questions/{dummy_id}/generate-key", headers=t_headers),
            ]
            for coro in m6_calls:
                resp = await coro
                assert resp.status_code == 404, resp.text
                assert resp.json()["error_code"] == "FEATURE_DISABLED"

            # All M7 Handwriting Profile routes -> 404 FEATURE_DISABLED
            m7_calls = [
                client.get(f"/v1/students/{student_id}/grid-template", headers=t_headers),
                client.get(f"/v1/students/{student_id}/samples", headers=t_headers),
                client.post(
                    f"/v1/students/{student_id}/capture-sheets",
                    headers=t_headers,
                    json={"sheet_code": "CS-TEST", "media_id": dummy_id},
                ),
                client.post(
                    f"/v1/students/{student_id}/samples",
                    headers=t_headers,
                    json={
                        "capture_sheet_id": dummy_id,
                        "char_label": "A",
                        "char_category": "UPPER",
                        "sample_index": 1,
                    },
                ),
                client.patch(
                    f"/v1/samples/{dummy_id}",
                    headers=t_headers,
                    json={"is_accepted": True},
                ),
                client.post(
                    f"/v1/students/{student_id}/writing-samples",
                    headers=t_headers,
                    json={"prompt_text": "Write a sentence", "media_id": dummy_id},
                ),
                client.patch(
                    f"/v1/writing-samples/{dummy_id}",
                    headers=t_headers,
                    json={"verified_text": "Hello world"},
                ),
                client.get(f"/v1/students/{student_id}/profile", headers=t_headers),
                client.post(
                    "/v1/research/exports",
                    headers=t_headers,
                    json={"student_ids": [student_id]},
                ),
            ]
            for coro in m7_calls:
                resp = await coro
                assert resp.status_code == 404, resp.text
                assert resp.json()["error_code"] == "FEATURE_DISABLED"

            # Core PATCH /questions/{id} MUST still work with ENABLE_QUESTION_BANKS=false
            ex = await client.post(
                "/v1/exams",
                headers=t_headers,
                json={"class_id": class_id, "subject_id": subject_id, "title": "Core Exam", "total_marks": "5.0"},
            )
            assert ex.status_code == 201
            q_add = await client.post(
                f"/v1/exams/{ex.json()['id']}/questions",
                headers=t_headers,
                json={
                    "label": "Q1",
                    "prompt_text": "Original core prompt",
                    "max_marks": "5.0",
                    "mark_step": "0.5",
                },
            )
            assert q_add.status_code == 201
            q_id = q_add.json()["source_question_id"]
            q_patch = await client.patch(
                f"/v1/questions/{q_id}",
                headers=t_headers,
                json={"prompt_text": "Updated core prompt"},
            )
            assert q_patch.status_code == 200
            assert q_patch.json()["prompt_text"] == "Updated core prompt"


# ---------------------------------------------------------------------------
# 2. M6 Full Workflow: Multi-file Bank -> Analyze -> Edit & Save -> Import -> AI Key -> Approve -> Publish
# ---------------------------------------------------------------------------


async def test_m6_question_bank_full_workflow_and_rbac(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    admin_auth: dict,
    teacher_auth: dict,
    test_settings: Settings,
):
    t_headers = auth_headers(teacher_auth["access_token"])
    a_headers = auth_headers(admin_auth["access_token"])
    class_id, subject_id, _ = await _get_teacher_context(client, teacher_auth["access_token"])

    # Create Teacher B without ownership/access
    tb_resp = await client.post(
        "/v1/admin/teachers",
        headers=a_headers,
        json={
            "email": "teacher_b_m6@demo.school",
            "password": "TeacherBM6!2026",
            "full_name": "Teacher B M6",
            "role": "TEACHER",
            "reason": "Test M6 RBAC",
        },
    )
    assert tb_resp.status_code == 201
    tb_login = await login_user(client, "teacher_b_m6@demo.school", "TeacherBM6!2026")
    tb_headers = auth_headers(tb_login["access_token"])

    # Upload 1 digital PDF + 1 scan PNG
    pdf_bytes = _make_digital_pdf_bytes(
        [
            "Q1 Explain binary search algorithm and its time complexity.",
            "Q2 Compare stack and queue data structures with examples.",
        ]
    )
    scan_bytes = make_png_bytes(width=120, height=80)

    pdf_media_id = await _upload_ready_media(
        client,
        t_headers,
        purpose="QUESTION_BANK_FILE",
        mime_type="application/pdf",
        content=pdf_bytes,
        worker_token=test_settings.WORKER_TOKEN,
    )
    scan_media_id = await _upload_ready_media(
        client,
        t_headers,
        purpose="QUESTION_BANK_FILE",
        mime_type="image/png",
        content=scan_bytes,
        worker_token=test_settings.WORKER_TOKEN,
    )

    # Create multi-file question bank
    bank_resp = await client.post(
        "/v1/question-banks",
        headers=t_headers,
        json={
            "subject_id": subject_id,
            "title": "CS101 Past Papers Bank",
            "media_ids": [pdf_media_id, scan_media_id],
        },
    )
    assert bank_resp.status_code == 201, bank_resp.text
    bank_data = bank_resp.json()
    bank_id = bank_data["id"]
    assert bank_data["status"] == "UPLOADED"
    assert len(bank_data["files"]) == 2
    assert bank_data["files"][0]["source_type"] == "DIGITAL_PDF"
    assert bank_data["files"][1]["source_type"] == "SCAN_IMAGE"

    # Teacher B denied access to Teacher A's question bank
    assert (await client.get(f"/v1/question-banks/{bank_id}", headers=tb_headers)).status_code == 403

    # Trigger analysis -> 202 PROCESSING with EXTRACT_PDF_TEXT + OCR_PRINTED_SCAN jobs
    analyze_resp = await client.post(
        f"/v1/question-banks/{bank_id}/analyze",
        headers=t_headers,
        json={"use_cloud_ai": False},
    )
    assert analyze_resp.status_code == 202, analyze_resp.text
    analyze_data = analyze_resp.json()
    assert analyze_data["status"] == "PROCESSING"
    assert len(analyze_data["job_ids"]) == 2

    # Drain worker: EXTRACT_PDF_TEXT + OCR_PRINTED_SCAN -> auto-enqueues ANALYZE_QUESTION_BANK -> populates questions
    processed = await anyio.to_thread.run_sync(
        _drain_worker_once, client, test_settings.WORKER_TOKEN
    )
    assert processed >= 3, f"Expected >= 3 jobs (extract + ocr + analyze), got {processed}"

    # Inspect bank detail -> REVIEW status & extracted questions
    detail_resp = await client.get(f"/v1/question-banks/{bank_id}", headers=t_headers)
    assert detail_resp.status_code == 200, detail_resp.text
    detail = detail_resp.json()
    assert detail["status"] == "REVIEW"
    assert all(f["extraction_status"] == "EXTRACTED" for f in detail["files"])
    assert len(detail["questions"]) >= 2
    assert all(q["is_bank_approved"] is False for q in detail["questions"])

    q1_item = detail["questions"][0]
    q2_item = detail["questions"][1]

    # Teacher edits Q1 & approves/saves bank
    save_resp = await client.post(
        f"/v1/question-banks/{bank_id}/save",
        headers=t_headers,
        json={
            "title": "CS101 Past Papers Bank (Reviewed)",
            "questions": [
                {
                    "question_id": q1_item["question_id"],
                    "label": "Q1",
                    "prompt_text": "Explain binary search on a sorted array and state its Big-O time complexity.",
                    "max_marks": "3.0",
                    "mark_step": "0.5",
                    "topic": "Searching",
                    "difficulty": "MEDIUM",
                    "approve": True,
                },
                {
                    "question_id": q2_item["question_id"],
                    "label": "Q2",
                    "max_marks": "2.0",
                    "mark_step": "0.5",
                    "approve": True,
                },
            ],
        },
    )
    assert save_resp.status_code == 200, save_resp.text
    saved = save_resp.json()
    assert saved["is_saved"] is True
    assert saved["status"] == "SAVED"
    assert saved["saved_question_count"] >= 2

    saved_q1 = saved["questions"][0]
    saved_q2 = saved["questions"][1]
    assert saved_q1["version_num"] == 2
    assert saved_q1["is_bank_approved"] is True
    assert saved_q1["max_marks"] == "3.0"

    # Create a DRAFT exam and import the 2 selected question_version_ids
    exam_resp = await client.post(
        "/v1/exams",
        headers=t_headers,
        json={
            "class_id": class_id,
            "subject_id": subject_id,
            "title": "Imported Bank Quiz",
            "capture_mode": "TEMPLATE_FIRST",
        },
    )
    assert exam_resp.status_code == 201
    exam_id = exam_resp.json()["id"]

    import_resp = await client.post(
        f"/v1/exams/{exam_id}/import-questions",
        headers=t_headers,
        json={
            "question_version_ids": [
                saved_q1["question_version_id"],
                saved_q2["question_version_id"],
            ]
        },
    )
    assert import_resp.status_code == 201, import_resp.text
    imp_data = import_resp.json()
    assert imp_data["imported_count"] == 2
    assert imp_data["exam_total_marks"] == "5.0"
    assert imp_data["questions"][0]["source_question_id"] == saved_q1["question_id"]
    assert imp_data["questions"][0]["source_question_version_id"] == saved_q1["question_version_id"]

    # AI-generate answer keys for both questions (queued to worker -> AI_DRAFT unapproved)
    created_key_ids: list[str] = []
    for q_item in (saved_q1, saved_q2):
        gk_resp = await client.post(
            f"/v1/questions/{q_item['question_id']}/generate-key",
            headers=t_headers,
            json={"use_cloud_ai": False},
        )
        assert gk_resp.status_code == 202, gk_resp.text
        assert gk_resp.json()["status"] == "QUEUED"

    ran = await anyio.to_thread.run_sync(_drain_worker_once, client, test_settings.WORKER_TOKEN)
    assert ran == 2

    # Confirm AI_DRAFT keys exist and are unapproved until teacher explicitly approves
    for q_item in (saved_q1, saved_q2):
        ak = await db_session.scalar(
            select(AnswerKey).where(
                AnswerKey.question_version_id == UUID(q_item["question_version_id"])
            )
        )
        assert ak is not None
        assert ak.source.value == "AI_DRAFT"
        assert ak.is_approved is False
        created_key_ids.append(str(ak.id))

    # Cannot publish exam while AI_DRAFT keys are unapproved
    pub_unapproved = await client.post(f"/v1/exams/{exam_id}/publish", headers=t_headers)
    assert pub_unapproved.status_code == 422
    assert pub_unapproved.json()["error_code"] == "UNAPPROVED_ANSWER_KEY"

    # Teacher approves both keys -> publish succeeds!
    for kid in created_key_ids:
        app_resp = await client.post(f"/v1/answer-keys/{kid}/approve", headers=t_headers)
        assert app_resp.status_code == 200, app_resp.text
        assert app_resp.json()["is_approved"] is True

    pub_ok = await client.post(f"/v1/exams/{exam_id}/publish", headers=t_headers)
    assert pub_ok.status_code == 200, pub_ok.text
    assert pub_ok.json()["exam"]["state"] == "PUBLISHED"


# ---------------------------------------------------------------------------
# 3. M7 Full Workflow: 186-Box Grid PDF -> Slicing -> Samples -> Writing Sample -> Profile -> Consent-Gated Export
# ---------------------------------------------------------------------------


async def test_m7_handwriting_profiles_grid_slicer_confusions_and_consent_export(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    admin_auth: dict,
    teacher_auth: dict,
    test_settings: Settings,
):
    t_headers = auth_headers(teacher_auth["access_token"])
    a_headers = auth_headers(admin_auth["access_token"])
    _, _, students = await _get_teacher_context(client, teacher_auth["access_token"])
    student_id = students[0]["student_id"]

    # Teacher B without class assignment is denied M7 endpoints
    tb_resp = await client.post(
        "/v1/admin/teachers",
        headers=a_headers,
        json={
            "email": "teacher_b_m7@demo.school",
            "password": "TeacherBM7!2026",
            "full_name": "Teacher B M7",
            "role": "TEACHER",
            "reason": "Test M7 RBAC",
        },
    )
    assert tb_resp.status_code == 201
    tb_login = await login_user(client, "teacher_b_m7@demo.school", "TeacherBM7!2026")
    tb_headers = auth_headers(tb_login["access_token"])
    assert (
        await client.get(f"/v1/students/{student_id}/grid-template", headers=tb_headers)
    ).status_code == 403

    # 1. Generate 186-box calibration grid PDF -> 4 corner fiducials, opaque sheet_code, ZERO PII
    pdf_resp = await client.get(f"/v1/students/{student_id}/grid-template", headers=t_headers)
    assert pdf_resp.status_code == 200, pdf_resp.text
    assert pdf_resp.headers["content-type"] == "application/pdf"
    sheet_code = pdf_resp.headers["X-Sheet-Code"]
    capture_sheet_id = UUID(pdf_resp.headers["X-Capture-Sheet-Id"])
    assert sheet_code.startswith("CS-")

    reader = PdfReader(io.BytesIO(pdf_resp.content))
    assert len(reader.pages) == 1
    page_text = reader.pages[0].extract_text() or ""
    assert sheet_code in page_text
    assert "grid-v1" in page_text
    for forbidden_pii in ("Student 101", "DEMO-101"):
        assert forbidden_pii not in page_text
    stream_data = reader.pages[0].get_contents().get_data().decode("latin-1", errors="ignore")
    assert stream_data.count("22 22 re") >= 4

    # 2. Generate synthetic photographed 186-box sheet via worker.grid_slicer
    filled_keys = {
        f"{cat}_{ch}_{idx}"
        for cat, chars in (
            ("UPPER", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
            ("LOWER", "abcdefghijklmnopqrstuvwxyz"),
            ("DIGIT", "0123456789"),
        )
        for ch in chars
        for idx in (1, 2, 3)
        if not (cat == "UPPER" and ch == "A" and idx == 1)
    }
    synthetic_bgr = generate_synthetic_186_grid_sheet(
        filled_keys=filled_keys,
        blurry_keys={"LOWER_b_2"},
        merged_keys={"DIGIT_5_3"},
        perspective_shift=(0.02, 0.015),
    )
    ok_enc, png_buf = cv2.imencode(".png", synthetic_bgr)
    assert ok_enc
    sheet_png_bytes = png_buf.tobytes()

    sheet_media_id = await _upload_ready_media(
        client,
        t_headers,
        purpose="CAPTURE_SHEET",
        mime_type="image/png",
        content=sheet_png_bytes,
        worker_token=test_settings.WORKER_TOKEN,
    )

    # 3. Attach capture sheet -> 202 SLICE_CAPTURE_GRID queued
    attach_resp = await client.post(
        f"/v1/students/{student_id}/capture-sheets",
        headers=t_headers,
        json={"sheet_code": sheet_code, "media_id": sheet_media_id},
    )
    assert attach_resp.status_code == 202, attach_resp.text
    assert attach_resp.json()["status"] == "UPLOADED"
    assert attach_resp.json()["job_id"] is not None

    # 4. Run CpuLocalWorker to execute SLICE_CAPTURE_GRID -> 186 CharacterSample rows created
    processed = await anyio.to_thread.run_sync(
        _drain_worker_once, client, test_settings.WORKER_TOKEN
    )
    assert processed == 1

    db_session.expire_all()
    sheet_row = await db_session.scalar(
        select(CaptureSheet).where(CaptureSheet.id == capture_sheet_id)
    )
    assert sheet_row is not None
    assert sheet_row.status == "SLICED"

    sample_rows = list(
        (
            await db_session.scalars(
                select(CharacterSample).where(
                    CharacterSample.capture_sheet_id == capture_sheet_id
                )
            )
        ).all()
    )
    assert len(sample_rows) == 186
    samples_api = await client.get(
        f"/v1/students/{student_id}/samples?capture_sheet_id={capture_sheet_id}",
        headers=t_headers,
    )
    assert samples_api.status_code == 200, samples_api.text
    assert len(samples_api.json()) == 186
    by_key = {f"{s.char_category}_{s.char_label}_{s.sample_index}": s for s in sample_rows}
    assert "EMPTY" in (by_key["UPPER_A_1"].flags_json or [])
    assert by_key["UPPER_A_1"].quality_score == 0.0
    assert "BLURRY" in (by_key["LOWER_b_2"].flags_json or [])
    assert "MERGED" in (by_key["DIGIT_5_3"].flags_json or [])

    # 5. Teacher patches individual character samples (reject empty/blurry, accept clean)
    reject_resp = await client.patch(
        f"/v1/samples/{by_key['UPPER_A_1'].id}",
        headers=t_headers,
        json={"is_accepted": False, "rejection_reason": "Box left blank by student"},
    )
    assert reject_resp.status_code == 200, reject_resp.text
    assert reject_resp.json()["is_accepted"] is False
    assert reject_resp.json()["rejection_reason"] == "Box left blank by student"

    accept_resp = await client.patch(
        f"/v1/samples/{by_key['UPPER_C_1'].id}",
        headers=t_headers,
        json={"is_accepted": True},
    )
    assert accept_resp.status_code == 200, accept_resp.text
    assert accept_resp.json()["is_accepted"] is True

    # 6. Writing sample upload -> OCR_WRITING_SAMPLE -> teacher verify & confusion-pair mining
    ws_media_id = await _upload_ready_media(
        client,
        t_headers,
        purpose="WRITING_SAMPLE",
        mime_type="image/png",
        content=make_png_bytes(width=300, height=120),
        worker_token=test_settings.WORKER_TOKEN,
    )
    ws_resp = await client.post(
        f"/v1/students/{student_id}/writing-samples",
        headers=t_headers,
        json={
            "prompt_text": "Copy the calibration paragraph carefully.",
            "media_id": ws_media_id,
        },
    )
    assert ws_resp.status_code == 202, ws_resp.text
    ws_id = ws_resp.json()["id"]
    ws_job_id = UUID(ws_resp.json()["job_id"])

    # Inject deterministic fake_ocr_text with realistic digraph/char errors ("rn" vs "m", "e" vs "c")
    db_ws_job = await db_session.scalar(select(AIJob).where(AIJob.id == ws_job_id))
    assert db_ws_job is not None
    db_ws_job.payload_json = {
        **dict(db_ws_job.payload_json or {}),
        "fake_ocr_text": "The rnodel cat sat\non the rnat.",
    }
    await db_session.commit()

    ws_ran = await anyio.to_thread.run_sync(
        _drain_worker_once, client, test_settings.WORKER_TOKEN
    )
    assert ws_ran == 1

    verify_resp = await client.patch(
        f"/v1/writing-samples/{ws_id}",
        headers=t_headers,
        json={"verified_text": "The model cat sat\non the mat."},
    )
    assert verify_resp.status_code == 200, verify_resp.text
    verified = verify_resp.json()
    assert verified["is_verified"] is True
    assert verified["word_count"] == 7
    assert verified["line_count"] == 2
    assert verified["cer"] > 0.0
    assert any(
        p["ocr"] == "rn" and p["actual"] == "m" for p in verified["confusion_pairs"]
    ), verified["confusion_pairs"]

    # 7. Get student handwriting profile -> coverage, confusions, writing_style_summary, mean_ocr_cer
    prof_resp = await client.get(f"/v1/students/{student_id}/profile", headers=t_headers)
    assert prof_resp.status_code == 200, prof_resp.text
    prof = prof_resp.json()
    assert prof["character_sample_count"] == 186
    assert prof["accepted_character_count"] == 1
    assert prof["writing_sample_count"] == 1
    assert prof["verified_writing_sample_count"] == 1
    assert prof["mean_ocr_cer"] == verified["cer"]
    assert prof["label_coverage"]["covered_unique_labels"] == 62
    assert any(c["ocr"] == "rn" and c["actual"] == "m" for c in prof["common_confusions"])
    assert prof["writing_style_summary"]

    # 8. Research Export consent gate:
    # 8a. Missing RESEARCH_EXPORT consent -> 403 RESEARCH_CONSENT_REQUIRED
    no_consent_export = await client.post(
        "/v1/research/exports",
        headers=t_headers,
        json={"student_ids": [student_id], "dataset_version": "v1.0"},
    )
    assert no_consent_export.status_code == 403, no_consent_export.text
    assert no_consent_export.json()["error_code"] == "RESEARCH_CONSENT_REQUIRED"

    # 8b. Grant RESEARCH_EXPORT consent -> export succeeds (201) with zero PII in bundle
    consent_resp = await client.post(
        f"/v1/students/{student_id}/consents",
        headers=t_headers,
        json={
            "purpose": "RESEARCH_EXPORT",
            "policy_revision": "2026.1",
            "evidence_ref": "signed-parent-form-101",
        },
    )
    assert consent_resp.status_code == 201, consent_resp.text
    consent_id = consent_resp.json()["id"]

    ok_export = await client.post(
        "/v1/research/exports",
        headers=t_headers,
        json={"student_ids": [student_id], "dataset_version": "v1.0"},
    )
    assert ok_export.status_code == 201, ok_export.text
    exp_data = ok_export.json()
    assert exp_data["record_count"] >= 180
    assert exp_data["writer_splits"]["strategy"] == "writer_grouped"
    assert len(exp_data["consent_lineage"]) == 1
    assert exp_data["consent_lineage"][0]["consent_id"] == consent_id

    # Fetch stored export bundle via presigned download_url and verify ZERO PII
    dl_resp = await client.get(exp_data["download_url"])
    assert dl_resp.status_code == 200, dl_resp.text
    bundle_raw = dl_resp.text
    for forbidden_pii in ("Student 101", "DEMO-101", "Demo Public School", '"101"'):
        assert forbidden_pii not in bundle_raw
    bundle_json = json.loads(bundle_raw)
    assert len(bundle_json["records"]) == exp_data["record_count"]

    # 8c. Withdraw RESEARCH_EXPORT consent -> export MUST fail 403!
    wd_resp = await client.post(
        f"/v1/consents/{consent_id}/withdraw",
        headers=t_headers,
        json={"reason": "Parent withdrew research consent"},
    )
    assert wd_resp.status_code == 200, wd_resp.text

    after_withdraw = await client.post(
        "/v1/research/exports",
        headers=t_headers,
        json={"student_ids": [student_id], "dataset_version": "v1.1"},
    )
    assert after_withdraw.status_code == 403, after_withdraw.text
    assert after_withdraw.json()["error_code"] == "RESEARCH_CONSENT_REQUIRED"

    # 9. Manual character sample creation & relabeling via POST /students/{id}/samples + PATCH /samples/{id}
    manual_sample = await client.post(
        f"/v1/students/{student_id}/samples",
        headers=t_headers,
        json={
            "capture_sheet_id": str(capture_sheet_id),
            "char_label": "Z",
            "char_category": "UPPER",
            "sample_index": 1,
        },
    )
    # Already exists from 186-box slice -> 409 conflict
    assert manual_sample.status_code == 409

    # Relabel a sample from DIGIT 5 to LOWER s -> char_category updates automatically
    relabel_resp = await client.patch(
        f"/v1/samples/{by_key['DIGIT_5_3'].id}",
        headers=t_headers,
        json={"char_label": "s", "is_accepted": True},
    )
    assert relabel_resp.status_code == 200, relabel_resp.text
    assert relabel_resp.json()["char_label"] == "s"
    assert relabel_resp.json()["char_category"] == "LOWER"
    assert relabel_resp.json()["sample_index"] == 4
    assert relabel_resp.json()["is_accepted"] is True

    # Explicit sample_index collision in PATCH still returns 409
    explicit_conflict = await client.patch(
        f"/v1/samples/{by_key['DIGIT_5_2'].id}",
        headers=t_headers,
        json={"char_label": "s", "sample_index": 1},
    )
    assert explicit_conflict.status_code == 409


# ---------------------------------------------------------------------------
# 4. Cloud AI (GroqClient) Integration & Fallback Paths for M6 & M7
# ---------------------------------------------------------------------------


async def test_m6_m7_cloud_groq_integration_and_429_fallback(
    tmp_path: Path,
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
):
    db_file = tmp_path / "groq_m6_m7.db"
    storage_dir = tmp_path / "groq_m6_m7_storage"
    storage_dir.mkdir(parents=True, exist_ok=True)
    cfg = test_settings.model_copy(
        update={
            "DATABASE_URL": f"sqlite+aiosqlite:///{db_file.as_posix()}",
            "LOCAL_STORAGE_DIR": str(storage_dir),
            "CLOUD_AI_ENABLED": True,
            "GROQ_API_KEY": "gsk_test_dummy_key",
            "ENABLE_QUESTION_BANKS": True,
            "ENABLE_HANDWRITING_PROFILES": True,
        }
    )

    groq_calls: list[dict] = []
    force_429 = False

    orig_post = httpx.AsyncClient.post

    async def _fake_httpx_post(self, url, *, headers=None, json=None, **kwargs):
        if "api.groq.com" not in str(url):
            return await orig_post(self, url, headers=headers, json=json, **kwargs)
        groq_calls.append({"url": str(url), "payload": json})
        if force_429:
            return httpx.Response(429, json={"error": {"message": "rate_limited"}})

        user_content = json["messages"][1]["content"]
        if "extracted" in user_content or "pages" in user_content:
            content = {
                "summary": {"question_count": 1, "topics": ["Algorithms"]},
                "questions": [
                    {
                        "label": "Q1",
                        "prompt_text": "Explain quicksort partitioning.",
                        "question_type": "SHORT_ANSWER",
                        "topic": "Sorting",
                        "difficulty": "MEDIUM",
                        "bloom_level": "UNDERSTAND",
                        "max_marks": "4.0",
                        "mark_step": "0.5",
                        "source_page_ref": "page:1",
                    }
                ],
                "duplicate_warnings": [],
            }
        elif "question_label" in user_content:
            content = {
                "reference_text": "Quicksort selects a pivot and partitions elements into <= pivot and > pivot.",
                "criteria": [
                    {"id": "c1", "description": "Selects pivot", "max_marks": "2.0", "alternatives": []},
                    {"id": "c2", "description": "Partitions around pivot", "max_marks": "2.0", "alternatives": []},
                ],
                "warnings": [],
            }
        else:
            content = {
                "summary": "Groq-generated anonymized handwriting style summary: consistent spacing with minor rn/m confusion."
            }
        import json as _json

        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": _json.dumps(content)}}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_httpx_post)

    app = create_app(settings_override=cfg)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            teacher = await login_user(client, "teacher@demo.school", cfg.SEED_TEACHER_PASSWORD)
            t_headers = auth_headers(teacher["access_token"])
            _, subject_id, students = await _get_teacher_context(client, teacher["access_token"])
            student_id = students[0]["student_id"]

            # Upload PDF & analyze bank -> Groq analyze_question_bank creates REVIEW questions
            pdf_bytes = _make_digital_pdf_bytes(["Q1 Explain quicksort partitioning."])
            pdf_media_id = await _upload_ready_media(
                client,
                t_headers,
                purpose="QUESTION_BANK_FILE",
                mime_type="application/pdf",
                content=pdf_bytes,
                worker_token=cfg.WORKER_TOKEN,
            )
            bank = (
                await client.post(
                    "/v1/question-banks",
                    headers=t_headers,
                    json={
                        "subject_id": subject_id,
                        "title": "Groq Bank",
                        "media_ids": [pdf_media_id],
                    },
                )
            ).json()

            an_resp = await client.post(
                f"/v1/question-banks/{bank['id']}/analyze",
                headers=t_headers,
                json={"use_cloud_ai": True},
            )
            assert an_resp.status_code == 202
            # Only 1 job (EXTRACT_PDF_TEXT) needed because handler uses Groq inline instead of ANALYZE_QUESTION_BANK!
            ran = await anyio.to_thread.run_sync(_drain_worker_once, client, cfg.WORKER_TOKEN)
            assert ran == 1

            detail = (await client.get(f"/v1/question-banks/{bank['id']}", headers=t_headers)).json()
            assert detail["status"] == "REVIEW"
            assert len(detail["questions"]) == 1
            q_id = detail["questions"][0]["question_id"]

            # Inline Groq generate-key -> 201 CREATED with is_approved=False
            gk_ok = await client.post(
                f"/v1/questions/{q_id}/generate-key",
                headers=t_headers,
                json={"use_cloud_ai": True},
            )
            assert gk_ok.status_code == 201, gk_ok.text
            assert gk_ok.json()["status"] == "CREATED"
            assert gk_ok.json()["answer_key"]["source"] == "AI_DRAFT"
            assert gk_ok.json()["answer_key"]["is_approved"] is False

            # Groq 429 fallback -> queues GENERATE_ANSWER_KEY (202 QUEUED)
            force_429 = True
            gk_fb = await client.post(
                f"/v1/questions/{q_id}/generate-key",
                headers=t_headers,
                json={"use_cloud_ai": True},
            )
            assert gk_fb.status_code == 202, gk_fb.text
            assert gk_fb.json()["status"] == "QUEUED"
            assert gk_fb.json()["job_id"] is not None

            # M7 Groq summarize_writing_profile path (zero PII in outbound prompt)
            force_429 = False
            ws_media_id = await _upload_ready_media(
                client,
                t_headers,
                purpose="WRITING_SAMPLE",
                mime_type="image/png",
                content=make_png_bytes(),
                worker_token=cfg.WORKER_TOKEN,
            )
            ws = (
                await client.post(
                    f"/v1/students/{student_id}/writing-samples",
                    headers=t_headers,
                    json={"prompt_text": "Write freely.", "media_id": ws_media_id},
                )
            ).json()
            await anyio.to_thread.run_sync(_drain_worker_once, client, cfg.WORKER_TOKEN)
            ver = await client.patch(
                f"/v1/writing-samples/{ws['id']}",
                headers=t_headers,
                json={"verified_text": "Sample verified handwriting text."},
            )
            assert ver.status_code == 200
            prof = (await client.get(f"/v1/students/{student_id}/profile", headers=t_headers)).json()
            assert "Groq-generated anonymized handwriting style summary" in prof["writing_style_summary"]

            # Verify zero student PII was sent in ANY outbound Groq payload
            all_groq_str = json.dumps(groq_calls)
            assert "Student 101" not in all_groq_str
            assert "DEMO-101" not in all_groq_str
            assert "Demo Public School" not in all_groq_str


async def test_manual_bank_import_all_preserves_order_and_requires_review(client, teacher_auth):
    token = teacher_auth["access_token"]
    headers = auth_headers(token)
    class_id, subject, _ = await _get_teacher_context(client, token)
    base = {"title": "Unit quiz", "subject_id": subject}
    for prompts in ([], ["  "], ["One", " One "], ["x" * 4001]):
        invalid = await client.post("/v1/question-banks", headers=headers, json={**base, "prompts": prompts})
        assert invalid.status_code == 422
    prompts = [f"Explain concept {n}." for n in range(1, 13)]
    created = await client.post("/v1/question-banks", headers=headers, json={**base, "prompts": prompts})
    assert created.status_code == 201, created.text
    bank = created.json()
    assert bank["status"] == "REVIEW" and not bank["files"]
    assert [q["prompt_text"] for q in bank["questions"]] == prompts
    exam = await client.post("/v1/exams", headers=headers, json={
        **base, "class_id": class_id, "capture_mode": "TEMPLATE_FIRST",
    })
    assert exam.status_code == 201
    path = f"/v1/exams/{exam.json()['id']}/import-questions"
    ids = [q["question_version_id"] for q in bank["questions"]]

    async def submit(selected):
        return await client.post(path, headers=headers, json={"question_version_ids": selected})

    assert (await submit(ids)).status_code == 409
    saved = await client.post(f"/v1/question-banks/{bank['id']}/save", headers=headers,
                              json={"questions": [{"question_id": bank["questions"][0]["question_id"],
                                                  "max_marks": "4.00"}]})
    assert saved.status_code == 200
    assert (await submit(ids)).status_code == 409
    current = [q["question_version_id"] for q in saved.json()["questions"]]
    assert (await submit(current + current[:1])).status_code == 422
    imported = await submit(current)
    assert imported.status_code == 201, imported.text
    assert [q["prompt_text"] for q in imported.json()["questions"]] == prompts
    assert imported.json()["exam_total_marks"] == "26.0"
    assert (await submit(current)).status_code == 409


async def _inline_bank_pdf(client, headers, subject, data):
    upload = await client.post("/v1/uploads/presign", headers=headers, json={
        "purpose": "QUESTION_BANK_FILE", "mime_type": "application/pdf", "size_bytes": len(data),
    })
    assert upload.status_code == 201
    meta = upload.json()
    put = await client.put(meta["upload_url"], content=data, headers={"Content-Type": "application/pdf"})
    assert put.status_code == 200
    confirm = f"/v1/uploads/{meta['media_id']}/confirm"
    seal = await client.post(confirm, headers=headers)
    assert seal.status_code == 200, seal.text
    assert seal.json()["lifecycle_state"] == "READY"
    assert (await client.post(confirm, headers=headers)).status_code == 200
    bank = await client.post("/v1/question-banks", headers=headers, json={
        "subject_id": subject, "title": "PDF exercise", "media_ids": [meta["media_id"]],
    })
    assert bank.status_code == 201, bank.text
    return "/v1/question-banks/" + bank.json()["id"]


async def test_bank_pdf_review_with_no_worker_or_provider(client, teacher_auth, test_settings):
    test_settings.LOCAL_BANK_PDF = True
    token = teacher_auth["access_token"]
    headers = auth_headers(token)
    _, subject, _ = await _get_teacher_context(client, token)
    pdf = _make_digital_pdf_bytes(["Term paper", "1. What is a queue?", "Give an example.", "Q2: Define a tree."])
    path = await _inline_bank_pdf(client, headers, subject, pdf)
    ready = await client.post(path + "/analyze", headers=headers, json={"use_cloud_ai": False})
    assert ready.status_code == 202, ready.text
    assert ready.json()["status"] == "REVIEW" and not ready.json()["job_ids"]
    detail = (await client.get(path, headers=headers)).json()
    assert [q["prompt_text"] for q in detail["questions"]] == [
        "What is a queue? Give an example.", "Define a tree.",
    ]
    assert not any(q["is_bank_approved"] for q in detail["questions"])
    assert (await client.post(path + "/analyze", headers=headers)).status_code == 409
    assert (await client.post(path + "/save", headers=headers, json={})).json()["saved_question_count"] == 2
    assert (await client.get("/v1/ai/status", headers=headers)).json()["queue_depth"] == 0


@pytest.mark.parametrize("lines,code", [
    ([], "SCANNED_PDF"), (["Unnumbered instructions"], "QUESTION_LABELS_REQUIRED"),
    (["Q1. Explain FIFO.", "Q2. Explain FIFO."], "DUPLICATE_BANK_QUESTIONS"),
])
async def test_unreadable_bank_is_not_saved_as_empty(client, teacher_auth, test_settings, lines, code):
    test_settings.LOCAL_BANK_PDF = True
    token = teacher_auth["access_token"]
    headers = auth_headers(token)
    _, subject, _ = await _get_teacher_context(client, token)
    path = await _inline_bank_pdf(client, headers, subject, _make_digital_pdf_bytes(lines))
    response = await client.post(path + "/analyze", headers=headers)
    assert response.status_code == 422 and code in response.text, response.text
    detail = (await client.get(path, headers=headers)).json()
    assert detail["status"] == "UPLOADED" and not detail["questions"]
