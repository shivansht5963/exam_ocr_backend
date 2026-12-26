"""Milestone M3 tests: exams CRUD, question versioning, rubric validation, choice-group publish, T05 snapshot freeze, and ReportLab PDFs."""

from __future__ import annotations

from decimal import Decimal
import io
from pathlib import Path
from uuid import UUID

import httpx
import pytest
from pypdf import PdfReader
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.config import Settings
from backend.app.db.models import (
    ChoiceGroup,
    Exam,
    ExamQuestion,
    ExamRoster,
    ExamVersion,
    MediaObject,
    QuestionVersion,
)
from backend.app.main import create_app
from backend.tests.conftest import auth_headers, login_user
from shared.schemas import AttendanceStatus, ExamState, MediaLifecycleState, NormBBox

pytestmark = pytest.mark.anyio


async def _get_teacher_class_and_subject(
    client: httpx.AsyncClient, token: str
) -> tuple[str, str]:
    me = await client.get("/v1/me", headers=auth_headers(token))
    assert me.status_code == 200, me.text
    classes = me.json()["classes"]
    assert classes
    return classes[0]["class_id"], classes[0]["subject_id"]


async def _create_draft_exam(
    client: httpx.AsyncClient,
    token: str,
    *,
    class_id: str,
    subject_id: str,
    title: str = "Midterm CS101",
    total_marks: str = "15.0",
) -> dict:
    resp = await client.post(
        "/v1/exams",
        headers=auth_headers(token),
        json={
            "class_id": class_id,
            "subject_id": subject_id,
            "title": title,
            "capture_mode": "TEMPLATE_FIRST",
            "total_marks": total_marks,
        },
    )
    assert resp.status_code == 201, resp.text
    assert resp.headers.get("ETag") == f'"{resp.json()["etag"]}"'
    return resp.json()


async def _add_question(
    client: httpx.AsyncClient,
    token: str,
    exam_id: str,
    *,
    label: str,
    prompt_text: str,
    max_marks: str = "5.0",
    mark_step: str = "0.5",
    choice_group_code: str | None = None,
    choice_group_required_count: int | None = None,
    is_required: bool | None = None,
) -> dict:
    payload: dict = {
        "label": label,
        "prompt_text": prompt_text,
        "max_marks": max_marks,
        "mark_step": mark_step,
    }
    if choice_group_code is not None:
        payload["choice_group_code"] = choice_group_code
    if choice_group_required_count is not None:
        payload["choice_group_required_count"] = choice_group_required_count
    if is_required is not None:
        payload["is_required"] = is_required

    resp = await client.post(
        f"/v1/exams/{exam_id}/questions",
        headers=auth_headers(token),
        json=payload,
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


async def _set_and_approve_key(
    client: httpx.AsyncClient,
    token: str,
    question_id: str,
    *,
    reference_text: str,
    criteria: list[dict],
) -> dict:
    put_resp = await client.put(
        f"/v1/questions/{question_id}/answer-key",
        headers=auth_headers(token),
        json={
            "source": "TEACHER_TYPED",
            "reference_text": reference_text,
            "criteria": criteria,
        },
    )
    assert put_resp.status_code == 201, put_resp.text
    key_data = put_resp.json()
    assert key_data["is_approved"] is False

    app_resp = await client.post(
        f"/v1/answer-keys/{key_data['id']}/approve",
        headers=auth_headers(token),
    )
    assert app_resp.status_code == 200, app_resp.text
    approved = app_resp.json()
    assert approved["is_approved"] is True
    assert approved["approved_by_teacher_id"] is not None
    assert approved["approved_at"] is not None
    return approved


async def test_exam_crud_class_auth_and_patch_question_with_banks_disabled(
    tmp_path: Path,
    test_settings: Settings,
):
    """Core M3 routes including PATCH /questions/{id} work with ENABLE_QUESTION_BANKS=false."""
    db_file = tmp_path / "m3_no_banks.db"
    storage_dir = tmp_path / "m3_storage"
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
            admin = await login_user(client, "admin@demo.school", cfg.SEED_ADMIN_PASSWORD)
            teacher_a = await login_user(client, "teacher@demo.school", cfg.SEED_TEACHER_PASSWORD)
            token_a = teacher_a["access_token"]
            class_a_id, subject_id = await _get_teacher_class_and_subject(client, token_a)

            # Create Teacher B in same school without Class A assignment
            tb_resp = await client.post(
                "/v1/admin/teachers",
                headers=auth_headers(admin["access_token"]),
                json={
                    "email": "teacher_b_m3@demo.school",
                    "password": "TeacherBM3!2026",
                    "full_name": "Teacher B",
                    "role": "TEACHER",
                    "reason": "Test class isolation for exams",
                },
            )
            assert tb_resp.status_code == 201
            teacher_b = await login_user(client, "teacher_b_m3@demo.school", "TeacherBM3!2026")
            token_b = teacher_b["access_token"]

            # Teacher B cannot create exam in Teacher A's class
            denied_create = await client.post(
                "/v1/exams",
                headers=auth_headers(token_b),
                json={
                    "class_id": class_a_id,
                    "subject_id": subject_id,
                    "title": "Unauthorized Exam",
                    "total_marks": "10.0",
                },
            )
            assert denied_create.status_code == 403

            # Teacher A creates exam
            exam = await _create_draft_exam(
                client, token_a, class_id=class_a_id, subject_id=subject_id, total_marks="5.0"
            )
            exam_id = exam["id"]
            assert exam["state"] == "DRAFT"
            assert exam["etag"] == 1

            # Teacher B sees empty list and gets 403 on GET /exams/{id}
            b_list = await client.get("/v1/exams", headers=auth_headers(token_b))
            assert b_list.status_code == 200
            assert b_list.json()["items"] == []
            assert (
                await client.get(f"/v1/exams/{exam_id}", headers=auth_headers(token_b))
            ).status_code == 403

            # Teacher A gets exam detail with ETag
            detail = await client.get(f"/v1/exams/{exam_id}", headers=auth_headers(token_a))
            assert detail.status_code == 200
            assert detail.headers["ETag"] == '"1"'

            # Stale If-Match returns 412
            stale_patch = await client.patch(
                f"/v1/exams/{exam_id}",
                headers={**auth_headers(token_a), "If-Match": '"99"'},
                json={"title": "Should Fail"},
            )
            assert stale_patch.status_code == 412

            # Valid If-Match updates exam title and increments ETag
            ok_patch = await client.patch(
                f"/v1/exams/{exam_id}",
                headers={**auth_headers(token_a), "If-Match": 'W/"1"'},
                json={"title": "Midterm CS101 Updated"},
            )
            assert ok_patch.status_code == 200
            assert ok_patch.json()["title"] == "Midterm CS101 Updated"
            assert ok_patch.json()["etag"] == 2
            assert ok_patch.headers["ETag"] == '"2"'

            # Add question and edit it via PATCH /questions/{id} with ENABLE_QUESTION_BANKS=false
            q_link = await _add_question(
                client,
                token_a,
                exam_id,
                label="Q1",
                prompt_text="Define a stack.",
                max_marks="5.0",
            )
            q_id = q_link["source_question_id"]

            # Teacher B denied PATCH /questions/{id}
            assert (
                await client.patch(
                    f"/v1/questions/{q_id}",
                    headers=auth_headers(token_b),
                    json={"prompt_text": "Hacked"},
                )
            ).status_code == 403

            # Teacher A patches question -> creates version_num=2 & updates DRAFT exam link
            q_patch = await client.patch(
                f"/v1/questions/{q_id}",
                headers=auth_headers(token_a),
                json={
                    "prompt_text": "Define a LIFO stack and list two operations.",
                    "max_marks": "5.0",
                },
            )
            assert q_patch.status_code == 200, q_patch.text
            q_patch_data = q_patch.json()
            assert q_patch_data["version_num"] == 2
            assert q_patch_data["prompt_text"] == "Define a LIFO stack and list two operations."
            assert q_link["id"] in q_patch_data["updated_draft_exam_question_ids"]

            # Confirm GET /exams/{id} reflects updated prompt
            refreshed = await client.get(f"/v1/exams/{exam_id}", headers=auth_headers(token_a))
            assert refreshed.status_code == 200
            assert refreshed.json()["questions"][0]["prompt_text"] == (
                "Define a LIFO stack and list two operations."
            )


async def test_rubric_validation_and_unapproved_key_publish_rejection(
    client: httpx.AsyncClient,
    teacher_auth: dict,
):
    token = teacher_auth["access_token"]
    class_id, subject_id = await _get_teacher_class_and_subject(client, token)
    exam = await _create_draft_exam(
        client, token, class_id=class_id, subject_id=subject_id, total_marks="5.0"
    )
    q_link = await _add_question(
        client,
        token,
        exam["id"],
        label="Q1",
        prompt_text="Explain binary search.",
        max_marks="5.0",
        mark_step="0.5",
    )
    q_id = q_link["source_question_id"]

    # 1. Sum != max_marks rejected (4.0 != 5.0)
    bad_sum = await client.put(
        f"/v1/questions/{q_id}/answer-key",
        headers=auth_headers(token),
        json={
            "source": "TEACHER_TYPED",
            "reference_text": "Divide and conquer on sorted array.",
            "criteria": [
                {"id": "c1", "description": "Sorted precondition", "max_marks": "2.0"},
                {"id": "c2", "description": "Halving step", "max_marks": "2.0"},
            ],
        },
    )
    assert bad_sum.status_code == 422
    assert bad_sum.json()["error_code"] == "INVALID_RUBRIC"

    # 2. Non-0.5 step rejected (1.3 + 3.7 = 5.0)
    bad_step = await client.put(
        f"/v1/questions/{q_id}/answer-key",
        headers=auth_headers(token),
        json={
            "source": "TEACHER_TYPED",
            "reference_text": "Divide and conquer on sorted array.",
            "criteria": [
                {"id": "c1", "description": "Sorted precondition", "max_marks": "1.3"},
                {"id": "c2", "description": "Halving step", "max_marks": "3.7"},
            ],
        },
    )
    assert bad_step.status_code == 422
    assert bad_step.json()["error_code"] == "INVALID_RUBRIC"

    # 3. Duplicate criterion IDs rejected
    dup_id = await client.put(
        f"/v1/questions/{q_id}/answer-key",
        headers=auth_headers(token),
        json={
            "source": "TEACHER_TYPED",
            "reference_text": "Divide and conquer on sorted array.",
            "criteria": [
                {"id": "c1", "description": "Sorted precondition", "max_marks": "2.5"},
                {"id": "c1", "description": "Halving step", "max_marks": "2.5"},
            ],
        },
    )
    assert dup_id.status_code == 422
    assert dup_id.json()["error_code"] == "INVALID_RUBRIC"

    # 4. Valid unapproved key cannot publish until approved
    unapproved = await client.put(
        f"/v1/questions/{q_id}/answer-key",
        headers=auth_headers(token),
        json={
            "source": "TEACHER_TYPED",
            "reference_text": "Divide and conquer on sorted array.",
            "criteria": [
                {"id": "c1", "description": "Sorted precondition", "max_marks": "2.5"},
                {"id": "c2", "description": "Halving step", "max_marks": "2.5"},
            ],
        },
    )
    assert unapproved.status_code == 201
    pub_fail = await client.post(
        f"/v1/exams/{exam['id']}/publish",
        headers=auth_headers(token),
    )
    assert pub_fail.status_code == 422
    assert pub_fail.json()["error_code"] == "UNAPPROVED_ANSWER_KEY"


async def test_choice_group_publish_validation_t05_snapshot_freeze_and_pdfs(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    teacher_auth: dict,
    admin_auth: dict,
    test_settings: Settings,
):
    """End-to-end M3 test: choice-group (2 of 3) validation, snapshot freeze T05, and ReportLab PDFs."""
    token = teacher_auth["access_token"]
    class_id, subject_id = await _get_teacher_class_and_subject(client, token)

    # Create exam with total_marks = 15.0:
    # Q1 (required, 5.0) + Group G1 (attempt 2 of 3, each 5.0 => 10.0) = 15.0
    exam = await _create_draft_exam(
        client,
        token,
        class_id=class_id,
        subject_id=subject_id,
        title="CS101 Final Examination",
        total_marks="15.0",
    )
    exam_id = exam["id"]

    q1 = await _add_question(
        client,
        token,
        exam_id,
        label="Q1",
        prompt_text="Explain the time complexity of merge sort.",
        max_marks="5.0",
    )
    q2 = await _add_question(
        client,
        token,
        exam_id,
        label="Q2",
        prompt_text="Contrast breadth-first search with depth-first search.",
        max_marks="5.0",
        choice_group_code="G1",
        choice_group_required_count=2,
    )
    q3 = await _add_question(
        client,
        token,
        exam_id,
        label="Q3",
        prompt_text="Describe Dijkstra's shortest path algorithm.",
        max_marks="5.0",
        choice_group_code="G1",
        choice_group_required_count=2,
    )
    # Deliberately give Q4 unequal marks (4.0 != 5.0) first to verify rejection
    q4 = await _add_question(
        client,
        token,
        exam_id,
        label="Q4",
        prompt_text="Define dynamic programming memoization.",
        max_marks="4.0",
        choice_group_code="G1",
        choice_group_required_count=2,
    )

    secret_phrase_q1 = "SECRET_KEY_MERGE_SORT_NLOGN_AUXILIARY_SPACE"
    secret_phrase_q2 = "SECRET_KEY_BFS_QUEUE_DFS_STACK_TRAVERSAL"
    secret_phrase_q3 = "SECRET_KEY_DIJKSTRA_GREEDY_PRIORITY_QUEUE"
    secret_phrase_q4 = "SECRET_KEY_MEMOIZATION_TOP_DOWN_CACHE"

    await _set_and_approve_key(
        client,
        token,
        q1["source_question_id"],
        reference_text=secret_phrase_q1,
        criteria=[
            {"id": "k1", "description": "States O(n log n) recurrence", "max_marks": "3.0"},
            {"id": "k2", "description": "Mentions O(n) auxiliary space", "max_marks": "2.0"},
        ],
    )
    await _set_and_approve_key(
        client,
        token,
        q2["source_question_id"],
        reference_text=secret_phrase_q2,
        criteria=[{"id": "k1", "description": "Queue vs Stack distinction", "max_marks": "5.0"}],
    )
    await _set_and_approve_key(
        client,
        token,
        q3["source_question_id"],
        reference_text=secret_phrase_q3,
        criteria=[{"id": "k1", "description": "Non-negative edge weights", "max_marks": "5.0"}],
    )
    await _set_and_approve_key(
        client,
        token,
        q4["source_question_id"],
        reference_text=secret_phrase_q4,
        criteria=[{"id": "k1", "description": "Caches overlapping subproblems", "max_marks": "4.0"}],
    )

    # Unequal max_marks inside choice group G1 must be rejected
    bad_group_pub = await client.post(
        f"/v1/exams/{exam_id}/publish",
        headers=auth_headers(token),
    )
    assert bad_group_pub.status_code == 422
    assert bad_group_pub.json()["error_code"] == "CHOICE_GROUP_UNEQUAL_MARKS"

    # Fix Q4 to 5.0 marks and re-approve its answer key
    patch_q4 = await client.patch(
        f"/v1/questions/{q4['source_question_id']}",
        headers=auth_headers(token),
        json={"max_marks": "5.0"},
    )
    assert patch_q4.status_code == 200
    await _set_and_approve_key(
        client,
        token,
        q4["source_question_id"],
        reference_text=secret_phrase_q4,
        criteria=[{"id": "k1", "description": "Caches overlapping subproblems", "max_marks": "5.0"}],
    )

    # Wrong total_marks on exam (e.g. 20.0 instead of 15.0) must be rejected
    cur_exam = (await client.get(f"/v1/exams/{exam_id}", headers=auth_headers(token))).json()
    wrong_total = await client.patch(
        f"/v1/exams/{exam_id}",
        headers={**auth_headers(token), "If-Match": f'"{cur_exam["etag"]}"'},
        json={"total_marks": "20.0"},
    )
    assert wrong_total.status_code == 200
    bad_total_pub = await client.post(
        f"/v1/exams/{exam_id}/publish",
        headers=auth_headers(token),
    )
    assert bad_total_pub.status_code == 422
    assert bad_total_pub.json()["error_code"] == "TOTAL_MARKS_MISMATCH"

    # Restore total_marks = 15.0 and verify stale If-Match on publish returns 412
    cur_etag = wrong_total.json()["etag"]
    restore_total = await client.patch(
        f"/v1/exams/{exam_id}",
        headers={**auth_headers(token), "If-Match": f'"{cur_etag}"'},
        json={"total_marks": "15.0"},
    )
    assert restore_total.status_code == 200
    pub_etag = restore_total.json()["etag"]

    stale_pub = await client.post(
        f"/v1/exams/{exam_id}/publish",
        headers={**auth_headers(token), "If-Match": '"1"'},
    )
    assert stale_pub.status_code == 412

    # Cannot print before publish
    pre_print = await client.get(
        f"/v1/exams/{exam_id}/print?variant=student&format=pdf",
        headers=auth_headers(token),
    )
    assert pre_print.status_code == 409

    # Valid publish succeeds!
    pub_resp = await client.post(
        f"/v1/exams/{exam_id}/publish",
        headers={**auth_headers(token), "If-Match": f'"{pub_etag}"'},
    )
    assert pub_resp.status_code == 200, pub_resp.text
    pub_data = pub_resp.json()
    assert pub_data["exam"]["state"] == "PUBLISHED"
    assert pub_data["roster_count"] == 3
    assert pub_resp.headers["ETag"] == f'"{pub_data["exam"]["etag"]}"'

    exam_version_id = UUID(pub_data["exam_version"]["id"])
    student_pdf_media_id = UUID(pub_data["student_pdf_media_id"])
    teacher_pdf_media_id = UUID(pub_data["teacher_key_pdf_media_id"])

    # Verify DB snapshot rows (exam_roster, choice_groups, media_objects)
    roster_rows = (
        await db_session.scalars(
            select(ExamRoster).where(ExamRoster.exam_version_id == exam_version_id)
        )
    ).all()
    assert {r.roll_number for r in roster_rows} == {"101", "102", "103"}
    assert all(r.attendance_status == AttendanceStatus.PRESENT for r in roster_rows)

    cg_row = await db_session.scalar(
        select(ChoiceGroup).where(
            ChoiceGroup.exam_version_id == exam_version_id, ChoiceGroup.group_code == "G1"
        )
    )
    assert cg_row is not None
    assert cg_row.required_count == 2
    assert cg_row.total_options == 3

    for mid in (student_pdf_media_id, teacher_pdf_media_id):
        m_row = await db_session.scalar(select(MediaObject).where(MediaObject.id == mid))
        assert m_row is not None
        assert m_row.lifecycle_state == MediaLifecycleState.READY
        assert m_row.final_key == f"final/{m_row.school_id}/PDF_TEMPLATE/{mid}.pdf"
        assert (Path(test_settings.LOCAL_STORAGE_DIR) / m_row.final_key).is_file()

    # T05: Post-publish mutations blocked or leave frozen exam_version untouched
    post_exam_patch = await client.patch(
        f"/v1/exams/{exam_id}",
        headers=auth_headers(token),
        json={"title": "Mutated Title"},
    )
    assert post_exam_patch.status_code == 409

    post_add_q = await client.post(
        f"/v1/exams/{exam_id}/questions",
        headers=auth_headers(token),
        json={"label": "Q5", "prompt_text": "Extra", "max_marks": "5.0"},
    )
    assert post_add_q.status_code == 409

    post_q_patch = await client.patch(
        f"/v1/questions/{q1['source_question_id']}",
        headers=auth_headers(token),
        json={"prompt_text": "Mutated prompt after publish"},
    )
    assert post_q_patch.status_code == 409

    # Updating answer key on source question post-publish creates a new key version
    # while leaving the frozen ExamQuestion.pinned_answer_key_id & criteria_json untouched!
    frozen_eq_before = await db_session.scalar(
        select(ExamQuestion).where(
            ExamQuestion.exam_version_id == exam_version_id,
            ExamQuestion.label == "Q1",
        )
    )
    assert frozen_eq_before is not None
    original_pinned_key_id = frozen_eq_before.pinned_answer_key_id

    new_key_post_pub = await _set_and_approve_key(
        client,
        token,
        q1["source_question_id"],
        reference_text="BRAND_NEW_REFERENCE_AFTER_PUBLISH",
        criteria=[{"id": "k_new", "description": "Changed rubric", "max_marks": "5.0"}],
    )
    assert UUID(new_key_post_pub["id"]) != original_pinned_key_id

    db_session.expire_all()
    frozen_eq_after = await db_session.scalar(
        select(ExamQuestion).where(
            ExamQuestion.exam_version_id == exam_version_id,
            ExamQuestion.label == "Q1",
        )
    )
    assert frozen_eq_after is not None
    assert frozen_eq_after.pinned_answer_key_id == original_pinned_key_id
    assert frozen_eq_after.prompt_text == "Explain the time complexity of merge sort."
    assert [c["id"] for c in frozen_eq_after.criteria_json] == ["k1", "k2"]

    # Verify print JSON layout
    json_student = await client.get(
        f"/v1/exams/{exam_id}/print?variant=student&format=json",
        headers=auth_headers(token),
    )
    assert json_student.status_code == 200
    js = json_student.json()
    assert js["teacher_keys"] is None
    layout = js["template_layout"]
    assert set(layout["fiducials"].keys()) == {"tl", "tr", "br", "bl"}
    assert len(layout["boxes"]) == 4
    assert len(layout["continuation_boxes"]) >= 1
    for box in layout["boxes"]:
        NormBBox.model_validate(box["norm_bbox"])

    json_teacher = await client.get(
        f"/v1/exams/{exam_id}/print?variant=teacher_key&format=json",
        headers=auth_headers(token),
    )
    assert json_teacher.status_code == 200
    jt = json_teacher.json()
    assert len(jt["teacher_keys"]) == 4
    assert jt["teacher_keys"][0]["reference_text"] == secret_phrase_q1

    # Verify student PDF via pypdf: fiducials on every page, paper_version, prompts, continuation, ZERO keys/PII
    pdf_student_resp = await client.get(
        f"/v1/exams/{exam_id}/print?variant=student&format=pdf",
        headers=auth_headers(token),
    )
    assert pdf_student_resp.status_code == 200
    assert pdf_student_resp.headers["content-type"] == "application/pdf"
    student_reader = PdfReader(io.BytesIO(pdf_student_resp.content))
    assert len(student_reader.pages) >= 2

    paper_version = js["paper_version"]
    full_student_text = ""
    for page_idx, page in enumerate(student_reader.pages, start=1):
        txt = page.extract_text() or ""
        full_student_text += "\n" + txt
        assert paper_version in txt
        assert f"Page {page_idx}" in txt
        # Verify 4 corner fiducial black square rects are drawn in PDF stream (22x22 pt filled squares)
        stream_data = page.get_contents().get_data().decode("latin-1", errors="ignore")
        assert stream_data.count("22 22 re") >= 4

    assert "Explain the time complexity of merge sort." in full_student_text
    assert "Describe Dijkstra's shortest path algorithm." in full_student_text
    assert "CONTINUATION AREA" in full_student_text

    # Student PDF MUST NEVER contain answer keys, rubric descriptions, or student PII
    for forbidden in (
        secret_phrase_q1,
        secret_phrase_q2,
        secret_phrase_q3,
        secret_phrase_q4,
        "States O(n log n) recurrence",
        "Student 101",
        "DEMO-101",
    ):
        assert forbidden not in full_student_text

    # Verify teacher_key PDF contains the reference answers and rubric criteria
    pdf_teacher_resp = await client.get(
        f"/v1/exams/{exam_id}/print?variant=teacher_key&format=pdf",
        headers=auth_headers(token),
    )
    assert pdf_teacher_resp.status_code == 200
    teacher_reader = PdfReader(io.BytesIO(pdf_teacher_resp.content))
    full_teacher_text = "\n".join(p.extract_text() or "" for p in teacher_reader.pages)
    assert secret_phrase_q1 in full_teacher_text
    assert secret_phrase_q2 in full_teacher_text
    assert secret_phrase_q3 in full_teacher_text
    assert secret_phrase_q4 in full_teacher_text
    assert "States O(n log n) recurrence" in full_teacher_text
    assert "BRAND_NEW_REFERENCE_AFTER_PUBLISH" not in full_teacher_text

    # Teacher B is denied print endpoint
    tb_resp = await client.post(
        "/v1/admin/teachers",
        headers=auth_headers(admin_auth["access_token"]),
        json={
            "email": "teacher_b_print@demo.school",
            "password": "TeacherBPrint!2026",
            "full_name": "Teacher B Print",
            "role": "TEACHER",
            "reason": "Test print auth",
        },
    )
    assert tb_resp.status_code == 201
    tb_login = await login_user(client, "teacher_b_print@demo.school", "TeacherBPrint!2026")
    assert (
        await client.get(
            f"/v1/exams/{exam_id}/print?variant=student&format=pdf",
            headers=auth_headers(tb_login["access_token"]),
        )
    ).status_code == 403


async def test_shared_question_patch_isolation_pagination_and_worker_layout_compat(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    teacher_auth: dict,
):
    """Verify PATCH /questions/{id} isolates PUBLISHED vs DRAFT links, cursor pagination, and worker alignment compatibility."""
    from worker.pdf_and_template import (
        align_printed_template,
        generate_synthetic_fiducial_sheet,
    )

    token = teacher_auth["access_token"]
    class_id, subject_id = await _get_teacher_class_and_subject(client, token)

    # Create & publish Exam 1 with Q1
    e1 = await _create_draft_exam(
        client, token, class_id=class_id, subject_id=subject_id, title="Exam One", total_marks="5.0"
    )
    q1 = await _add_question(
        client, token, e1["id"], label="Q1", prompt_text="Original shared prompt", max_marks="5.0"
    )
    q_id = UUID(q1["source_question_id"])
    await _set_and_approve_key(
        client,
        token,
        str(q_id),
        reference_text="Original answer",
        criteria=[{"id": "c1", "description": "Core point", "max_marks": "5.0"}],
    )
    pub1 = await client.post(f"/v1/exams/{e1['id']}/publish", headers=auth_headers(token))
    assert pub1.status_code == 200
    e1_ver_id = UUID(pub1.json()["exam_version"]["id"])

    # Verify template_layout_json works directly with worker.pdf_and_template.align_printed_template
    layout = pub1.json()["exam_version"]["template_layout_json"]
    fid = layout["fiducials"]
    fid_tuple = (tuple(fid["tl"]), tuple(fid["tr"]), tuple(fid["br"]), tuple(fid["bl"]))
    page1_boxes = [b for b in layout["boxes"] if b["page_number"] == 1]
    sheet = generate_synthetic_fiducial_sheet(
        width=1000,
        height=1414,
        fiducials_norm=fid_tuple,
        boxes=page1_boxes,
        perspective_shift=(0.02, 0.01),
    )
    aligned = align_printed_template(sheet, layout, page_number=1)
    assert aligned.aligned is True
    assert len(aligned.mapped_boxes) == len(page1_boxes)
    assert aligned.mapped_boxes[0]["question_label"] == "Q1"

    # Create Exam 2 (DRAFT) and Exam 3 (DRAFT) to test cursor pagination & shared question link
    e2 = await _create_draft_exam(
        client, token, class_id=class_id, subject_id=subject_id, title="Exam Two", total_marks="5.0"
    )
    e3 = await _create_draft_exam(
        client, token, class_id=class_id, subject_id=subject_id, title="Exam Three", total_marks="5.0"
    )

    page1 = await client.get("/v1/exams?limit=2", headers=auth_headers(token))
    assert page1.status_code == 200
    assert len(page1.json()["items"]) == 2
    assert page1.json()["next_cursor"] is not None
    page2 = await client.get(
        f"/v1/exams?limit=2&cursor={page1.json()['next_cursor']}",
        headers=auth_headers(token),
    )
    assert page2.status_code == 200
    assert len(page2.json()["items"]) == 1

    # Link Q1 (same source_question_id) onto DRAFT Exam 2 directly in DB (simulating bank reuse)
    e2_row = await db_session.scalar(select(Exam).where(Exam.id == UUID(e2["id"])))
    assert e2_row is not None and e2_row.current_version_id is not None
    qv1 = await db_session.scalar(
        select(QuestionVersion).where(
            QuestionVersion.question_id == q_id, QuestionVersion.version_num == 1
        )
    )
    assert qv1 is not None
    draft_eq = ExamQuestion(
        school_id=e2_row.school_id,
        exam_version_id=e2_row.current_version_id,
        source_question_id=q_id,
        source_question_version_id=qv1.id,
        display_order=1,
        label="Q1",
        prompt_text=qv1.prompt_text,
        max_marks=Decimal("5.00"),
        mark_step=Decimal("0.50"),
        is_required=True,
    )
    db_session.add(draft_eq)
    await db_session.commit()
    draft_eq_id = draft_eq.id

    # PATCH /questions/{q_id} updates ONLY DRAFT Exam 2 link and leaves PUBLISHED Exam 1 untouched
    patch_resp = await client.patch(
        f"/v1/questions/{q_id}",
        headers=auth_headers(token),
        json={"prompt_text": "Updated draft prompt only"},
    )
    assert patch_resp.status_code == 200, patch_resp.text
    assert patch_resp.json()["version_num"] == 2
    assert str(draft_eq_id) in patch_resp.json()["updated_draft_exam_question_ids"]

    db_session.expire_all()
    frozen_e1_q = await db_session.scalar(
        select(ExamQuestion).where(
            ExamQuestion.exam_version_id == e1_ver_id, ExamQuestion.label == "Q1"
        )
    )
    updated_e2_q = await db_session.scalar(
        select(ExamQuestion).where(ExamQuestion.id == draft_eq_id)
    )
    assert frozen_e1_q is not None and updated_e2_q is not None
    assert frozen_e1_q.prompt_text == "Original shared prompt"
    assert updated_e2_q.prompt_text == "Updated draft prompt only"



async def test_printed_bank_pages_round_trip_through_scanner(client, teacher_auth):
    """Use actual published pages, including the continuation, to test scan geometry."""
    import os
    import cv2
    import numpy as np
    import pypdfium2 as pdfium
    from worker.pdf_and_template import align_printed_template

    token = teacher_auth["access_token"]
    headers = auth_headers(token)
    cls, subject = await _get_teacher_class_and_subject(client, token)
    title = "Computer Science  /  Data Structures"
    samples = [
        ("What is a queue? Give one example from everyday life.", 2,
         "A queue serves the first item added first, as in a line at a ticket counter.",
         ["First in, first out", "A valid real-world example"]),
        ("Name the two main operations on a stack. Explain what each operation does.", 2,
         "Push adds an item to the top. Pop removes the top item.",
         ["Push and its effect", "Pop and its effect"]),
        ("A queue contains 4, 7 and 9, with 4 at the front. Remove one item, add 12 and remove one more. Show the queue after each operation.", 3,
         "After the first removal [7, 9]. After adding 12 [7, 9, 12]. After removing 7 [9, 12].",
         ["First removal", "Insertion at the rear", "Final removal"]),
        ("A text editor supports Undo. Explain why a stack is suitable. Show how the stack changes when a user types A, B and C, then presses Undo twice.", 4,
         "The latest action is undone first. The stack grows to [A, B, C], then becomes [A, B] and finally [A].",
         ["Last in, first out", "Three pushes in order", "First undo", "Second undo"]),
        ("A school printer receives jobs from rooms 3, 8 and 5 in that order. Design a fair way to handle requests while the printer is busy. Describe how to add a job, start the next job and handle an empty list.", 4,
         "Use a FIFO queue. Add at the rear and print from the front in order 3, 8, 5. When empty, wait for a new job.",
         ["Fair order", "Add at rear", "Remove from front", "Handle an empty queue"]),
    ]
    bank_resp = await client.post("/v1/question-banks", headers=headers, json={
        "subject_id": subject, "title": title, "prompts": [s[0] for s in samples],
    })
    assert bank_resp.status_code == 201, bank_resp.text
    bank = bank_resp.json()
    review = await client.post(f"/v1/question-banks/{bank['id']}/save", headers=headers, json={
        "questions": [{"question_id": q["question_id"], "max_marks": str(sample[1])}
                      for q, sample in zip(bank["questions"], samples, strict=True)],
    })
    assert review.status_code == 200
    exam = await _create_draft_exam(client, token, class_id=cls, subject_id=subject, title=title)
    path = f"/v1/exams/{exam['id']}"
    imported = await client.post(path + "/import-questions", headers=headers, json={
        "question_version_ids": [q["question_version_id"] for q in review.json()["questions"]],
    })
    assert imported.status_code == 201, imported.text
    for q, sample in zip(imported.json()["questions"], samples, strict=True):
        await _set_and_approve_key(client, token, q["source_question_id"], reference_text=sample[2],
                                   criteria=[{"id": f"c{n}", "description": desc, "max_marks": "1.0"}
                                             for n, desc in enumerate(sample[3], 1)])
    published = await client.post(path + "/publish", headers=headers)
    assert published.status_code == 200, published.text
    layout = published.json()["exam_version"]["template_layout_json"]
    assert published.json()["exam_version"]["template_version"] == layout["template_version"] == "v2"
    assert [b["question_label"] for b in layout["boxes"]] == [f"Q{n}" for n in range(1, 6)]
    assert layout["boxes"][0]["writing_lines"] < layout["boxes"][-1]["writing_lines"]
    for variant in ["student", "teacher_key"]:
        resp = await client.get(path + f"/print?variant={variant}&format=pdf", headers=headers)
        assert resp.status_code == 200
        if directory := os.getenv("FOLIO_SAMPLE_DIR"):
            (Path(directory) / f"Folio-{variant}.pdf").write_bytes(resp.content)
        text = " ".join(" ".join(page.extract_text() for page in PdfReader(io.BytesIO(resp.content)).pages).split())
        for prompt, _, ref, _ in samples:
            assert prompt in text
            assert (ref in text) == (variant == "teacher_key")
        if variant != "student":
            continue
        with pdfium.PdfDocument(resp.content) as pdf:
            assert len(pdf) == layout["page_count"]
            for n, page in enumerate(pdf, 1):
                img = np.array(page.render(scale=2).to_pil().convert("RGB"))
                h, w = img.shape[:2]
                boxes = layout["pages"][n-1]["boxes"]
                for box in boxes or layout["continuation_boxes"]:
                    rect = box["norm_bbox"]
                    x, y = int(w * (rect["x"] + 0.5 * rect["w"])), int(h * rect["y"])
                    col = img[y+5:y+int(h*rect["h"])-4, x, 0]
                    assert np.count_nonzero((col[:-1] > 245) & (col[1:] <= 245)) == box["writing_lines"]
                transform = cv2.getPerspectiveTransform(
                    np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
                    np.float32([[24, 12], [w-5, 25], [w-20, h-15], [8, h-28]]))
                tilted = cv2.warpPerspective(img, transform, (w, h), borderValue=(240, 240, 240))
                for image in [img, tilted]:
                    scan = align_printed_template(image, layout, page_number=n)
                    assert scan.aligned, (n, scan.quality_warnings)
                    assert scan.is_continuation_page == (n == len(pdf))
                    assert [b["question_label"] for b in scan.mapped_boxes] == [b["question_label"] for b in boxes]
