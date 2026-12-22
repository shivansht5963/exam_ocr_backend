"""Integration tests for shared contract extensions EXT-01 through EXT-08."""

from __future__ import annotations

import httpx
import pytest

from backend.tests.conftest import auth_headers, login_user, make_png_bytes

pytestmark = pytest.mark.anyio


async def _upload_ready_png(
    client: httpx.AsyncClient, token: str, *, purpose: str
) -> str:
    content = make_png_bytes(64, 64, (25, 65, 110))
    headers = auth_headers(token)
    presign = await client.post(
        "/v1/uploads/presign",
        headers=headers,
        json={
            "purpose": purpose,
            "mime_type": "image/png",
            "size_bytes": len(content),
        },
    )
    assert presign.status_code == 201, presign.text
    media_id = presign.json()["media_id"]
    put_resp = await client.put(
        presign.json()["upload_url"],
        content=content,
        headers={"Content-Type": "image/png"},
    )
    assert put_resp.status_code == 200, put_resp.text
    conf = await client.post(f"/v1/uploads/{media_id}/confirm", headers=headers)
    assert conf.status_code == 200, conf.text
    assert conf.json()["lifecycle_state"] == "READY"
    return media_id


async def test_ext08_cors_preflight_and_expose_headers(client: httpx.AsyncClient):
    """EXT-08: CORS allows dev Expo Web & proxy origins, rejects untrusted origin, exposes ETag."""
    for origin in ("http://localhost:8081", "http://127.0.0.1:4173", "http://localhost:4173"):
        preflight = await client.options(
            "/v1/auth/login",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "DELETE",
                "Access-Control-Request-Headers": "Authorization,Content-Type,If-Match",
            },
        )
        assert preflight.status_code == 200, preflight.text
        assert preflight.headers.get("access-control-allow-origin") == origin
        assert "DELETE" in preflight.headers.get("access-control-allow-methods", "")

    resp = await client.get(
        "/v1/health",
        headers={"Origin": "http://127.0.0.1:4173"},
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://127.0.0.1:4173"
    expose = resp.headers.get("access-control-expose-headers", "").lower()
    assert "etag" in expose
    assert "x-request-id" in expose

    evil = await client.get(
        "/v1/health",
        headers={"Origin": "https://evil.example"},
    )
    assert evil.status_code == 200
    assert evil.headers.get("access-control-allow-origin") is None


async def test_ext07_admin_list_teachers_rbac_and_pagination(
    client: httpx.AsyncClient,
    admin_auth: dict,
    teacher_auth: dict,
):
    """EXT-07: GET /v1/admin/teachers is admin-only, supports is_active & cursor pagination."""
    t_headers = auth_headers(teacher_auth["access_token"])
    a_headers = auth_headers(admin_auth["access_token"])

    forbidden = await client.get("/v1/admin/teachers", headers=t_headers)
    assert forbidden.status_code == 403

    created = await client.post(
        "/v1/admin/teachers",
        headers=a_headers,
        json={
            "email": "ext07.teacher@demo.school",
            "full_name": "EXT07 Teacher",
            "password": "TeacherExt07!Password",
            "role": "TEACHER",
            "reason": "EXT07 integration test setup",
        },
    )
    assert created.status_code == 201, created.text
    created_id = created.json()["id"]

    page1 = await client.get("/v1/admin/teachers?limit=2", headers=a_headers)
    assert page1.status_code == 200, page1.text
    data1 = page1.json()
    assert len(data1["items"]) == 2
    assert data1["next_cursor"] is not None

    page2 = await client.get(
        f"/v1/admin/teachers?limit=2&cursor={data1['next_cursor']}",
        headers=a_headers,
    )
    assert page2.status_code == 200, page2.text
    all_ids = [row["id"] for row in data1["items"] + page2.json()["items"]]
    assert created_id in all_ids

    deact = await client.patch(
        f"/v1/admin/teachers/{created_id}",
        headers=a_headers,
        json={"is_active": False, "reason": "Deactivate test teacher"},
    )
    assert deact.status_code == 200

    inactive_only = await client.get(
        "/v1/admin/teachers?is_active=false",
        headers=a_headers,
    )
    assert inactive_only.status_code == 200
    assert [t["id"] for t in inactive_only.json()["items"]] == [created_id]


async def test_ext06_ext05_ext01_ext02_exam_question_delete_roster_submissions_inbox(
    client: httpx.AsyncClient,
    admin_auth: dict,
    teacher_auth: dict,
):
    """EXT-06, EXT-05, EXT-01, EXT-02 end-to-end workflow and tenant/class isolation."""
    t_headers = auth_headers(teacher_auth["access_token"])
    a_headers = auth_headers(admin_auth["access_token"])

    # Unassigned second teacher must not see Teacher A's inbox submissions
    other_t = await client.post(
        "/v1/admin/teachers",
        headers=a_headers,
        json={
            "email": "unassigned.inbox@demo.school",
            "full_name": "Unassigned Teacher",
            "password": "Unassigned!2026Password",
            "role": "TEACHER",
            "reason": "Isolation test setup",
        },
    )
    assert other_t.status_code == 201, other_t.text
    other_auth = await login_user(
        client, "unassigned.inbox@demo.school", "Unassigned!2026Password"
    )
    other_headers = auth_headers(other_auth["access_token"])

    me = await client.get("/v1/me", headers=t_headers)
    assert me.status_code == 200
    cls = me.json()["classes"][0]

    exam_resp = await client.post(
        "/v1/exams",
        headers=t_headers,
        json={
            "class_id": cls["class_id"],
            "subject_id": cls["subject_id"],
            "title": "EXT Integration Midterm",
            "exam_date": "2026-12-23",
            "capture_mode": "ORDINARY_PAPER",
            "total_marks": "5.0",
        },
    )
    assert exam_resp.status_code == 201, exam_resp.text
    exam_id = exam_resp.json()["id"]
    etag = exam_resp.json()["etag"]

    q1_resp = await client.post(
        f"/v1/exams/{exam_id}/questions",
        headers={**t_headers, "If-Match": str(etag)},
        json={
            "label": "Q1",
            "prompt_text": "Define momentum.",
            "max_marks": "5.0",
            "mark_step": "0.5",
        },
    )
    assert q1_resp.status_code == 201, q1_resp.text
    q1_eq_id = q1_resp.json()["id"]
    q1_src_id = q1_resp.json()["source_question_id"]
    etag = int(q1_resp.headers["etag"].strip('"'))

    q2_resp = await client.post(
        f"/v1/exams/{exam_id}/questions",
        headers={**t_headers, "If-Match": str(etag)},
        json={
            "label": "Q2",
            "prompt_text": "Temporary draft question to remove.",
            "max_marks": "5.0",
            "mark_step": "0.5",
            "choice_group_code": "TMP_OPT",
            "choice_group_title": "Optional Group",
            "choice_group_required_count": 1,
        },
    )
    assert q2_resp.status_code == 201, q2_resp.text
    q2_eq_id = q2_resp.json()["id"]
    etag = int(q2_resp.headers["etag"].strip('"'))

    # EXT-06: Stale If-Match rejected (412), valid If-Match deletes Q2 & bumps ETag
    bad_del = await client.delete(
        f"/v1/exams/{exam_id}/questions/{q2_eq_id}",
        headers={**t_headers, "If-Match": '"999"'},
    )
    assert bad_del.status_code == 412

    del_resp = await client.delete(
        f"/v1/exams/{exam_id}/questions/{q2_eq_id}",
        headers={**t_headers, "If-Match": f'"{etag}"'},
    )
    assert del_resp.status_code == 200, del_resp.text
    del_data = del_resp.json()
    assert del_data["deleted_exam_question_id"] == q2_eq_id
    assert del_data["exam_id"] == exam_id
    assert del_data["etag"] == etag + 1
    etag = del_data["etag"]
    assert del_resp.headers["etag"].strip('"') == str(etag)

    detail_after_del = await client.get(f"/v1/exams/{exam_id}", headers=t_headers)
    assert detail_after_del.status_code == 200
    assert [q["id"] for q in detail_after_del.json()["questions"]] == [q1_eq_id]
    assert detail_after_del.json()["choice_groups"] == []

    # Approve key for Q1 & publish exam
    put_key = await client.put(
        f"/v1/questions/{q1_src_id}/answer-key",
        headers=t_headers,
        json={
            "source": "TEACHER_TYPED",
            "reference_text": "Momentum equals mass times velocity.",
            "criteria": [{"id": "c1", "description": "Formula", "max_marks": "5.0"}],
        },
    )
    assert put_key.status_code == 201, put_key.text
    app_key = await client.post(
        f"/v1/answer-keys/{put_key.json()['id']}/approve",
        headers=t_headers,
    )
    assert app_key.status_code == 200

    pub = await client.post(
        f"/v1/exams/{exam_id}/publish",
        headers={**t_headers, "If-Match": str(etag)},
        json={},
    )
    assert pub.status_code == 200, pub.text
    pub_etag = int(pub.headers["etag"].strip('"'))

    # EXT-06: Deleting from published exam -> 409 EXAM_NOT_DRAFT
    pub_del = await client.delete(
        f"/v1/exams/{exam_id}/questions/{q1_eq_id}",
        headers={**t_headers, "If-Match": str(pub_etag)},
    )
    assert pub_del.status_code == 409
    assert pub_del.json()["error_code"] == "EXAM_NOT_DRAFT"

    # EXT-05: Roster rows include student display_name & school_record_id
    roster_resp = await client.get(f"/v1/exams/{exam_id}/roster", headers=t_headers)
    assert roster_resp.status_code == 200, roster_resp.text
    roster = roster_resp.json()
    assert len(roster) >= 1
    first = roster[0]
    assert first["display_name"]
    assert first["school_record_id"]

    patched_roster = await client.patch(
        f"/v1/exam-roster/{first['id']}",
        headers=t_headers,
        json={"attendance_status": "PRESENT"},
    )
    assert patched_roster.status_code == 200
    assert patched_roster.json()["display_name"] == first["display_name"]
    assert patched_roster.json()["school_record_id"] == first["school_record_id"]

    # Create submission + attach 1 PNG page
    sub_resp = await client.post(
        f"/v1/exams/{exam_id}/submissions",
        headers=t_headers,
        json={"exam_roster_id": first["id"]},
    )
    assert sub_resp.status_code == 201, sub_resp.text
    sub_id = sub_resp.json()["id"]

    page_media = await _upload_ready_png(
        client, teacher_auth["access_token"], purpose="SUBMISSION_PAGE"
    )
    put_pages = await client.put(
        f"/v1/submissions/{sub_id}/pages",
        headers=t_headers,
        json={"media_ids": [page_media]},
    )
    assert put_pages.status_code == 200

    # EXT-01: GET /v1/exams/{id}/submissions includes summary counts & student name/roll
    subs_resp = await client.get(f"/v1/exams/{exam_id}/submissions", headers=t_headers)
    assert subs_resp.status_code == 200, subs_resp.text
    subs_items = subs_resp.json()["items"]
    assert len(subs_items) == 1
    s_item = subs_items[0]
    assert s_item["id"] == sub_id
    assert s_item["roll_number"] == first["roll_number"]
    assert s_item["student_display_name"] == first["display_name"]
    assert s_item["page_count"] == 1
    assert s_item["mapped_answer_count"] == 0
    assert s_item["unresolved_answer_count"] == 0
    assert s_item["total_answer_count"] == 0

    # EXT-02: GET /v1/inbox returns global inbox with exam metadata + ai_status
    inbox_resp = await client.get("/v1/inbox", headers=t_headers)
    assert inbox_resp.status_code == 200, inbox_resp.text
    inbox_data = inbox_resp.json()
    assert inbox_data["ai_status"]["groq_model"]
    assert any(it["submission_id"] == sub_id and it["id"] == sub_id for it in inbox_data["items"])
    matched = next(it for it in inbox_data["items"] if it["id"] == sub_id)
    assert matched["exam_title"] == "EXT Integration Midterm"
    assert matched["subject_code"] == cls["subject_code"]
    assert matched["class_name"] == cls["class_name"]
    assert matched["roll_number"] == first["roll_number"]
    assert matched["student_display_name"] == first["display_name"]
    assert matched["page_count"] == 1

    # State filter works
    empty_approved = await client.get("/v1/inbox?state=APPROVED", headers=t_headers)
    assert empty_approved.status_code == 200
    assert all(it["id"] != sub_id for it in empty_approved.json()["items"])

    # Unassigned teacher sees empty inbox
    other_inbox = await client.get("/v1/inbox", headers=other_headers)
    assert other_inbox.status_code == 200
    assert other_inbox.json()["items"] == []


async def test_ext03_ext04_question_banks_list_and_writing_samples_history(
    client: httpx.AsyncClient,
    admin_auth: dict,
    teacher_auth: dict,
):
    """EXT-03 GET /v1/question-banks and EXT-04 GET /v1/students/{id}/writing-samples."""
    t_headers = auth_headers(teacher_auth["access_token"])
    a_headers = auth_headers(admin_auth["access_token"])

    other_t = await client.post(
        "/v1/admin/teachers",
        headers=a_headers,
        json={
            "email": "other.ext0304@demo.school",
            "full_name": "Other Ext Teacher",
            "password": "OtherExt0304!Password",
            "role": "TEACHER",
            "reason": "Owner isolation test setup",
        },
    )
    assert other_t.status_code == 201
    other_auth = await login_user(client, "other.ext0304@demo.school", "OtherExt0304!Password")
    other_headers = auth_headers(other_auth["access_token"])

    me = await client.get("/v1/me", headers=t_headers)
    assert me.status_code == 200
    cls = me.json()["classes"][0]

    # EXT-03: Create Question Bank & list via GET /v1/question-banks
    qb_media = await _upload_ready_png(
        client, teacher_auth["access_token"], purpose="QUESTION_BANK_FILE"
    )
    bank_resp = await client.post(
        "/v1/question-banks",
        headers=t_headers,
        json={
            "subject_id": cls["subject_id"],
            "title": "EXT03 Mechanics Bank",
            "media_ids": [qb_media],
            "source_types": ["SCAN_IMAGE"],
        },
    )
    assert bank_resp.status_code == 201, bank_resp.text
    bank_id = bank_resp.json()["id"]

    list_banks = await client.get("/v1/question-banks", headers=t_headers)
    assert list_banks.status_code == 200, list_banks.text
    b_items = list_banks.json()["items"]
    assert any(b["id"] == bank_id for b in b_items)
    mine = next(b for b in b_items if b["id"] == bank_id)
    assert mine["title"] == "EXT03 Mechanics Bank"
    assert mine["status"] == "UPLOADED"
    assert mine["is_saved"] is False
    assert mine["file_count"] == 1
    assert mine["question_count"] == 0

    saved_only = await client.get("/v1/question-banks?is_saved=true", headers=t_headers)
    assert saved_only.status_code == 200
    assert saved_only.json()["items"] == []

    # Owner RBAC: another non-admin teacher cannot list Teacher A's private bank
    other_banks = await client.get("/v1/question-banks", headers=other_headers)
    assert other_banks.status_code == 200
    assert other_banks.json()["items"] == []

    # EXT-04: Student writing sample history with access_url & active job_id
    students_resp = await client.get(
        f"/v1/classes/{cls['class_id']}/students", headers=t_headers
    )
    assert students_resp.status_code == 200
    student_id = students_resp.json()["items"][0]["student_id"]

    ws_media = await _upload_ready_png(
        client, teacher_auth["access_token"], purpose="WRITING_SAMPLE"
    )
    ws_create = await client.post(
        f"/v1/students/{student_id}/writing-samples",
        headers=t_headers,
        json={"prompt_text": "Write two sentences.", "media_id": ws_media},
    )
    assert ws_create.status_code == 202, ws_create.text
    ws_id = ws_create.json()["id"]
    ws_job_id = ws_create.json()["job_id"]

    ws_list = await client.get(
        f"/v1/students/{student_id}/writing-samples", headers=t_headers
    )
    assert ws_list.status_code == 200, ws_list.text
    samples = ws_list.json()
    assert isinstance(samples, list)
    assert len(samples) == 1
    assert samples[0]["id"] == ws_id
    assert samples[0]["job_id"] == ws_job_id
    assert samples[0]["access_url"] and samples[0]["access_url"].startswith("/v1/storage/local/")
    assert samples[0]["is_verified"] is False

    verified_only = await client.get(
        f"/v1/students/{student_id}/writing-samples?is_verified=true", headers=t_headers
    )
    assert verified_only.status_code == 200
    assert verified_only.json() == []

    # Class RBAC: unassigned teacher gets 403
    ws_forbidden = await client.get(
        f"/v1/students/{student_id}/writing-samples", headers=other_headers
    )
    assert ws_forbidden.status_code == 403
