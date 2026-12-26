"""Milestone M4-M5 tests: T04 multi-page/NEEDS_INPUT, T05 stale drafts & If-Match 412, T06 Groq anonymized grading & fallback, T07 choice groups, manual takeover, reopen, immutable releases & formula-safe CSV."""

from __future__ import annotations

import asyncio
import csv
import io
import json
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.config import Settings
from backend.app.db.models import AIJob, Answer, Exam, ExamRoster, GradeDraft, ResultRelease, Submission
from backend.app.main import create_app
from backend.app.services.groq_client import GroqClient
from backend.tests.conftest import auth_headers, login_user, make_png_bytes
from shared.schemas import (
    FORBIDDEN_LIVE_GRADING_FIELDS,
    JobStatus,
    LiveGradingRequest,
    MappingStatus,
    RubricCriterionDef,
    SubmissionState,
    TaskKind,
)
from worker.worker_kaggle import KaggleWorkerRunner

pytestmark = pytest.mark.anyio


class _AsyncClientBridgeTransport(httpx.BaseTransport):
    """Sync httpx.BaseTransport bridging requests to AsyncClient on the test event loop."""

    def __init__(self, async_client: httpx.AsyncClient) -> None:
        self._async_client = async_client
        self._loop = asyncio.get_running_loop()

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

        # The worker heartbeat uses a dedicated Thread outside AnyIO's pool.
        return asyncio.run_coroutine_threadsafe(_forward(), self._loop).result(timeout=60)


async def _upload_ready_png(
    client: httpx.AsyncClient,
    token: str,
    *,
    purpose: str = "SUBMISSION_PAGE",
    png_bytes: bytes | None = None,
) -> str:
    data = png_bytes or make_png_bytes(120, 160)
    pre = await client.post(
        "/v1/uploads/presign",
        headers=auth_headers(token),
        json={
            "purpose": purpose,
            "mime_type": "image/png",
            "size_bytes": len(data),
        },
    )
    assert pre.status_code == 201, pre.text
    media_id = pre.json()["media_id"]
    upload_url = pre.json()["upload_url"]

    put_resp = await client.put(
        upload_url,
        content=data,
        headers={"Content-Type": "image/png"},
    )
    assert put_resp.status_code in (200, 201, 204), put_resp.text

    conf = await client.post(
        f"/v1/uploads/{media_id}/confirm",
        headers=auth_headers(token),
    )
    assert conf.status_code == 200, conf.text
    assert conf.json()["lifecycle_state"] == "READY"
    return media_id


async def _get_class_and_subject(client: httpx.AsyncClient, token: str) -> tuple[str, str]:
    me = await client.get("/v1/me", headers=auth_headers(token))
    assert me.status_code == 200, me.text
    cls = me.json()["classes"][0]
    return cls["class_id"], cls["subject_id"]


async def _create_and_publish_exam(
    client: httpx.AsyncClient,
    token: str,
    *,
    class_id: str,
    subject_id: str,
    title: str,
    total_marks: str,
    capture_mode: str = "ORDINARY_PAPER",
    questions: list[dict[str, Any]],
) -> dict[str, Any]:
    exam_resp = await client.post(
        "/v1/exams",
        headers=auth_headers(token),
        json={
            "class_id": class_id,
            "subject_id": subject_id,
            "title": title,
            "capture_mode": capture_mode,
            "total_marks": total_marks,
        },
    )
    assert exam_resp.status_code == 201, exam_resp.text
    exam_id = exam_resp.json()["id"]

    for q in questions:
        q_resp = await client.post(
            f"/v1/exams/{exam_id}/questions",
            headers=auth_headers(token),
            json={
                "label": q["label"],
                "prompt_text": q["prompt_text"],
                "max_marks": q["max_marks"],
                "mark_step": q.get("mark_step", "0.5"),
                "choice_group_code": q.get("choice_group_code"),
                "choice_group_required_count": q.get("choice_group_required_count"),
                "is_required": q.get("is_required"),
            },
        )
        assert q_resp.status_code == 201, q_resp.text
        qid = q_resp.json()["source_question_id"]

        put_key = await client.put(
            f"/v1/questions/{qid}/answer-key",
            headers=auth_headers(token),
            json={
                "source": "TEACHER_TYPED",
                "reference_text": q["reference_text"],
                "criteria": q["criteria"],
            },
        )
        assert put_key.status_code == 201, put_key.text
        key_id = put_key.json()["id"]
        app_key = await client.post(
            f"/v1/answer-keys/{key_id}/approve",
            headers=auth_headers(token),
        )
        assert app_key.status_code == 200, app_key.text

    pub = await client.post(
        f"/v1/exams/{exam_id}/publish",
        headers=auth_headers(token),
        json={},
    )
    assert pub.status_code == 200, pub.text
    return pub.json()


async def _run_worker_until_idle(
    client: httpx.AsyncClient,
    worker_token: str,
    *,
    max_jobs: int = 20,
) -> int:
    import anyio

    from worker.worker_kaggle import ALL_WORKER_SKILLS

    transport = _AsyncClientBridgeTransport(client)
    sync_client = httpx.Client(transport=transport, base_url="http://testserver")
    runner = KaggleWorkerRunner(
        backend_url="http://testserver",
        worker_id="test-m4-m5-worker",
        worker_token=worker_token,
        skills=list(ALL_WORKER_SKILLS),
        use_gpu=False,
        allow_fake_engine=True,
        http_client=sync_client,
    )

    def _drain() -> int:
        count = 0
        while count < max_jobs and runner.run_once():
            count += 1
        return count

    try:
        return await anyio.to_thread.run_sync(_drain)
    finally:
        runner.close()
        sync_client.close()


async def test_t04_multipage_q3_before_q1_needs_input_cross_sub_span_and_approval_gate(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    teacher_auth: dict,
    test_settings: Settings,
):
    """T04: Q3 before Q1 split across pages 1 & 2, Q2 POTENTIALLY_BLANK -> NEEDS_INPUT blocks approval until resolved."""
    token = teacher_auth["access_token"]
    class_id, subject_id = await _get_class_and_subject(client, token)

    pub = await _create_and_publish_exam(
        client,
        token,
        class_id=class_id,
        subject_id=subject_id,
        title="T04 Ordinary Paper Physics",
        total_marks="8.0",
        capture_mode="ORDINARY_PAPER",
        questions=[
            {
                "label": "Q1",
                "prompt_text": "State Newton's first law.",
                "max_marks": "2.0",
                "reference_text": "An object remains at rest or uniform motion unless acted on by net force.",
                "criteria": [{"id": "c1", "description": "Inertia principle", "max_marks": "2.0"}],
            },
            {
                "label": "Q2",
                "prompt_text": "Define acceleration.",
                "max_marks": "2.0",
                "reference_text": "Rate of change of velocity with respect to time.",
                "criteria": [{"id": "c1", "description": "Definition", "max_marks": "2.0"}],
            },
            {
                "label": "Q3",
                "prompt_text": "Derive work-energy theorem.",
                "max_marks": "4.0",
                "reference_text": "Net work equals change in kinetic energy.",
                "criteria": [{"id": "c1", "description": "Derivation", "max_marks": "4.0"}],
            },
        ],
    )
    exam_id = pub["exam"]["id"]
    exam_ver_id = UUID(pub["exam_version"]["id"])

    rosters = list(
        (
            await db_session.scalars(
                select(ExamRoster)
                .where(ExamRoster.exam_version_id == exam_ver_id)
                .order_by(ExamRoster.roll_number.asc())
            )
        ).all()
    )
    assert len(rosters) >= 2
    roster_1 = rosters[0]
    roster_2 = rosters[1]

    # Create submission 1 with Idempotency-Key replay check
    sub1_resp = await client.post(
        f"/v1/exams/{exam_id}/submissions",
        headers={**auth_headers(token), "Idempotency-Key": "sub-create-r1"},
        json={"exam_roster_id": str(roster_1.id)},
    )
    assert sub1_resp.status_code == 201, sub1_resp.text
    sub1_replay = await client.post(
        f"/v1/exams/{exam_id}/submissions",
        headers={**auth_headers(token), "Idempotency-Key": "sub-create-r1"},
        json={"exam_roster_id": str(roster_1.id)},
    )
    assert sub1_replay.status_code == 201
    assert sub1_replay.json()["id"] == sub1_resp.json()["id"]
    sub1_id = sub1_resp.json()["id"]

    # Exam state transitioned PUBLISHED -> MARKING
    exam_after = await client.get(f"/v1/exams/{exam_id}", headers=auth_headers(token))
    assert exam_after.status_code == 200
    assert exam_after.json()["state"] == "MARKING"

    # Also create submission 2 with a page to test cross-submission span rejection (422)
    sub2_resp = await client.post(
        f"/v1/exams/{exam_id}/submissions",
        headers=auth_headers(token),
        json={"exam_roster_id": str(roster_2.id)},
    )
    assert sub2_resp.status_code == 201
    sub2_id = sub2_resp.json()["id"]
    other_media = await _upload_ready_png(client, token, png_bytes=make_png_bytes(80, 80, (50, 50, 50)))
    sub2_pages = await client.put(
        f"/v1/submissions/{sub2_id}/pages",
        headers=auth_headers(token),
        json={"media_ids": [other_media]},
    )
    assert sub2_pages.status_code == 200
    foreign_page_id = sub2_pages.json()[0]["id"]

    # Upload 2 pages for submission 1 and process via worker HTTP loop
    m1 = await _upload_ready_png(client, token, png_bytes=make_png_bytes(100, 140, (10, 20, 30)))
    m2 = await _upload_ready_png(client, token, png_bytes=make_png_bytes(100, 140, (40, 50, 60)))
    attach_resp = await client.put(
        f"/v1/submissions/{sub1_id}/pages",
        headers=auth_headers(token),
        json={"media_ids": [m1, m2]},
    )
    assert attach_resp.status_code == 200, attach_resp.text
    pages = attach_resp.json()
    assert [p["page_number"] for p in pages] == [1, 2]

    proc_resp = await client.post(
        f"/v1/submissions/{sub1_id}/process",
        headers={**auth_headers(token), "Idempotency-Key": "proc-sub1"},
        json={
            "ocr_texts": {
                "1": "Q3: Work done equals integral of force dot displacement.\nQ1: An object remains at rest unless acted on by net force.",
                "2": "Q3 continued: Integrating F = ma yields change in kinetic energy.",
            }
        },
    )
    assert proc_resp.status_code == 202, proc_resp.text
    assert proc_resp.json()["state"] == "PROCESSING"
    assert len(proc_resp.json()["job_ids"]) == 1

    # Idempotent replay on /process returns exact same job_id
    proc_replay = await client.post(
        f"/v1/submissions/{sub1_id}/process",
        headers={**auth_headers(token), "Idempotency-Key": "proc-sub1"},
        json={
            "ocr_texts": {
                "1": "Q3: Work done equals integral of force dot displacement.\nQ1: An object remains at rest unless acted on by net force.",
                "2": "Q3 continued: Integrating F = ma yields change in kinetic energy.",
            }
        },
    )
    assert proc_replay.status_code == 202
    assert proc_replay.json()["job_ids"] == proc_resp.json()["job_ids"]

    # Execute MAP_SUBMISSION_PAGES + spawned OCR_HANDWRITING jobs via HTTP worker loop
    ran = await _run_worker_until_idle(client, test_settings.WORKER_TOKEN)
    assert ran >= 3  # 1 MAP_SUBMISSION_PAGES + 2 OCR_HANDWRITING (Q1 and Q3)

    detail_resp = await client.get(f"/v1/submissions/{sub1_id}", headers=auth_headers(token))
    assert detail_resp.status_code == 200, detail_resp.text
    detail = detail_resp.json()
    assert detail["state"] == "NEEDS_INPUT"
    assert detail_resp.headers.get("ETag") == f'"{detail["etag"]}"'
    assert all(p["access_url"] for p in detail["pages"])

    by_label = {a["question_label"]: a for a in detail["answers"]}
    assert by_label["Q1"]["mapping_status"] == "MAPPED"
    assert len(by_label["Q1"]["spans"]) == 1
    assert len(by_label["Q1"]["revisions"]) == 1

    assert by_label["Q3"]["mapping_status"] == "MAPPED"
    q3_spans = by_label["Q3"]["spans"]
    assert len(q3_spans) == 2
    assert [s["span_order"] for s in q3_spans] == [1, 2]
    assert q3_spans[0]["page_id"] == pages[0]["id"]
    assert q3_spans[1]["page_id"] == pages[1]["id"]
    assert len(by_label["Q3"]["revisions"]) == 1

    q2 = by_label["Q2"]
    assert q2["mapping_status"] == "POTENTIALLY_BLANK"
    assert q2["spans"] == []

    # Approval blocked while submission is NEEDS_INPUT / Q2 is POTENTIALLY_BLANK
    blocked_app = await client.post(
        f"/v1/submissions/{sub1_id}/approve",
        headers={**auth_headers(token), "If-Match": f'"{detail["etag"]}"'},
        json={},
    )
    assert blocked_app.status_code in (409, 422), blocked_app.text

    # Cross-submission page_id in PATCH /answers/{id}/spans must be rejected (422)
    cross_span = await client.patch(
        f"/v1/answers/{q2['id']}/spans",
        headers={**auth_headers(token), "If-Match": f'"{q2["etag"]}"'},
        json={
            "mapping_status": "MAPPED",
            "spans": [
                {
                    "page_id": foreign_page_id,
                    "span_order": 1,
                    "norm_bbox": {"x": 0.1, "y": 0.1, "w": 0.8, "h": 0.3},
                }
            ],
        },
    )
    assert cross_span.status_code == 422, cross_span.text

    # Stale If-Match on /spans -> 412
    stale_span = await client.patch(
        f"/v1/answers/{q2['id']}/spans",
        headers={**auth_headers(token), "If-Match": '"999"'},
        json={"mapping_status": "CONFIRMED_BLANK", "spans": []},
    )
    assert stale_span.status_code == 412

    # Teacher confirms Q2 is blank -> submission moves to NEEDS_REVIEW
    resolve_q2 = await client.patch(
        f"/v1/answers/{q2['id']}/spans",
        headers={**auth_headers(token), "If-Match": f'"{q2["etag"]}"'},
        json={"mapping_status": "CONFIRMED_BLANK", "spans": []},
    )
    assert resolve_q2.status_code == 200, resolve_q2.text
    assert resolve_q2.json()["mapping_status"] == "CONFIRMED_BLANK"

    detail2 = await client.get(f"/v1/submissions/{sub1_id}", headers=auth_headers(token))
    assert detail2.status_code == 200
    assert detail2.json()["state"] == "NEEDS_REVIEW"

    # Decide all 3 questions and approve
    for lbl, marks in (("Q1", "2.0"), ("Q2", "0.0"), ("Q3", "3.5")):
        ans = {a["question_label"]: a for a in detail2.json()["answers"]}[lbl]
        dec_resp = await client.put(
            f"/v1/answers/{ans['id']}/decision",
            headers={**auth_headers(token), "If-Match": f'"{ans["etag"]}"'},
            json={"criterion_marks": [{"id": "c1", "marks": marks, "evidence": ""}]},
        )
        assert dec_resp.status_code == 200, dec_resp.text

    app_resp = await client.post(
        f"/v1/submissions/{sub1_id}/approve",
        headers={**auth_headers(token), "If-Match": f'"{detail2.json()["etag"]}"'},
        json={},
    )
    assert app_resp.status_code == 200, app_resp.text
    assert app_resp.json()["state"] == "APPROVED"
    assert app_resp.json()["total_awarded_marks"] == "5.5"


async def test_t05_t06_groq_anonymized_grading_anti_leak_validator_fallback_and_stale_drafts(
    tmp_path: Path,
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
):
    """T05 + T06: Groq anonymized rubric grading, validator rejections, anti-leak spy, worker fallback, and text edit stale invalidation."""
    db_file = tmp_path / "t05_t06.db"
    storage_dir = tmp_path / "t05_t06_storage"
    storage_dir.mkdir(parents=True, exist_ok=True)
    cfg = test_settings.model_copy(
        update={
            "DATABASE_URL": f"sqlite+aiosqlite:///{db_file.as_posix()}",
            "LOCAL_STORAGE_DIR": str(storage_dir),
            "CLOUD_AI_ENABLED": True,
            "GROQ_API_KEY": "gsk_test_dummy_secret_do_not_log",
            "GROQ_MODEL": "llama-3.3-70b-versatile",
        }
    )

    app = create_app(settings_override=cfg)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            teacher = await login_user(client, "teacher@demo.school", cfg.SEED_TEACHER_PASSWORD)
            token = teacher["access_token"]
            class_id, subject_id = await _get_class_and_subject(client, token)

            pub = await _create_and_publish_exam(
                client,
                token,
                class_id=class_id,
                subject_id=subject_id,
                title="T06 Biology Midterm",
                total_marks="4.0",
                questions=[
                    {
                        "label": "Q1",
                        "prompt_text": "Explain osmosis in plant cells.",
                        "max_marks": "4.0",
                        "mark_step": "0.5",
                        "reference_text": "Water moves across a semipermeable membrane from high to low water potential.",
                        "criteria": [
                            {"id": "c1", "description": "Semipermeable membrane", "max_marks": "2.0"},
                            {"id": "c2", "description": "Water potential gradient", "max_marks": "2.0"},
                        ],
                    }
                ],
            )
            exam_id = pub["exam"]["id"]
            exam_ver_id = UUID(pub["exam_version"]["id"])

            async with app.state.session_maker() as s:
                roster = await s.scalar(
                    select(ExamRoster)
                    .where(ExamRoster.exam_version_id == exam_ver_id)
                    .order_by(ExamRoster.roll_number.asc())
                    .limit(1)
                )
                assert roster is not None

            sub_resp = await client.post(
                f"/v1/exams/{exam_id}/submissions",
                headers=auth_headers(token),
                json={"exam_roster_id": str(roster.id)},
            )
            assert sub_resp.status_code == 201
            sub_id = sub_resp.json()["id"]

            man_resp = await client.post(
                f"/v1/submissions/{sub_id}/manual",
                headers=auth_headers(token),
                json={"reason": "Prepare manual answer revision"},
            )
            assert man_resp.status_code == 200

            detail = (await client.get(f"/v1/submissions/{sub_id}", headers=auth_headers(token))).json()
            q1 = detail["answers"][0]
            q1_id = q1["id"]

            transcript_v1 = (
                "Osmosis is water movement across a semipermeable membrane "
                "from high water potential to low water potential."
            )
            txt_resp = await client.patch(
                f"/v1/answers/{q1_id}/text",
                headers={**auth_headers(token), "If-Match": f'"{q1["etag"]}"'},
                json={"transcript_text": transcript_v1, "edit_reason": "Verified transcript"},
            )
            assert txt_resp.status_code == 200, txt_resp.text
            assert txt_resp.json()["current_revision_num"] == 2

            # Spy on outbound Groq HTTP POST payloads (forwarding non-Groq requests to original post)
            captured_groq_payloads: list[dict[str, Any]] = []
            mock_mode = {"kind": "valid"}
            orig_async_post = httpx.AsyncClient.post

            async def _fake_httpx_post(self, url, headers=None, json=None, **kwargs):
                if "api.groq.com" not in str(url):
                    return await orig_async_post(self, url, headers=headers, json=json, **kwargs)
                captured_groq_payloads.append({"url": url, "headers": headers, "json": json})
                # Anti-leak check on serialized outbound payload
                raw_dump = __import__("json").dumps(json).lower()
                for forbidden in FORBIDDEN_LIVE_GRADING_FIELDS:
                    assert forbidden not in raw_dump
                assert "demo public school" not in raw_dump
                assert "alice" not in raw_dump
                # The expected, random answer UUID may itself contain the digits "101".
                assert roster.roll_number.lower() not in raw_dump.replace(q1_id.lower(), "")

                if mock_mode["kind"] == "rate_limit":
                    return httpx.Response(429, json={"error": "rate_limited"})
                if mock_mode["kind"] == "bad_quote":
                    content = {
                        "answer_id": q1_id,
                        "text_revision": 2,
                        "key_version": 1,
                        "criteria": [
                            {"id": "c1", "marks": "2.0", "evidence": "fabricated non verbatim quote"},
                            {"id": "c2", "marks": "1.3", "evidence": "high water potential"},
                        ],
                        "warnings": [],
                        "ai_confidence": 0.7,
                        "reasoning": "Invalid quote and step",
                    }
                    return httpx.Response(
                        200,
                        json={"choices": [{"message": {"content": __import__("json").dumps(content)}}]},
                    )
                if mock_mode["kind"] == "over_cap":
                    content = {
                        "answer_id": q1_id,
                        "text_revision": 2,
                        "key_version": 1,
                        "criteria": [
                            {"id": "c1", "marks": "3.0", "evidence": "semipermeable membrane"},
                            {"id": "c2", "marks": "2.0", "evidence": "high water potential"},
                        ],
                        "warnings": [],
                        "ai_confidence": 0.8,
                        "reasoning": "Over cap",
                    }
                    return httpx.Response(
                        200,
                        json={"choices": [{"message": {"content": __import__("json").dumps(content)}}]},
                    )

                content = {
                    "answer_id": q1_id,
                    "text_revision": 2,
                    "key_version": 1,
                    "criteria": [
                        {"id": "c1", "marks": "2.0", "evidence": "semipermeable membrane"},
                        {"id": "c2", "marks": "1.5", "evidence": "high water potential to low water potential"},
                    ],
                    "warnings": [],
                    "ai_confidence": 0.92,
                    "reasoning": "Strong understanding.",
                }
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": __import__("json").dumps(content)}}]},
                )

            monkeypatch.setattr(httpx.AsyncClient, "post", _fake_httpx_post)

            # 1) Valid anonymized Groq grading
            g_ok = await client.post(
                f"/v1/answers/{q1_id}/grade",
                headers=auth_headers(token),
                json={},
            )
            assert g_ok.status_code == 200, g_ok.text
            assert g_ok.json()["mode"] == "inline_groq"
            draft_valid = g_ok.json()["draft"]
            assert draft_valid["validation_status"] == "VALID"
            assert draft_valid["raw_total"] == "3.5"
            assert draft_valid["is_stale"] is False
            assert len(captured_groq_payloads) == 1

            # 2) Non-verbatim quote & non-0.5-step -> stored as REJECTED_FALLBACK
            mock_mode["kind"] = "bad_quote"
            g_bad = await client.post(
                f"/v1/answers/{q1_id}/grade",
                headers=auth_headers(token),
                json={},
            )
            assert g_bad.status_code == 200, g_bad.text
            assert g_bad.json()["draft"]["validation_status"] == "REJECTED_FALLBACK"
            reasons_joined = " ".join(g_bad.json()["draft"]["rejection_reasons"]).lower()
            assert "verbatim" in reasons_joined
            assert "mark_step" in reasons_joined

            # 3) Over-cap score -> REJECTED_FALLBACK
            mock_mode["kind"] = "over_cap"
            g_cap = await client.post(
                f"/v1/answers/{q1_id}/grade",
                headers=auth_headers(token),
                json={},
            )
            assert g_cap.status_code == 200
            assert g_cap.json()["draft"]["validation_status"] == "REJECTED_FALLBACK"

            # 4) Groq HTTP 429 -> seamless fallback to KAGGLE_GPU job (202)
            mock_mode["kind"] = "rate_limit"
            g_fb = await client.post(
                f"/v1/answers/{q1_id}/grade",
                headers=auth_headers(token),
                json={},
            )
            assert g_fb.status_code == 202, g_fb.text
            assert g_fb.json()["mode"] == "queued_worker"
            job_id = UUID(g_fb.json()["job_id"])

            async with app.state.session_maker() as s:
                job_row = await s.scalar(select(AIJob).where(AIJob.id == job_id))
                assert job_row is not None
                job_dump = json.dumps(job_row.payload_json).lower()
                for forbidden in FORBIDDEN_LIVE_GRADING_FIELDS:
                    assert forbidden not in job_dump

            ran = await _run_worker_until_idle(client, cfg.WORKER_TOKEN)
            assert ran == 1

            # Verify worker GRADE_ANSWER stored VALID GradeDraft
            after_worker = (
                await client.get(f"/v1/submissions/{sub_id}", headers=auth_headers(token))
            ).json()["answers"][0]
            latest_worker_draft = after_worker["drafts"][-1]
            assert latest_worker_draft["validation_status"] == "VALID"
            assert latest_worker_draft["is_stale"] is False

            # T05: Stale If-Match on /text -> 412; valid /text edit marks all drafts is_stale=True & clears current decision
            dec_before = await client.put(
                f"/v1/answers/{q1_id}/decision",
                headers={**auth_headers(token), "If-Match": f'"{after_worker["etag"]}"'},
                json={
                    "criterion_marks": [
                        {"id": "c1", "marks": "2.0", "evidence": "semipermeable membrane"},
                        {"id": "c2", "marks": "2.0", "evidence": "high water potential"},
                    ]
                },
            )
            assert dec_before.status_code == 200, dec_before.text
            new_etag = int(dec_before.headers["ETag"].strip('"'))

            stale_edit = await client.patch(
                f"/v1/answers/{q1_id}/text",
                headers={**auth_headers(token), "If-Match": f'"{new_etag - 1}"'},
                json={"transcript_text": "Stale attempt"},
            )
            assert stale_edit.status_code == 412

            edit_ok = await client.patch(
                f"/v1/answers/{q1_id}/text",
                headers={**auth_headers(token), "If-Match": f'"{new_etag}"'},
                json={
                    "transcript_text": transcript_v1 + " Edited by teacher.",
                    "edit_reason": "T05 verification",
                },
            )
            assert edit_ok.status_code == 200, edit_ok.text
            edited_ans = edit_ok.json()
            assert edited_ans["current_revision_num"] == 3
            assert edited_ans["current_decision_id"] is None
            assert all(d["is_stale"] is True for d in edited_ans["drafts"])
            assert all(d["is_current"] is False for d in edited_ans["decisions"])

            # Direct GroqClient anti-leak guard test: passing student PII in prompt raises ValueError before HTTP
            gc = GroqClient(cfg)
            bad_req = LiveGradingRequest(
                answer_id=q1_id,
                text_revision=3,
                key_version=1,
                question_label="Q1",
                question_text="Explain osmosis for Alice Confidential",
                reference_answer="Water moves.",
                max_marks="4.0",
                mark_step="0.5",
                transcript_text="Water moves.",
                criteria=[RubricCriterionDef(id="c1", description="Concept", max_marks="4.0")],
            )
            with pytest.raises(ValueError, match="Forbidden PII"):
                await gc.grade_answer(bad_req, forbidden_values=["Alice Confidential"])


async def test_t07_choice_group_manual_takeover_reopen_immutable_release_and_formula_safe_csv(
    client: httpx.AsyncClient,
    admin_auth: dict,
    teacher_auth: dict,
    db_session: AsyncSession,
):
    """T07: Attempt 2 of 3 choice group, manual takeover cancels active jobs, override_reason, absent/excluded, reopen rev 2, immutable rev 1 vs rev 2, formula-safe CSV, RBAC."""
    admin_token = admin_auth["access_token"]
    token = teacher_auth["access_token"]
    class_id, subject_id = await _get_class_and_subject(client, token)

    # Create a dedicated class + students with spreadsheet formula injection names
    cls_resp = await client.post(
        "/v1/classes",
        headers=auth_headers(admin_token),
        json={"name": "Class 11-CS", "division": "A", "term": "2026-T2", "academic_year": "2026"},
    )
    assert cls_resp.status_code == 201
    new_class_id = cls_resp.json()["id"]

    me = (await client.get("/v1/me", headers=auth_headers(token))).json()
    teacher_id = me["teacher"]["id"]

    assign = await client.put(
        f"/v1/classes/{new_class_id}/teachers",
        headers=auth_headers(admin_token),
        json={
            "assignments": [{"teacher_id": teacher_id, "subject_id": subject_id}],
            "reason": "Assign teacher to Class 11-CS",
        },
    )
    assert assign.status_code == 200

    # Create Teacher B (unassigned to Class 11-CS) for RBAC check
    tb_resp = await client.post(
        "/v1/admin/teachers",
        headers=auth_headers(admin_token),
        json={
            "email": "teacher_b_m5@demo.school",
            "password": "TeacherBM5!2026",
            "full_name": "Teacher B M5",
            "role": "TEACHER",
            "reason": "RBAC verification",
        },
    )
    assert tb_resp.status_code == 201
    token_b = (
        await login_user(client, "teacher_b_m5@demo.school", "TeacherBM5!2026")
    )["access_token"]

    # Enrol 3 students with formula-injection payloads in display_name
    enrol_specs = [
        ("101", "=CMD|'/C calc'!A0", "REC-F1"),
        ("102", " +1+1", "REC-F2"),
        ("103", "@SUM(A1:A2)", "REC-F3"),
    ]
    for roll, name, rec_id in enrol_specs:
        er = await client.post(
            f"/v1/classes/{new_class_id}/students",
            headers=auth_headers(token),
            json={
                "display_name": name,
                "school_record_id": rec_id,
                "roll_number": roll,
            },
        )
        assert er.status_code == 201, er.text

    # Exam: Q1 (required, 4.0) + Choice Group CG1 (Q2, Q3, Q4 each 3.0, attempt 2 of 3) => total 10.0
    pub = await _create_and_publish_exam(
        client,
        token,
        class_id=new_class_id,
        subject_id=subject_id,
        title="T07 Choice Group Exam",
        total_marks="10.0",
        questions=[
            {
                "label": "Q1",
                "prompt_text": "Required question.",
                "max_marks": "4.0",
                "reference_text": "Required key.",
                "criteria": [{"id": "c1", "description": "Core", "max_marks": "4.0"}],
                "is_required": True,
            },
            {
                "label": "Q2",
                "prompt_text": "Choice option 1.",
                "max_marks": "3.0",
                "reference_text": "Option 1 key.",
                "criteria": [{"id": "c1", "description": "Core", "max_marks": "3.0"}],
                "choice_group_code": "CG1",
                "choice_group_required_count": 2,
                "is_required": False,
            },
            {
                "label": "Q3",
                "prompt_text": "Choice option 2.",
                "max_marks": "3.0",
                "reference_text": "Option 2 key.",
                "criteria": [{"id": "c1", "description": "Core", "max_marks": "3.0"}],
                "choice_group_code": "CG1",
                "choice_group_required_count": 2,
                "is_required": False,
            },
            {
                "label": "Q4",
                "prompt_text": "Choice option 3.",
                "max_marks": "3.0",
                "reference_text": "Option 3 key.",
                "criteria": [{"id": "c1", "description": "Core", "max_marks": "3.0"}],
                "choice_group_code": "CG1",
                "choice_group_required_count": 2,
                "is_required": False,
            },
        ],
    )
    exam_id = pub["exam"]["id"]
    exam_ver_id = UUID(pub["exam_version"]["id"])

    rosters = list(
        (
            await db_session.scalars(
                select(ExamRoster)
                .where(ExamRoster.exam_version_id == exam_ver_id)
                .order_by(ExamRoster.roll_number.asc())
            )
        ).all()
    )
    roster_api = await client.get(f"/v1/exams/{exam_id}/roster", headers=auth_headers(token))
    assert roster_api.status_code == 200, roster_api.text
    assert [r["roll_number"] for r in roster_api.json()] == ["101", "102", "103"]
    assert (await client.get(f"/v1/exams/{exam_id}/roster", headers=auth_headers(token_b))).status_code == 403

    r101, r102, r103 = rosters[0], rosters[1], rosters[2]

    # Student 101: upload page, enqueue /process, then trigger manual takeover (offline!)
    sub_resp = await client.post(
        f"/v1/exams/{exam_id}/submissions",
        headers=auth_headers(token),
        json={"exam_roster_id": str(r101.id)},
    )
    assert sub_resp.status_code == 201
    sub_id = sub_resp.json()["id"]

    # Teacher B denied access to submission and exam results
    assert (await client.get(f"/v1/submissions/{sub_id}", headers=auth_headers(token_b))).status_code == 403

    page_media = await _upload_ready_png(client, token)
    assert (
        await client.put(
            f"/v1/submissions/{sub_id}/pages",
            headers=auth_headers(token),
            json={"media_ids": [page_media]},
        )
    ).status_code == 200

    proc = await client.post(
        f"/v1/submissions/{sub_id}/process",
        headers=auth_headers(token),
        json={},
    )
    assert proc.status_code == 202
    queued_job_id = UUID(proc.json()["job_ids"][0])

    # Manual takeover cancels active job and moves submission to NEEDS_REVIEW
    manual = await client.post(
        f"/v1/submissions/{sub_id}/manual",
        headers=auth_headers(token),
        json={"reason": "Kaggle GPU offline; grading manually"},
    )
    assert manual.status_code == 200, manual.text
    assert manual.json()["state"] == "NEEDS_REVIEW"
    assert str(queued_job_id) in manual.json()["cancelled_job_ids"]

    job_check = await db_session.scalar(select(AIJob).where(AIJob.id == queued_job_id))
    assert job_check is not None
    await db_session.refresh(job_check)
    assert job_check.status == JobStatus.CANCELLED

    detail = (await client.get(f"/v1/submissions/{sub_id}", headers=auth_headers(token))).json()
    by_lbl = {a["question_label"]: a for a in detail["answers"]}

    # Verify override_reason enforcement when a valid GradeDraft exists on Q1
    await client.patch(
        f"/v1/answers/{by_lbl['Q1']['id']}/text",
        headers={**auth_headers(token), "If-Match": f'"{by_lbl["Q1"]["etag"]}"'},
        json={"transcript_text": "Manual answer transcript"},
    )
    # Seed a VALID draft directly to verify override_reason requirement on PUT /decision
    q1_ans = await db_session.scalar(select(Answer).where(Answer.id == UUID(by_lbl["Q1"]["id"])))
    assert q1_ans is not None
    detail_refreshed = (
        await client.get(f"/v1/submissions/{sub_id}", headers=auth_headers(token))
    ).json()
    q1_ref = {a["question_label"]: a for a in detail_refreshed["answers"]}["Q1"]
    rev_id = UUID(q1_ref["revisions"][-1]["id"])
    from backend.app.db.models import AnswerKey, ExamQuestion

    eq1 = await db_session.scalar(select(ExamQuestion).where(ExamQuestion.id == q1_ans.exam_question_id))
    ak1 = await db_session.scalar(select(AnswerKey).where(AnswerKey.id == eq1.pinned_answer_key_id))
    draft = GradeDraft(
        school_id=q1_ans.school_id,
        answer_id=q1_ans.id,
        answer_revision_id=rev_id,
        answer_key_id=ak1.id,
        model_id="test-model",
        prompt_version="v1",
        criteria_json=[{"id": "c1", "marks": "3.0", "evidence": "Manual"}],
        raw_total=Decimal("3.00"),
        validation_status="VALID",
        is_stale=False,
    )
    db_session.add(draft)
    await db_session.flush()
    q1_ans.current_draft_id = draft.id
    await db_session.commit()

    q1_now = {
        a["question_label"]: a
        for a in (await client.get(f"/v1/submissions/{sub_id}", headers=auth_headers(token))).json()["answers"]
    }["Q1"]
    no_override = await client.put(
        f"/v1/answers/{q1_now['id']}/decision",
        headers={**auth_headers(token), "If-Match": f'"{q1_now["etag"]}"'},
        json={"criterion_marks": [{"id": "c1", "marks": "3.5", "evidence": ""}]},
    )
    assert no_override.status_code == 422, no_override.text

    with_override = await client.put(
        f"/v1/answers/{q1_now['id']}/decision",
        headers={**auth_headers(token), "If-Match": f'"{q1_now["etag"]}"'},
        json={
            "criterion_marks": [{"id": "c1", "marks": "3.5", "evidence": ""}],
            "override_reason": "Partial credit adjusted by teacher",
        },
    )
    assert with_override.status_code == 200, with_override.text

    # Only 1 of 3 choice-group questions marked counted -> approve MUST fail (422)
    q2_dec = await client.put(
        f"/v1/answers/{by_lbl['Q2']['id']}/decision",
        headers={**auth_headers(token), "If-Match": f'"{by_lbl["Q2"]["etag"]}"'},
        json={"criterion_marks": [{"id": "c1", "marks": "2.5", "evidence": ""}], "is_counted": True},
    )
    assert q2_dec.status_code == 200

    sub_etag = (await client.get(f"/v1/submissions/{sub_id}", headers=auth_headers(token))).json()["etag"]
    bad_cg_approve = await client.post(
        f"/v1/submissions/{sub_id}/approve",
        headers={**auth_headers(token), "If-Match": f'"{sub_etag}"'},
        json={},
    )
    assert bad_cg_approve.status_code == 422, bad_cg_approve.text

    # Mark Q3 counted (2.0) and Q4 uncounted (is_counted=False, 1.0) -> 2 of 3 counted!
    assert (
        await client.put(
            f"/v1/answers/{by_lbl['Q3']['id']}/decision",
            headers={**auth_headers(token), "If-Match": f'"{by_lbl["Q3"]["etag"]}"'},
            json={"criterion_marks": [{"id": "c1", "marks": "2.0", "evidence": ""}], "is_counted": True},
        )
    ).status_code == 200
    assert (
        await client.put(
            f"/v1/answers/{by_lbl['Q4']['id']}/decision",
            headers={**auth_headers(token), "If-Match": f'"{by_lbl["Q4"]["etag"]}"'},
            json={"criterion_marks": [{"id": "c1", "marks": "1.0", "evidence": ""}], "is_counted": False},
        )
    ).status_code == 200

    app_v1 = await client.post(
        f"/v1/submissions/{sub_id}/approve",
        headers={**auth_headers(token), "If-Match": f'"{sub_etag}"'},
        json={},
    )
    assert app_v1.status_code == 200, app_v1.text
    assert app_v1.json()["state"] == "APPROVED"
    # Total = Q1 (3.5) + Q2 (2.5) + Q3 (2.0) = 8.0 (Q4 uncounted)
    assert app_v1.json()["total_awarded_marks"] == "8.0"

    # Publishing before handling r102 and r103 fails with missing_rolls
    pub_incomplete = await client.post(
        f"/v1/exams/{exam_id}/results/publish",
        headers=auth_headers(token),
        json={},
    )
    assert pub_incomplete.status_code == 409, pub_incomplete.text
    assert set(pub_incomplete.json()["details"]["missing_rolls"]) == {"102", "103"}

    # Mark r102 ABSENT; test EXCLUDED requires exclusion_reason
    assert (
        await client.patch(
            f"/v1/exam-roster/{r102.id}",
            headers=auth_headers(token),
            json={"attendance_status": "ABSENT"},
        )
    ).status_code == 200
    assert (
        await client.patch(
            f"/v1/exam-roster/{r103.id}",
            headers=auth_headers(token),
            json={"attendance_status": "EXCLUDED"},
        )
    ).status_code == 422
    assert (
        await client.patch(
            f"/v1/exam-roster/{r103.id}",
            headers=auth_headers(token),
            json={"attendance_status": "EXCLUDED", "exclusion_reason": "Medical exemption"},
        )
    ).status_code == 200

    # Results CSV before publish -> 404
    assert (
        await client.get(f"/v1/exams/{exam_id}/results.csv", headers=auth_headers(token))
    ).status_code == 404

    # Publish release revision 1
    rel1 = await client.post(
        f"/v1/exams/{exam_id}/results/publish",
        headers={**auth_headers(token), "Idempotency-Key": "pub-rel-1"},
        json={},
    )
    assert rel1.status_code == 201, rel1.text
    assert rel1.json()["release_revision"] == 1
    assert len(rel1.json()["items"]) == 3

    exam_closed = (await client.get(f"/v1/exams/{exam_id}", headers=auth_headers(token))).json()
    assert exam_closed["state"] == "CLOSED"

    # Reopen requires non-empty reason (422) and valid If-Match (412 on stale)
    assert (
        await client.post(
            f"/v1/submissions/{sub_id}/reopen",
            headers={**auth_headers(token), "If-Match": f'"{app_v1.json()["etag"]}"'},
            json={"reason": "   "},
        )
    ).status_code == 422
    assert (
        await client.post(
            f"/v1/submissions/{sub_id}/reopen",
            headers={**auth_headers(token), "If-Match": '"999"'},
            json={"reason": "Re-checking Q3"},
        )
    ).status_code == 412

    reopen_resp = await client.post(
        f"/v1/submissions/{sub_id}/reopen",
        headers={**auth_headers(token), "If-Match": f'"{app_v1.json()["etag"]}"'},
        json={"reason": "Recounting Q3 rubric marks"},
    )
    assert reopen_resp.status_code == 201, reopen_resp.text
    sub_r2 = reopen_resp.json()
    sub_r2_id = sub_r2["id"]
    assert sub_r2["revision"] == 2
    assert sub_r2["state"] == "NEEDS_REVIEW"

    # Exam transitioned CLOSED -> MARKING
    assert (await client.get(f"/v1/exams/{exam_id}", headers=auth_headers(token))).json()["state"] == "MARKING"

    # Reopening superseded revision 1 again -> 409
    assert (
        await client.post(
            f"/v1/submissions/{sub_id}/reopen",
            headers={**auth_headers(token), "If-Match": f'"{app_v1.json()["etag"]}"'},
            json={"reason": "Duplicate reopen"},
        )
    ).status_code == 409

    # Update Q3 on revision 2 from 2.0 -> 3.0 and approve + publish release revision 2
    r2_detail = (await client.get(f"/v1/submissions/{sub_r2_id}", headers=auth_headers(token))).json()
    r2_q3 = {a["question_label"]: a for a in r2_detail["answers"]}["Q3"]
    assert (
        await client.put(
            f"/v1/answers/{r2_q3['id']}/decision",
            headers={**auth_headers(token), "If-Match": f'"{r2_q3["etag"]}"'},
            json={
                "criterion_marks": [{"id": "c1", "marks": "3.0", "evidence": ""}],
                "is_counted": True,
                "override_reason": "Found extra step on continuation",
            },
        )
    ).status_code == 200

    app_v2 = await client.post(
        f"/v1/submissions/{sub_r2_id}/approve",
        headers={**auth_headers(token), "If-Match": f'"{r2_detail["etag"]}"'},
        json={},
    )
    assert app_v2.status_code == 200
    assert app_v2.json()["total_awarded_marks"] == "9.0"

    rel2 = await client.post(
        f"/v1/exams/{exam_id}/results/publish",
        headers=auth_headers(token),
        json={},
    )
    assert rel2.status_code == 201, rel2.text
    assert rel2.json()["release_revision"] == 2
    assert rel2.json()["superseded_release_id"] == rel1.json()["id"]

    # CSV release 1 remains immutable (total_marks=8.0) and release 2 has updated total_marks=9.0
    csv_r1 = await client.get(
        f"/v1/exams/{exam_id}/results.csv?release_revision=1",
        headers=auth_headers(token),
    )
    assert csv_r1.status_code == 200
    rows_r1 = list(csv.DictReader(io.StringIO(csv_r1.text)))
    assert rows_r1[0]["total_marks"] == "8.0"
    assert rows_r1[0]["release_revision"] == "1"

    csv_r2 = await client.get(
        f"/v1/exams/{exam_id}/results.csv",
        headers=auth_headers(token),
    )
    assert csv_r2.status_code == 200
    assert csv_r2.headers["content-type"].startswith("text/csv")
    rows_r2 = list(csv.DictReader(io.StringIO(csv_r2.text)))
    assert len(rows_r2) == 3
    assert rows_r2[0]["total_marks"] == "9.0"
    assert rows_r2[0]["release_revision"] == "2"

    # Formula injection neutralization check (roster strips leading space on create -> "+1+1")
    aliases = [r["student_alias"] for r in rows_r2]
    assert aliases == ["'=CMD|'/C calc'!A0", "'+1+1", "'@SUM(A1:A2)"]
    from backend.app.services.export_service import sanitize_csv_cell

    assert sanitize_csv_cell(" +1+1") == "' +1+1"
    assert sanitize_csv_cell("-2+3") == "'-2+3"
    assert sanitize_csv_cell("\t=1+1") == "'\t=1+1"
    assert sanitize_csv_cell("\r@A") == "'\r@A"

    # Teacher B denied CSV export (403)
    assert (
        await client.get(f"/v1/exams/{exam_id}/results.csv", headers=auth_headers(token_b))
    ).status_code == 403


async def test_template_first_pagination_release_detail_and_groq_helpers(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    teacher_auth: dict,
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify TEMPLATE_FIRST alignment loop, submission cursor pagination, release detail, and GroqClient helpers."""
    import cv2
    from worker.pdf_and_template import generate_synthetic_fiducial_sheet

    token = teacher_auth["access_token"]
    class_id, subject_id = await _get_class_and_subject(client, token)

    pub = await _create_and_publish_exam(
        client,
        token,
        class_id=class_id,
        subject_id=subject_id,
        title="Template Mode Exam",
        total_marks="4.0",
        capture_mode="TEMPLATE_FIRST",
        questions=[
            {
                "label": "Q1",
                "prompt_text": "Define compiler.",
                "max_marks": "2.0",
                "reference_text": "Translates source code to machine code.",
                "criteria": [{"id": "c1", "description": "Translation", "max_marks": "2.0"}],
            },
            {
                "label": "Q2",
                "prompt_text": "Define interpreter.",
                "max_marks": "2.0",
                "reference_text": "Executes instructions directly.",
                "criteria": [{"id": "c1", "description": "Direct execution", "max_marks": "2.0"}],
            },
        ],
    )
    exam_id = pub["exam"]["id"]
    exam_ver_id = UUID(pub["exam_version"]["id"])
    tpl_boxes = pub["exam_version"]["template_layout_json"]["boxes"]

    # Synthesize a fiducial-marked sheet image matching page 1 boxes
    sheet_bgr = generate_synthetic_fiducial_sheet(
        width=800,
        height=1130,
        boxes=[b for b in tpl_boxes if b["page_number"] == 1],
        perspective_shift=(0.01, 0.01),
    )
    ok, png_buf = cv2.imencode(".png", sheet_bgr)
    assert ok
    page_media_id = await _upload_ready_png(client, token, png_bytes=png_buf.tobytes())

    rosters = list(
        (
            await db_session.scalars(
                select(ExamRoster)
                .where(ExamRoster.exam_version_id == exam_ver_id)
                .order_by(ExamRoster.roll_number.asc())
            )
        ).all()
    )
    s1 = await client.post(
        f"/v1/exams/{exam_id}/submissions",
        headers=auth_headers(token),
        json={"exam_roster_id": str(rosters[0].id)},
    )
    s2 = await client.post(
        f"/v1/exams/{exam_id}/submissions",
        headers=auth_headers(token),
        json={"exam_roster_id": str(rosters[1].id)},
    )
    assert s1.status_code == 201 and s2.status_code == 201
    sub1_id = s1.json()["id"]

    # Cursor pagination + state filter
    p1 = await client.get(
        f"/v1/exams/{exam_id}/submissions?state=UPLOADED&limit=1",
        headers=auth_headers(token),
    )
    assert p1.status_code == 200
    assert len(p1.json()["items"]) == 1
    assert p1.json()["next_cursor"] is not None

    p2 = await client.get(
        f"/v1/exams/{exam_id}/submissions?state=UPLOADED&limit=1&cursor={p1.json()['next_cursor']}",
        headers=auth_headers(token),
    )
    assert p2.status_code == 200
    assert len(p2.json()["items"]) == 1
    assert p2.json()["items"][0]["id"] != p1.json()["items"][0]["id"]

    # Attach fiducial page and process in TEMPLATE_FIRST mode
    assert (
        await client.put(
            f"/v1/submissions/{sub1_id}/pages",
            headers=auth_headers(token),
            json={"media_ids": [page_media_id]},
        )
    ).status_code == 200
    assert (
        await client.post(
            f"/v1/submissions/{sub1_id}/process",
            headers=auth_headers(token),
            json={},
        )
    ).status_code == 202

    ran = await _run_worker_until_idle(client, test_settings.WORKER_TOKEN)
    assert ran >= 3

    detail = (await client.get(f"/v1/submissions/{sub1_id}", headers=auth_headers(token))).json()
    assert detail["state"] == "NEEDS_REVIEW"
    assert detail["pages"][0]["template_alignment_json"]["aligned"] is True
    assert all(a["mapping_status"] == "MAPPED" for a in detail["answers"])

    # GroqClient helpers: disabled returns None; enabled returns structured results; 500 returns None
    disabled_client = GroqClient(test_settings.model_copy(update={"CLOUD_AI_ENABLED": False}))
    assert (
        await disabled_client.analyze_question_bank(
            title="Bank", extracted_pages=[{"page_num": 1, "text": "Q1 test"}]
        )
        is None
    )
    assert (
        await disabled_client.generate_answer_key(
            question_label="Q1",
            prompt_text="Define compiler",
            max_marks=Decimal("2.0"),
            mark_step=Decimal("0.5"),
        )
        is None
    )
    assert (
        await disabled_client.summarize_writing_profile(
            verified_samples=[{"word_count": 20}], confusion_pairs=[{"a": "o"}]
        )
        is None
    )

    enabled_cfg = test_settings.model_copy(
        update={"CLOUD_AI_ENABLED": True, "GROQ_API_KEY": "gsk_test_key"}
    )
    gc = GroqClient(enabled_cfg)
    call_idx = {"n": 0}

    async def _mock_groq(self, url, headers=None, json=None, **kwargs):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": __import__("json").dumps(
                                    {
                                        "summary": {"question_count": 1},
                                        "questions": [{"label": "Q1", "prompt_text": "Define compiler"}],
                                        "duplicate_warnings": [],
                                    }
                                )
                            }
                        }
                    ]
                },
            )
        if call_idx["n"] == 2:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": __import__("json").dumps(
                                    {
                                        "reference_text": "Translates source code.",
                                        "criteria": [
                                            {"id": "c1", "description": "Core", "max_marks": "2.0"}
                                        ],
                                        "warnings": [],
                                    }
                                )
                            }
                        }
                    ]
                },
            )
        if call_idx["n"] == 3:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": __import__("json").dumps(
                                    {"summary": "Consistent upright handwriting."}
                                )
                            }
                        }
                    ]
                },
            )
        return httpx.Response(500, json={"error": "server_error"})

    monkeypatch.setattr(httpx.AsyncClient, "post", _mock_groq)

    bank_res = await gc.analyze_question_bank(
        title="CS Bank", extracted_pages=[{"page_num": 1, "text": "Q1 Define compiler"}]
    )
    assert bank_res is not None and len(bank_res["questions"]) == 1

    key_res = await gc.generate_answer_key(
        question_label="Q1",
        prompt_text="Define compiler",
        max_marks=Decimal("2.0"),
        mark_step=Decimal("0.5"),
    )
    assert key_res is not None and key_res["criteria"][0]["max_marks"] == "2.0"

    prof_res = await gc.summarize_writing_profile(
        verified_samples=[{"word_count": 20}], confusion_pairs=[{"a": "o"}]
    )
    assert prof_res == "Consistent upright handwriting."

    assert (
        await gc.summarize_writing_profile(
            verified_samples=[{"word_count": 20}], confusion_pairs=[]
        )
        is None
    )


async def test_short_numeric_roll_not_flagged_as_pii_while_long_or_alpha_roll_is(
    db_session: AsyncSession,
):
    from backend.app.db.models import School
    from backend.app.services.grading_service import _collect_forbidden_pii_values

    school = await db_session.scalar(select(School))
    assert school is not None
    roster = await db_session.scalar(
        select(ExamRoster).where(ExamRoster.school_id == school.id)
    )
    if roster is None:
        # Build minimal roster row via existing seeded student/exam/class
        from backend.app.db.models import Enrolment, Exam, ExamVersion, SchoolClass, Subject, Teacher
        from shared.schemas import CaptureMode, ExamState

        sc = await db_session.scalar(select(SchoolClass).where(SchoolClass.school_id == school.id))
        subj = await db_session.scalar(select(Subject).where(Subject.school_id == school.id))
        teacher = await db_session.scalar(select(Teacher).where(Teacher.school_id == school.id))
        enrol = await db_session.scalar(select(Enrolment).where(Enrolment.school_id == school.id))
        assert sc is not None and subj is not None and teacher is not None and enrol is not None
        ex = Exam(
            school_id=school.id,
            class_id=sc.id,
            subject_id=subj.id,
            created_by_teacher_id=teacher.id,
            title="PII Guard Exam",
            capture_mode=CaptureMode.ORDINARY_PAPER,
            total_marks=Decimal("10.00"),
            state=ExamState.PUBLISHED,
        )
        db_session.add(ex)
        await db_session.flush()
        ev = ExamVersion(
            school_id=school.id,
            exam_id=ex.id,
            paper_revision=1,
            capture_mode=CaptureMode.ORDINARY_PAPER,
            total_marks=Decimal("10.00"),
        )
        db_session.add(ev)
        await db_session.flush()
        roster = ExamRoster(
            school_id=school.id,
            exam_version_id=ev.id,
            enrolment_id=enrol.id,
            student_id=enrol.student_id,
            roll_number="101",
        )
        db_session.add(roster)
        await db_session.flush()

    from shared.schemas import CaptureMode, SubmissionState

    sub = Submission(
        school_id=school.id,
        exam_id=roster.exam_version_id,
        exam_version_id=roster.exam_version_id,
        exam_roster_id=roster.id,
        capture_mode=CaptureMode.ORDINARY_PAPER,
        state=SubmissionState.NEEDS_REVIEW,
    )
    # 1. Short 3-digit roll_number ("101") must NOT poison numeric transcripts like "101 degrees"
    roster.roll_number = "101"
    await db_session.flush()
    vals_short = await _collect_forbidden_pii_values(db_session, school_id=school.id, sub=sub)
    assert "101" not in vals_short
    assert school.name in vals_short

    # Validating outbound prompt containing "101 degrees" succeeds without false PII leak
    gc = GroqClient(Settings(CLOUD_AI_ENABLED=False))
    req = LiveGradingRequest(
        answer_id="00000000-0000-0000-0000-000000000101",
        text_revision=1,
        key_version=1,
        question_label="Q1",
        question_text="What is the boiling point of brine?",
        reference_answer="Around 101 degrees Celsius.",
        max_marks=Decimal("2.0"),
        mark_step=Decimal("0.5"),
        transcript_text="It boils at 101 degrees due to dissolved salt.",
        criteria=[RubricCriterionDef(id="c1", description="Correct point", max_marks=Decimal("2.0"))],
    )
    assert await gc.grade_answer(req, forbidden_values=vals_short) is None  # no ValueError

    # 2. Longer numeric (>=5 digits) or alphanumeric roll_number IS still protected as PII
    roster.roll_number = "ROLL-101"
    await db_session.flush()
    vals_alpha = await _collect_forbidden_pii_values(db_session, school_id=school.id, sub=sub)
    assert "ROLL-101" in vals_alpha

    roster.roll_number = "10123"
    await db_session.flush()
    vals_long = await _collect_forbidden_pii_values(db_session, school_id=school.id, sub=sub)
    assert "10123" in vals_long
