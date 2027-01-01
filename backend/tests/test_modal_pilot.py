"""Exercise Folio's real start and claim endpoints without external services."""
from uuid import UUID, uuid4

import httpx
import pytest
from sqlalchemy import select
from pydantic import ValidationError

from backend.app.config import Settings
from backend.app.db.models import ExamRoster, Worker
from backend.app.services import modal_launch
from backend.app.services.job_service import enqueue_job
from backend.tests.conftest import auth_headers
from backend.tests.test_m4_m5_submissions_grading_release import (
    _create_and_publish_exam, _get_class_and_subject, _upload_ready_png,
)
from shared.schemas import TargetQueue, TaskKind


def test_credentials_stay_out_of_manifests():
    cfg = Settings(MODAL_PROXY_SECRET="private-value")
    assert "private-value" not in repr(cfg) + str(cfg.model_dump()) + str(cfg.worker_env())
    with pytest.raises(ValidationError):
        Settings(MODAL_PILOT_URL="https://example.modal.run.attacker.example")


@pytest.mark.anyio
@pytest.mark.parametrize("timeout", [False, True])
async def test_scoped_one_shot(client, teacher_auth, db_session, test_settings, monkeypatch, timeout):
    cfg = test_settings
    cfg.MODAL_PILOT_URL = "https://test.modal.run"
    token = teacher_auth["access_token"]
    headers = auth_headers(token)
    start = "/v1/ai/start"
    assert (await client.post(start, headers=headers)).status_code == 503
    cls, subject = await _get_class_and_subject(client, token)
    pub = await _create_and_publish_exam(
        client, token, class_id=cls, subject_id=subject, title="Pilot",
        total_marks="2.0", questions=[dict(label="Q1", prompt_text="What is 1+1?", reference_text="2",
        max_marks="2.0", criteria=[{"id": "c1", "description": "Correct", "max_marks": "2.0"}])])
    cfg.MODAL_PILOT_EXAM_ID = UUID(pub["exam"]["id"])
    cfg.MODAL_PROXY_KEY, cfg.MODAL_PROXY_SECRET = "key", "secret"
    worker = await db_session.scalar(select(Worker))
    await enqueue_job(db_session, school_id=worker.school_id, kind=TaskKind.OCR_HANDWRITING,
        target_queue=TargetQueue.KAGGLE_GPU, idempotency_key=str(uuid4()), priority=999,
        target_entity_type="answers", target_entity_id=uuid4(), commit=True)
    assert (await client.post(f"{start}?exam_id={uuid4()}", headers=headers)).status_code == 403
    assert (await client.post(start, headers=headers)).status_code == 409
    student = await db_session.scalar(select(ExamRoster).where(
        ExamRoster.exam_version_id == UUID(pub["exam_version"]["id"])))
    media = await _upload_ready_png(client, token)
    resp = await client.post(f"/v1/exams/{cfg.MODAL_PILOT_EXAM_ID}/submissions", headers=headers,
                             json={"exam_roster_id": str(student.id)})
    sub = "/v1/submissions/" + resp.json()["id"]
    assert (await client.put(sub + "/pages", headers=headers, json={"media_ids": [media]})).is_success
    assert (await client.post(sub + "/process", headers=headers, json={})).status_code == 202
    calls = []

    async def trigger(settings, session):
        calls.append(session)
        if timeout:
            raise httpx.ReadTimeout(session)

    monkeypatch.setattr(modal_launch, "_trigger", trigger)
    resp = await client.post(start, headers=headers)
    assert resp.status_code == (503 if timeout else 202), resp.text
    assert (await client.post(start, headers=headers)).status_code == 409
    assert len(calls) == 1 and calls[0].startswith("folio_run_") and calls[0] not in resp.text
    status = (await client.get("/v1/ai/status", headers=headers)).json()
    assert status["launch_state"] == ("failed" if timeout else "requested")
    check = "/v1/worker/modal-ready"
    assert (await client.get(check, headers=auth_headers(cfg.WORKER_TOKEN))).status_code == 403
    run = auth_headers(calls[0])
    assert (await client.get(check, headers=run)).status_code == 204
    payload = {"worker_id": "pilot", "skills": ["OCR_HANDWRITING", "MAP_SUBMISSION_PAGES"]}
    claim = "/v1/worker/jobs/claim"
    assert (await client.post(claim, headers=run, json={**payload, "skills": []})).status_code == 403
    result = await client.post(claim, headers=run, json=payload)
    assert result.status_code == 200 and result.json()["kind"] == "MAP_SUBMISSION_PAGES"
    assert (await client.post(claim, headers=run, json=payload)).status_code == 204


def test_gateway_rejects_unknown_and_duplicate_sessions(monkeypatch):
    from fastapi import HTTPException
    from unittest.mock import Mock
    from modal_pilot.dispatch import dispatch

    guard = Mock()
    guard.put.side_effect = [True, False]
    process = Mock()
    origin = "https://folio.example"
    get = Mock(side_effect=[httpx.Response(401), httpx.Response(204), httpx.Response(204)])
    monkeypatch.setattr(httpx, "get", get)
    payload = {"session": "folio_run_" + "a"*43, "origin": "https://untrusted.example"}
    for invalid in [{}, {"session": "permanent"}, payload]:
        with pytest.raises(HTTPException) as exc:
            dispatch(invalid, origin, guard, process)
        assert exc.value.status_code == 403
    guard.put.assert_not_called()
    assert dispatch(payload, origin, guard, process) == {"accepted": True}
    with pytest.raises(HTTPException) as exc:
        dispatch(payload, origin, guard, process)
    assert exc.value.status_code == 409
    assert all(c.args == (origin + "/v1/worker/modal-ready",) and c.kwargs["follow_redirects"] is False
               for c in get.call_args_list)
    process.spawn.assert_called_once_with(session=payload["session"])


@pytest.mark.anyio
async def test_no_redirect_of_run_credential(test_settings, monkeypatch):
    cfg = test_settings
    cfg.MODAL_PILOT_URL = "https://test.modal.run"
    cfg.MODAL_PROXY_KEY, cfg.MODAL_PROXY_SECRET = "wk-test", "ws-test"
    calls = []

    def handler(req):
        calls.append(req)
        return httpx.Response(307, headers={"Location": "https://untrusted.example"})

    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(handler), **kw))
    with pytest.raises(ValueError):
        await modal_launch._trigger(cfg, "session")
    assert len(calls) == 1
    assert calls[0].headers["Modal-Secret"] == "ws-test"
    assert calls[0].headers["Modal-Key"] == "wk-test"
