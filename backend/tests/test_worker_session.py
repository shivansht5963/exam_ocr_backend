"""Private worker launch verification. No live credentials or compute."""
import json
import secrets
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from sqlalchemy import select, update

from backend.app.core.security import hash_token
from backend.app.db.models import School, Worker
from backend.app.services import kaggle_launch, worker_session
from backend.app.services.job_service import enqueue_job
from backend.tests.conftest import auth_headers
from shared.schemas import TargetQueue, TaskKind


def test_notebook_binds_only_public_configuration(tmp_path, test_settings):
    cfg = test_settings
    cfg.KAGGLE_SESSION_ORIGIN = "https://school.example"
    nonce = secrets.token_hex(16)
    kaggle_launch.render_worker(tmp_path, "d" * 40, cfg, run_id=nonce)
    notebook = json.loads(next(tmp_path.glob("*.ipynb")).read_text())
    body = "".join(notebook["cells"][0]["source"])
    compile(body, "notebook", "exec")
    assert nonce in body and cfg.KAGGLE_SESSION_ORIGIN in body
    assert cfg.WORKER_TOKEN not in body
    assert "secrets.token_urlsafe(32)" in body
    assert "allow_redirects=False" in body
    assert not worker_session.fingerprint([dict(data="FOLIO_SESSION " + nonce + " " + "a"*64,
                                                stream_name="stderr")], nonce)


@pytest.mark.anyio
async def test_bound_session_can_claim_only_during_approved_run(
        app_instance, client, teacher_auth, db_session, test_settings, monkeypatch):
    maker = app_instance.state.session_maker
    cfg = test_settings
    cfg.KAGGLE_LAUNCH_ENABLED = True
    cfg.KAGGLE_SESSION_ORIGIN = "https://school.example"
    run = worker_session.SessionRun(21, secrets.token_hex(16))
    secret = "folio_run_" + secrets.token_urlsafe(32)
    digest = hash_token(secret)
    headers = auth_headers(secret)
    check = "/v1/worker/ready"
    assert (await client.get(check, headers=headers)).status_code == 401
    assert (await client.get(check, headers=auth_headers(cfg.WORKER_TOKEN))).status_code == 204
    await enqueue_job(db_session, school_id=await db_session.scalar(select(School.id)),
        kind=TaskKind.OCR_HANDWRITING, target_queue=TargetQueue.KAGGLE_GPU,
        idempotency_key=str(uuid4()), target_entity_type="answers", target_entity_id=uuid4(), commit=True)
    monkeypatch.setattr(kaggle_launch, "launch", lambda s: run)
    assert (await client.post("/v1/ai/start", headers=auth_headers(teacher_auth["access_token"]))).status_code == 202
    assert (await client.get(check, headers=headers)).status_code == 401
    log = [dict(stream_name="stdout", data=f"FOLIO_SESSION {run.run_id} {digest}\n")]
    assert not worker_session.fingerprint(log, "0" * 32)
    def inspect(version, bound):
        assert version == run and not bound
        return "RUNNING", worker_session.fingerprint(log, version.run_id)
    monkeypatch.setattr(worker_session, "inspect_run", inspect)
    await worker_session.bind_or_retire(maker, cfg)
    assert (await client.get(check, headers=auth_headers(digest))).status_code == 401
    assert (await client.get(check, headers=headers)).status_code == 204
    assert (await client.get("/v1/me", headers=headers)).status_code == 401
    claim = await client.post("/v1/worker/jobs/claim", headers=headers,
                              json={"worker_id":"run-test", "skills":["OCR_HANDWRITING"]})
    assert claim.status_code == 200
    async with maker() as db:
        await db.execute(update(Worker).values(run_until=datetime.now(timezone.utc) - timedelta(minutes=1)))
        await db.commit()
    assert (await client.get(check, headers=headers)).status_code == 401
    async with maker() as db:
        await db.execute(update(Worker).values(run_until=datetime.now(timezone.utc) + timedelta(minutes=1)))
        await db.commit()
    monkeypatch.setattr(worker_session, "inspect_run", lambda *args: ("COMPLETE", None))
    await worker_session.bind_or_retire(maker, cfg)
    assert (await client.get(check, headers=headers)).status_code == 401
    assert (await client.get(check, headers=auth_headers(cfg.WORKER_TOKEN))).status_code == 204


@pytest.mark.anyio
async def test_scoped_run_skips_unrelated_queue_and_rejects_unknown_exam(
        client, teacher_auth, db_session, test_settings):
    from backend.app.db.models import AIJob
    from shared.schemas import JobStatus

    cfg = test_settings
    cfg.KAGGLE_LAUNCH_ENABLED = True
    cfg.KAGGLE_SESSION_ORIGIN = "https://school.example"
    exam_id = uuid4()
    teacher = auth_headers(teacher_auth["access_token"])
    response = await client.post(f"/v1/ai/start?exam_id={exam_id}", headers=teacher)
    assert response.status_code == 404
    worker = await db_session.scalar(select(Worker))
    await enqueue_job(db_session, school_id=worker.school_id,
        kind=TaskKind.OCR_HANDWRITING, target_queue=TargetQueue.KAGGLE_GPU,
        idempotency_key=str(uuid4()), target_entity_type="answers", target_entity_id=uuid4(), commit=True)
    await kaggle_launch.remember_run(db_session, worker.id, worker_session.SessionRun(7, "f"*32),
                                    exam_id=exam_id)
    payload = {"worker_id": "scoped", "skills": ["OCR_HANDWRITING"]}
    token = "folio_run_" + secrets.token_urlsafe(32)
    await db_session.execute(update(Worker).where(Worker.id == worker.id).values(run_digest=hash_token(token)))
    await db_session.commit()
    headers = auth_headers(token)
    assert (await client.post("/v1/worker/jobs/claim", headers=headers, json=payload)).status_code == 204
    job = await db_session.scalar(select(AIJob))
    assert job.status == JobStatus.QUEUED and job.attempts == 0
    manual = auth_headers(cfg.WORKER_TOKEN)
    assert (await client.post("/v1/worker/jobs/claim", headers=manual, json=payload)).status_code == 200
