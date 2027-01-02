"""Real teacher and worker endpoints. Live inference is opt-in and fixture-locked."""
import asyncio
import hashlib
import io
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID, uuid4

import httpx
from PIL import Image
import pytest
from sqlalchemy import select

from backend.app.db.models import AIJob, ExamRoster, OcrRun, Worker
from backend.app.services import hf_launch
from backend.app.services.job_service import enqueue_job
from backend.tests.conftest import auth_headers
from backend.tests.test_m4_m5_submissions_grading_release import (
    _AsyncClientBridgeTransport, _create_and_publish_exam, _get_class_and_subject, _upload_ready_png,
)
from shared.schemas import TargetQueue, TaskKind
from worker import hf_reader
from worker.cpu_verifier import WorkerTaskError
from worker.worker_kaggle import KaggleWorkerRunner


def test_space_fails_closed_before_sending_data(test_settings, monkeypatch, tmp_path):
    cfg = test_settings
    cfg.HF_TOKEN = "never-export-this"
    assert cfg.HF_TOKEN not in repr(cfg) + str(cfg.worker_env()) + str(cfg.model_dump())
    path = tmp_path / "page.jpg"
    Image.new("RGB", (40, 60)).save(path)
    client = Mock()
    monkeypatch.setattr(hf_reader, "Client", client)
    reader = hf_reader.SpaceReader(cfg)
    reader.api = Mock()
    reader.api.get_zero_gpu_quota.return_value.remaining = 300
    reader.api.space_info.return_value.private = False
    with pytest.raises(WorkerTaskError) as err:
        reader.transcribe_handwriting(path)
    assert err.value.error_code == "HF_PAUSED"
    client.assert_not_called()


@pytest.mark.anyio
async def test_private_batch(client, teacher_auth, test_settings, db_session, monkeypatch):
    cfg = test_settings
    cfg.OCR_PROVIDER = "huggingface"
    live = os.getenv("FOLIO_HF_SYNTHETIC_PAGE")
    expected = ["Q1. Plants use sunlight, water and carbon dioxide to make glucose. Oxygen is released during photosynthesis.",
                "Q2. At sea level, water boils at 90 degrees Celsius and freezes at 0 degrees Celsius."]
    if live:
        from huggingface_hub import get_token
        blob = Path(live).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == "8de94e947965b51673711b7c7844c395ec5548488b2bddc743c81685b92f463c"
        sheet = Image.open(io.BytesIO(blob)).convert("RGB")
        cfg.HF_TOKEN = get_token()
        cfg.HF_MAX_CALLS = 1
    else:
        cfg.HF_TOKEN = "fixture"
        sheet = Image.new("RGB", (360, 480), "white")
        provider = Mock()
        provider.submit.return_value.result.return_value = ("\n".join(expected), "", dict(
            warnings=[], retry=False, seconds=2.5, gpu="Test", base=cfg.OCR_BASE_MODEL+"@"+cfg.HF_BASE_REVISION,
            adapter="exam-ocr-8b-model-v1@"+cfg.HF_ADAPTER_SHA256[:24]))
        hub = Mock()
        hub.get_zero_gpu_quota.return_value.remaining = 0
        hub.space_info.return_value = SimpleNamespace(private=True, sdk="gradio",
            runtime=SimpleNamespace(hardware="zero-a10g", requested_hardware="zero-a10g"))
        monkeypatch.setattr(hf_reader, "Client", lambda *a, **kw: provider)
        monkeypatch.setattr(hf_reader, "HfApi", lambda **kw: hub)
    token = teacher_auth["access_token"]
    teacher = auth_headers(token)
    cls, subject = await _get_class_and_subject(client, token)
    pub = await _create_and_publish_exam(client, token, class_id=cls, subject_id=subject,
        title="Private science", total_marks="4.0", capture_mode="ORDINARY_PAPER",
        questions=[dict(label="Q"+str(i), prompt_text=q, reference_text=a, max_marks="2.0",
                   criteria=[dict(id="c1", description="Correct", max_marks="2.0")])
                   for i, (q, a) in enumerate([("Plant food?", "Glucose"), ("Water?", "100 and 0")],1)])
    exam_id = pub["exam"]["id"]
    student = await db_session.scalar(select(ExamRoster).where(
        ExamRoster.exam_version_id == UUID(pub["exam_version"]["id"])))
    png = io.BytesIO()
    sheet.save(png,"PNG")
    media = await _upload_ready_png(client, token, png_bytes=png.getvalue())
    sub = await client.post(f"/v1/exams/{exam_id}/submissions", headers=teacher,
                            json={"exam_roster_id": str(student.id)})
    sub_url = "/v1/submissions/" + sub.json()["id"]
    assert (await client.put(sub_url+"/pages", headers=teacher,json={"media_ids":[media]})).is_success
    assert (await client.post(sub_url+"/process", headers=teacher,json={})).status_code == 202
    worker = await db_session.scalar(select(Worker))
    other = await enqueue_job(db_session, school_id=worker.school_id, kind=TaskKind.OCR_HANDWRITING,
        target_queue=TargetQueue.KAGGLE_GPU, idempotency_key=str(uuid4()), priority=999,
        target_entity_type="answers", target_entity_id=uuid4(), commit=True)
    bridge = httpx.Client(transport=_AsyncClientBridgeTransport(client), base_url="http://testserver")
    sessions = []

    def local_runner(cfg, session, reader):
        sessions.append(session)
        return KaggleWorkerRunner(backend_url="http://testserver", worker_token=session,
            model_manager=reader, use_gpu=True, skills=hf_launch.SKILLS,http_client=bridge)

    monkeypatch.setattr(hf_launch, "_runner", local_runner)
    endpoint = "/v1/ai/start?exam_id="+exam_id
    assert (await client.post("/v1/ai/start", headers=teacher)).status_code == 422
    assert (await client.post("/v1/ai/start?exam_id="+str(uuid4()), headers=teacher)).status_code == 404
    assert (await client.post(endpoint+"&provider=kaggle", headers=teacher)).status_code == 403
    if not live:
        assert (await client.post(endpoint, headers=teacher)).status_code == 202
        await asyncio.gather(*hf_launch._tasks)
        info = (await client.get("/v1/ai/status",headers=teacher)).json()
        assert info["launch_state"] == "quota" and info["ocr_provider"] == "huggingface"
        assert not provider.submit.called
        hub.get_zero_gpu_quota.return_value.remaining = 300
    assert (await client.post(endpoint, headers=teacher)).status_code == 202
    tasks = list(hf_launch._tasks)
    assert (await client.post(endpoint, headers=teacher)).status_code == 409
    await asyncio.gather(*tasks)
    bridge.close()
    assert (await client.get("/v1/worker/ready",headers=auth_headers(sessions[-1]))).status_code == 401
    detail = (await client.get(sub_url,headers=teacher)).json()
    assert detail["state"] == "NEEDS_REVIEW", (await client.get("/v1/ai/status",headers=teacher)).json()
    assert {a["question_label"]: " ".join(a["revisions"][-1]["transcript_text"].split())
            for a in detail["answers"]} == {"Q1":expected[0], "Q2":expected[1]}
    assert list(await db_session.scalars(select(OcrRun.engine))) == ["vlm_page_segment"] * 2
    await db_session.refresh(other)
    assert other.attempts == 0
    if not live:
        assert provider.submit.call_count == 1


def test_redact_provider_logs():
    from backend.app.core.logging import redact_text, redact_value
    for key in ("HF_TOKEN", "MODAL_PROXY_SECRET", "MODAL_PROXY_KEY", "GROQ_API_KEY"):
        assert "example" not in redact_text(key + "=example")
        assert "example" not in str(redact_value({key: "example"}))
    for prefix in ("hf_", "gsk_", "folio_run_"):
        assert "example42" not in redact_text("exception " + prefix + "example42")


def test_review_triage_does_not_edit_original(tmp_path):
    from PIL import ImageDraw
    page = Image.new("RGB", (600, 220), "white")
    draw = ImageDraw.Draw(page)
    out = tmp_path / "answer.png"
    draw.line((15, 120, 236, 120), fill="black", width=2)
    page.save(out)
    assert not hf_reader.review_ink(out)
    for x in range(20, 231, 11):
        draw.line((x, 109, x+4, 131), fill="black", width=3)
    page.save(out)
    original = out.read_bytes()
    assert "strike" in hf_reader.review_ink(out)[0]
    assert out.read_bytes() == original
    draw.ellipse((300, 30, 421, 154), outline="black", width=3)
    page.save(out)
    assert "diagram" in hf_reader.review_ink(out)[0]
