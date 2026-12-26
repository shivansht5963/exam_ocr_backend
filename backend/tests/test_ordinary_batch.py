"""Replay an exact synthetic handwriting read or a deterministic page fixture through the queue."""
import hashlib
import io
import json
import os
from pathlib import Path
from uuid import UUID

import anyio
import httpx
from PIL import Image
import pytest
from sqlalchemy import select

from backend.app.db.models import ExamRoster, OcrRun
from backend.tests.conftest import auth_headers
from backend.tests.test_m4_m5_submissions_grading_release import (
    _AsyncClientBridgeTransport, _create_and_publish_exam, _get_class_and_subject, _upload_ready_png,
)
from worker.model_manager import OcrInferenceResult
from worker.worker_kaggle import KaggleWorkerRunner


@pytest.mark.anyio
async def test_ordinary_batch_one_then_two(client, teacher_auth, test_settings, db_session):
    token = teacher_auth["access_token"]
    headers = auth_headers(token)
    cls, subject = await _get_class_and_subject(client, token)
    questions = [("How do plants make food?", "Photosynthesis"),
                 ("When does water boil and freeze at sea level?", "100 and 0 degrees Celsius")]
    pub = await _create_and_publish_exam(
        client, token, class_id=cls, subject_id=subject, title="Science",
        total_marks="4.0", capture_mode="ORDINARY_PAPER",
        questions=[dict(label=f"Q{i}", prompt_text=q, reference_text=a, max_marks="2.0",
                        criteria=[{"id": "c1", "description": "Correct answer", "max_marks": "2.0"}])
                   for i, (q, a) in enumerate(questions, start=1)])
    exam = "/v1/exams/" + pub["exam"]["id"]
    roster = list((await db_session.scalars(select(ExamRoster).where(
        ExamRoster.exam_version_id == UUID(pub["exam_version"]["id"])).order_by(ExamRoster.roll_number))).all())
    replay = os.getenv("FOLIO_SYNTHETIC_REPLAY")
    if replay:
        folder = Path(replay)
        sheet = Image.open(folder / "answer.jpg").convert("RGB")
        results = json.loads((folder / "ocr.json").read_text())["results"]
        expected = json.loads((folder / "expected.json").read_text())
    else:
        sheet = Image.new("RGB", (320, 480), "white")
        expected = {"Q1": "Q1. Plants use light.", "Q2": "Q2. Water boils at 90 and freezes at 0."}
        results = {hashlib.sha256(sheet.tobytes()).hexdigest(): {"raw_text": "\n".join(expected.values())}}
    png = io.BytesIO()
    sheet.save(png, "PNG")
    calls = []

    class Reader:
        base_model_id = "fixture"
        adapter_id = "fixture"

        def transcribe_handwriting(self, path):
            key = hashlib.sha256(Image.open(path).convert("RGB").tobytes()).hexdigest()
            calls.append(key)
            return OcrInferenceResult(**results[key])

    with httpx.Client(transport=_AsyncClientBridgeTransport(client), base_url="http://testserver") as bridge:
        runner = KaggleWorkerRunner(backend_url="http://testserver", worker_token=test_settings.WORKER_TOKEN,
                                    use_gpu=True, model_manager=Reader(), http_client=bridge)
        for batch in [roster[:1], roster[1:]]:
            subs = []
            for student in batch:
                media = await _upload_ready_png(client, token, png_bytes=png.getvalue())
                resp = await client.post(exam + "/submissions", headers=headers,
                                         json={"exam_roster_id": str(student.id)})
                sub = "/v1/submissions/" + resp.json()["id"]
                subs.append(sub)
                assert (await client.put(sub + "/pages", headers=headers, json={"media_ids": [media]})).is_success
                assert (await client.post(sub + "/process", headers=headers, json={})).status_code == 202
            for _ in range(len(batch) * 3):
                assert await anyio.to_thread.run_sync(runner.run_once)
            assert not await anyio.to_thread.run_sync(runner.run_once)
            for sub in subs:
                detail = (await client.get(sub, headers=headers)).json()
                assert detail["state"] == "NEEDS_REVIEW"
                assert {a["question_label"]: " ".join(a["revisions"][-1]["transcript_text"].split())
                        for a in detail["answers"]} == expected
        runner.close()
    assert len(calls) == 3
    assert list((await db_session.scalars(select(OcrRun.engine))).all()) == ["vlm_page_segment"] * 6
