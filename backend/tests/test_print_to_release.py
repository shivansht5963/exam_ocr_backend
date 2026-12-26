"""Local optical regression with machine print. This is not a handwriting benchmark."""
import os
import csv
import io
import shutil
import subprocess
from uuid import UUID, uuid4

import anyio
import cv2
import httpx
import numpy as np
import pypdfium2 as pdfium
import pytest
from sqlalchemy import select

from backend.app.db.models import ExamRoster
from backend.tests.conftest import auth_headers
from backend.tests.test_m4_m5_submissions_grading_release import (
    _AsyncClientBridgeTransport, _create_and_publish_exam, _get_class_and_subject, _upload_ready_png,
)
from worker.model_manager import ModelManager, OcrInferenceResult
from worker.worker_kaggle import KaggleWorkerRunner


class OpticalReader:
    """Test-only reader for known printed words, without network or student data."""
    base_model_id = "tesseract-test"
    adapter_id = None

    def transcribe_handwriting(self, path):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        # Suppress only the light ruling on this controlled synthetic fixture.
        _, binary = cv2.threshold(image, 120, 255, cv2.THRESH_BINARY)
        result = subprocess.run(
            ["tesseract", "stdin", "stdout", "--psm", "6", "-l", "eng"],
            input=cv2.imencode(".png", binary)[1].tobytes(),
            capture_output=True, timeout=15, check=True,
        )
        return OcrInferenceResult(raw_text=result.stdout.decode().strip())


@pytest.mark.anyio
@pytest.mark.skipif(os.getenv("FOLIO_GPU_TEST") != "1" and not shutil.which("tesseract"),
                    reason="Requires Tesseract with English data or the private GPU fixture")
async def test_printed_answers_to_released_csv(client, teacher_auth, test_settings, db_session):
    token = teacher_auth["access_token"]
    headers = auth_headers(token)
    cls, subject = await _get_class_and_subject(client, token)
    gpu = os.getenv("FOLIO_GPU_TEST") == "1"
    key = {"Q1": "Paris", "Q2": "Berlin"}
    expected = {"Q1": "Paris", "Q2": "Madrid"}
    marks = {"Q1": "2.0", "Q2": "0.0"}
    pub = await _create_and_publish_exam(
        client, token, class_id=cls, subject_id=subject, title="European capitals",
        total_marks="4.0", capture_mode="TEMPLATE_FIRST",
        questions=[
            dict(label=label, prompt_text=f"What is the capital of {country}?", max_marks="2.0",
                 reference_text=key[label],
                 criteria=[{"id": "c1", "description": "Award 2 for the correct capital or 0 otherwise", "max_marks": "2.0"}])
            for label, country in zip(expected, ["France", "Germany"], strict=True)
        ],
    )
    exam = "/v1/exams/" + pub["exam"]["id"]
    version = pub["exam_version"]
    roster = list((await db_session.scalars(select(ExamRoster).where(
        ExamRoster.exam_version_id == UUID(version["id"])).order_by(ExamRoster.roll_number))).all())
    pdf = await client.get(exam + "/print?variant=student&format=pdf", headers=headers)
    with pdfium.PdfDocument(pdf.content) as doc:
        sheet = np.array(doc[0].render(scale=2.5).to_pil().convert("RGB"))
    h, w = sheet.shape[:2]
    for box in version["template_layout_json"]["boxes"]:
        rect = box["norm_bbox"]
        origin = (round(rect["x"] * w) + 30, round(rect["y"] * h) + 48)
        cv2.putText(sheet, expected[box["question_label"]], origin, cv2.FONT_HERSHEY_SIMPLEX,
                    1.35, (15, 15, 15), 3, cv2.LINE_AA)
    media_id = await _upload_ready_png(client, token, png_bytes=cv2.imencode(".png", sheet)[1].tobytes())
    created = await client.post(exam + "/submissions", headers=headers, json={"exam_roster_id": str(roster[0].id)})
    sub = "/v1/submissions/" + created.json()["id"]
    assert (await client.put(sub + "/pages", headers=headers, json={"media_ids": [media_id]})).status_code == 200
    assert (await client.post(sub + "/process", headers=headers, json={})).status_code == 202

    if gpu:
        import torch
        assert torch.cuda.is_available()
        manager = ModelManager(max_new_tokens=384)
        from pathlib import Path
        assert (Path(manager._resolve_adapter_source()) / "adapter_model.safetensors").is_file()
        print("GPU", torch.cuda.get_device_name(0))
    else:
        manager = OpticalReader()
    with httpx.Client(transport=_AsyncClientBridgeTransport(client), base_url="http://testserver") as bridge:
        runner = KaggleWorkerRunner(backend_url="http://testserver", worker_token=test_settings.WORKER_TOKEN,
                                    use_gpu=True, model_manager=manager, http_client=bridge)
        original_submit = runner.submit_result

        def verify_result_binding(job_id, lease_token, output):
            if "suggested_answers" in output:
                fields = {"submission_id": str(uuid4())}
            elif "raw_text" in output:
                fields = {"answer_id": str(uuid4()), "page_id": str(uuid4()), "text_revision": 999}
            else:
                fields = {"answer_id": str(uuid4()), "text_revision": 999}
            for field, bad_value in fields.items():
                with pytest.raises(httpx.HTTPStatusError) as exc:
                    original_submit(job_id, lease_token, {**output, field: bad_value})
                assert exc.value.response.status_code == 409
                assert "RESULT_TARGET_MISMATCH" in exc.value.response.text
            return original_submit(job_id, lease_token, output)

        runner.submit_result = verify_result_binding
        try:
            for _ in range(3):
                assert await anyio.to_thread.run_sync(runner.run_once)
            if gpu:
                detail = (await client.get(sub, headers=headers)).json()
                assert detail["state"] == "NEEDS_REVIEW"
                for answer in detail["answers"]:
                    requested = await client.post(f"/v1/answers/{answer['id']}/grade",
                                                  headers=headers, json={"force_worker": True})
                    assert requested.status_code == 202, requested.text
                    assert await anyio.to_thread.run_sync(runner.run_once)
            assert not await anyio.to_thread.run_sync(runner.run_once)
        finally:
            runner.close()
    detail = (await client.get(sub, headers=headers)).json()
    assert detail["state"] == "NEEDS_REVIEW"
    assert {a["question_label"]: a["revisions"][-1]["transcript_text"] for a in detail["answers"]} == expected
    assert (await client.post(exam + "/results/publish", headers=headers, json={})).status_code == 409
    for answer in detail["answers"]:
        label = answer["question_label"]
        if gpu:
            draft = answer["drafts"][-1]
            print(label, draft["validation_status"], draft["raw_total"])
            assert draft["validation_status"] == "VALID" and not draft["is_stale"]
            assert draft["raw_total"] == marks[label]
            assert not answer["current_decision_id"]
        grade = await client.put(
            f"/v1/answers/{answer['id']}/decision",
            headers={**headers, "If-Match": f'"{answer["etag"]}"'},
            json={"criterion_marks": [{"id": "c1", "marks": marks[label], "evidence": expected[label]}]},
        )
        assert grade.status_code == 200, grade.text
    etag = (await client.get(sub, headers=headers)).json()["etag"]
    approval = await client.post(sub + "/approve", headers={**headers, "If-Match": f'"{etag}"'}, json={})
    assert approval.status_code == 200, approval.text
    for student in roster[1:]:
        absence = await client.patch(f"/v1/exam-roster/{student.id}", headers=headers, json={"attendance_status": "ABSENT"})
        assert absence.status_code == 200
    assert (await client.post(exam + "/results/publish", headers=headers, json={})).status_code == 201
    exported = await client.get(exam + "/results.csv", headers=headers)
    rows = list(csv.DictReader(io.StringIO(exported.text)))
    assert [(r["roll_number"], r["attendance_status"], r["total_marks"]) for r in rows] == [
        ("101", "PRESENT", "2.0"), ("102", "ABSENT", ""), ("103", "ABSENT", ""),
    ]
    assert {label: rows[0][label] for label in key} == marks
