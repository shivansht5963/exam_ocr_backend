from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from PIL import Image

from shared.schemas import TaskKind
from worker.model_manager import OcrInferenceResult
from worker.worker_kaggle import KaggleWorkerRunner


@pytest.mark.parametrize("change", [None, "image", "submission", "span", "school", "warning",
                                    "label", "revision", "duplicate", "header"])
def test_one_then_two_students(tmp_path: Path, change):
    calls = []

    def read(path):
        calls.append(path.name)
        text = "Q1. Water boils\nat 90 degrees.\nQ2. Plants use sunlight."
        if change == "duplicate":
            text += "\nQ2. More."
        if change == "header":
            text = "Section A\n" + text
        return OcrInferenceResult(raw_text=text, warnings=["blur"] if change == "warning" else [])

    model = SimpleNamespace(transcribe_handwriting=read, adapter_id="adapter", base_model_id="base")
    runner = KaggleWorkerRunner(backend_url="https://example.org", worker_token="fixture",
                                use_gpu=True, model_manager=model)
    runner.download_signed = lambda url, path: Image.new("RGB", (100, 200), url).save(path)
    school = uuid4()
    for batch in (1, 2):
        tasks = []
        for student in range(batch):
            pid = str(uuid4())
            base = dict(submission_id=str(uuid4()), submission_revision=1,
                        pages=[dict(page_number=1, page_revision=1, page_id=pid, media_id=str(uuid4()))])
            mapping_job = SimpleNamespace(kind=TaskKind.MAP_SUBMISSION_PAGES, school_id=school,
                payload=dict(**base, capture_mode="ORDINARY_PAPER", expected_labels=["Q1", "Q2"]),
                download_urls={pid: "white"})
            mapping = runner._execute_job_in_workdir(mapping_job, tmp_path)
            if change in ("duplicate", "header", "warning"):
                assert not runner._page_reads.entries
                continue
            for ans in mapping["suggested_answers"]:
                payload = dict(**base, page_id=pid, answer_id=str(uuid4()), text_revision=1,
                               question_label=ans["question_label"], spans=ans["spans"])
                if change == "submission":
                    payload["submission_id"] = str(uuid4())
                if change == "revision":
                    payload["submission_revision"] += 1
                if change == "span":
                    payload["spans"][0]["norm_bbox"]["x"] += .01
                if change == "label":
                    payload["question_label"] = "Q7"
                tasks.append(SimpleNamespace(kind=TaskKind.OCR_HANDWRITING,
                    school_id=uuid4() if change == "school" else school,
                    payload=payload, download_urls={pid: "blue" if change == "image" else "white"}))
        for task in tasks:
            result = runner._execute_job_in_workdir(task, tmp_path)
            if change:
                assert result["engine"] == "vlm_lora"
            else:
                assert result["engine"] == "vlm_page_segment"
                assert result["raw_text"] == {"Q1": "Q1. Water boils\nat 90 degrees.",
                                              "Q2": "Q2. Plants use sunlight."}[task.payload["question_label"]]
    runner.close()
    assert not runner._page_reads.entries
    assert len(calls) == (3 if change in (None, "duplicate", "header", "warning") else 9)
