"""Run python -m scripts.gpu_smoke on a T4 with the private LoRA mounted.

No network calls to the school API. Exercise the real worker handlers with
synthetic typed text. This does not measure handwriting accuracy.
"""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4


def main():
    import unsloth  # noqa: F401  # must precede transformers
    import cv2
    import numpy as np
    import torch

    from shared.grading_validator import validate_grading_suggestion
    from shared.schemas import JobClaimPayload, TargetQueue, TaskKind
    from worker.model_manager import ModelManager
    from worker.worker_kaggle import KaggleWorkerRunner

    assert torch.cuda.is_available()
    manager = ModelManager(max_new_tokens=384)
    assert (Path(manager._resolve_adapter_source()) / "adapter_model.safetensors").is_file()
    runner = KaggleWorkerRunner(backend_url="https://unused.invalid", worker_token="local-fixture",
                                use_gpu=True, model_manager=manager)
    lines = ["Plants use sunlight", "to make glucose."]
    pages = [{"page_id": str(uuid4()), "media_id": str(uuid4())} for _ in lines]
    urls = {p["media_id"]: str(idx) for idx, p in reversed(list(enumerate(pages)))}
    school = uuid4()
    answer = str(uuid4())

    def render(index, dest):
        img = np.full((320, 1000, 3), 255, dtype=np.uint8)
        cv2.putText(img, lines[int(index)], (60, 175), cv2.FONT_HERSHEY_SIMPLEX,
                    2.2, (0, 0, 0), 4, cv2.LINE_AA)
        assert cv2.imwrite(str(dest), img)

    def run(kind, payload, downloads=None):
        job = JobClaimPayload(job_id=uuid4(), school_id=school, kind=kind,
                              target_queue=TargetQueue.KAGGLE_GPU, attempt=1,
                              lease_token="fixture", lease_until=datetime.now(timezone.utc) + timedelta(minutes=20),
                              payload=payload, download_urls=downloads or {})
        with TemporaryDirectory() as path:
            return runner._execute_job_in_workdir(job, Path(path))

    runner.download_signed = render
    report = {"gpu": torch.cuda.get_device_name(0), "pages": len(pages)}
    try:
        result = run(TaskKind.OCR_HANDWRITING, {
            "answer_id": answer, "text_revision": 1, "pages": pages,
            "spans": [{"page_id": p["page_id"]} for p in pages],
        }, urls)
        transcript = result["raw_text"]
        report.update(transcript=transcript, ocr_ms=result["duration_ms"],
                      exact=" ".join(transcript.split()) == " ".join(lines))
        request = {
            "answer_id": answer, "text_revision": 1, "key_version": 1,
            "question_label": "Q1", "question_text": "What do plants use sunlight to make?",
            "reference_answer": "Plants use sunlight to make glucose.",
            "max_marks": "2.00", "mark_step": "0.50", "transcript_text": transcript,
            "criteria": [{"id": "c1", "description": "Award 2 marks for glucose, otherwise 0.",
                          "max_marks": "2.00"}],
        }
        grade = validate_grading_suggestion(request, run(TaskKind.GRADE_ANSWER, request))
        report.update(validation=grade.validation_status.value, marks=str(grade.raw_total),
                      reasons=grade.rejection_reasons, review=grade.requires_teacher_review)
        assert report["exact"] and report["validation"] == "VALID" and grade.raw_total == 2
    finally:
        runner.close()
        print(json.dumps(report))
        Path("gpu-smoke.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
