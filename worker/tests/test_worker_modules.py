"""Comprehensive unit & integration tests for worker/ modules."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import httpx
import numpy as np
import pytest
from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from shared.grading_validator import validate_grading_suggestion
from shared.schemas import (
    CaptureMode,
    JobClaimPayload,
    MappingStatus,
    NormBBox,
    SpanSource,
    TargetQueue,
    TaskKind,
)
from worker.cpu_verifier import CpuLocalWorker, FakeVlmEngine
from worker.grid_slicer import (
    generate_synthetic_186_grid_sheet,
    slice_capture_grid,
)
from worker.kaggle_sync import validate_kaggle_metadata
from worker.ml_bridge import (
    DEFAULT_HEADER_MASK_RATIO,
    preprocess_array,
    resolve_ml_lite_path,
)
from worker.model_manager import (
    ModelManager,
    adapter_disabled,
    compute_repetition_ratio,
)
from worker.pdf_and_template import (
    PdfVerificationError,
    align_printed_template,
    generate_synthetic_fiducial_sheet,
    map_ordinary_paper_pages,
    verify_and_extract_pdf_subprocess,
)
from worker.worker_kaggle import KaggleWorkerRunner


def _make_pdf(path: Path, page_texts: list[str | None]) -> Path:
    """Create a valid PDF file with pypdf; None entry creates a blank/scan-like page."""
    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        if text is not None:
            escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)
            page[NameObject("/Resources")] = DictionaryObject(
                {
                    NameObject("/Font"): DictionaryObject(
                        {
                            NameObject("/F1"): DictionaryObject(
                                {
                                    NameObject("/Type"): NameObject("/Font"),
                                    NameObject("/Subtype"): NameObject("/Type1"),
                                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                                }
                            )
                        }
                    )
                }
            )
    with path.open("wb") as fh:
        writer.write(fh)
    return path


# ---------------------------------------------------------------------------
# 1. ModelManager & disable_adapter() exception safety + repetition retry
# ---------------------------------------------------------------------------


class _MockContextPeftModel:
    """Mock PEFT model implementing context-manager disable_adapter()."""

    def __init__(self) -> None:
        self.adapter_enabled = True
        self.observed_during_inference: list[bool] = []
        self.disable_calls = 0

    @contextmanager
    def disable_adapter(self):
        self.disable_calls += 1
        prev = self.adapter_enabled
        self.adapter_enabled = False
        try:
            yield
        finally:
            self.adapter_enabled = prev


class _MockLayerTogglePeftModel:
    """Mock PEFT model implementing disable_adapter_layers / enable_adapter_layers."""

    def __init__(self) -> None:
        self.adapter_enabled = True

    def disable_adapter_layers(self) -> None:
        self.adapter_enabled = False

    def enable_adapter_layers(self) -> None:
        self.adapter_enabled = True


def test_disable_adapter_restores_lora_on_exception_in_printed_scan_and_text_json() -> None:
    model = _MockContextPeftModel()
    assert model.adapter_enabled is True

    def _failing_infer(m, _proc, _img, _prompt, _tokens) -> str:
        m.observed_during_inference.append(m.adapter_enabled)
        raise RuntimeError("Simulated CUDA OOM during base inference")

    mgr = ModelManager(model=model, infer_fn=_failing_infer)
    img = Image.new("RGB", (400, 400), color="white")

    with pytest.raises(RuntimeError, match="Simulated CUDA OOM"):
        mgr.transcribe_printed_scan(img)

    assert model.disable_calls == 1
    assert model.observed_during_inference == [False]
    assert model.adapter_enabled is True

    with pytest.raises(RuntimeError, match="Simulated CUDA OOM"):
        mgr.run_text_json("Return JSON")

    assert model.disable_calls == 2
    assert model.observed_during_inference == [False, False]
    assert model.adapter_enabled is True


def test_disable_adapter_layers_fallback_restores_on_exception() -> None:
    model = _MockLayerTogglePeftModel()
    assert model.adapter_enabled is True

    with pytest.raises(ValueError, match="boom"):
        with adapter_disabled(model):
            assert model.adapter_enabled is False
            raise ValueError("boom")

    assert model.adapter_enabled is True


def test_handwriting_keeps_adapter_enabled_and_retries_once_on_empty_or_repetition() -> None:
    model = _MockContextPeftModel()
    calls: list[bool] = []
    outputs = iter(
        [
            "the process of photosynthesis converts light energy into glucose " * 4,
            "Photosynthesis converts light energy into chemical energy stored in glucose.",
        ]
    )

    def _infer(m, _proc, _img, _prompt, _tokens) -> str:
        calls.append(m.adapter_enabled)
        return next(outputs)

    mgr = ModelManager(model=model, infer_fn=_infer)
    img = Image.new("RGB", (500, 400), color="white")
    res = mgr.transcribe_handwriting(img)

    assert len(calls) == 2
    assert calls == [True, True]
    assert model.disable_calls == 0
    assert res.retry_used is True
    assert "Photosynthesis converts light energy" in res.raw_text
    assert res.alternate_text is not None
    assert compute_repetition_ratio(res.alternate_text) > 1.08

    # Also check empty output triggers exactly 1 retry
    empty_calls = 0
    empty_outputs = iter(["   ", ""])

    def _empty_infer(_m, _proc, _img, _prompt, _tokens) -> str:
        nonlocal empty_calls
        empty_calls += 1
        return next(empty_outputs)

    mgr_empty = ModelManager(model=model, infer_fn=_empty_infer)
    res_empty = mgr_empty.transcribe_handwriting(img)
    assert empty_calls == 2
    assert res_empty.retry_used is True
    assert any("primary_retry_triggered:empty_ocr_output" in w for w in res_empty.warnings)


# ---------------------------------------------------------------------------
# 2. ml_bridge & header_mask_ratio=0.0 default check
# ---------------------------------------------------------------------------


def test_header_mask_ratio_defaults_to_zero_and_preserves_top_ink() -> None:
    assert DEFAULT_HEADER_MASK_RATIO == 0.0
    # CI also exercises the standalone fallback without a sibling ML checkout.
    import os
    if os.getenv("ML_LITE_PATH"):
        assert (resolve_ml_lite_path() / "preprocess.py").is_file()

    # Draw dark writing right in the top 5% header region
    arr = np.full((600, 500, 3), 255, dtype=np.uint8)
    cv2.putText(arr, "Q1 Answer", (40, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

    cleaned = preprocess_array(arr, warp=False, deskew=False, denoise_shadows=False)
    top_band = cleaned[: int(cleaned.shape[0] * 0.08), :]
    # Top band must NOT be blindly whited out
    assert int(np.min(top_band)) < 100

    # Even if someone passes a non-zero header_mask_ratio without verified_header_mask=True, it stays 0.0
    cleaned_forced = preprocess_array(
        arr,
        warp=False,
        deskew=False,
        denoise_shadows=False,
        header_mask_ratio=0.20,
    )
    top_band_forced = cleaned_forced[: int(cleaned_forced.shape[0] * 0.08), :]
    assert int(np.min(top_band_forced)) < 100


# ---------------------------------------------------------------------------
# 3. verify_and_extract_pdf_subprocess
# ---------------------------------------------------------------------------


def test_verify_and_extract_pdf_subprocess_cases(tmp_path: Path) -> None:
    # 1) Valid digital PDF
    digital_pdf = _make_pdf(
        tmp_path / "digital.pdf",
        [
            "Q1 Explain cellular respiration and ATP generation in mitochondria.",
            "Q2 Define osmosis with a biological membrane example.",
        ],
    )
    res = verify_and_extract_pdf_subprocess(digital_pdf)
    assert res.page_count == 2
    assert len(res.pages) == 2
    assert res.pages[0].needs_ocr_fallback is False
    assert res.pages[1].needs_ocr_fallback is False
    assert "respiration" in res.pages[0].text
    assert len(res.extracted_questions) >= 2

    # 2) Scan-fallback PDF (blank / low text pages)
    scan_pdf = _make_pdf(tmp_path / "scan.pdf", [None, "Hi"])
    scan_res = verify_and_extract_pdf_subprocess(scan_pdf)
    assert scan_res.page_count == 2
    assert scan_res.pages[0].needs_ocr_fallback is True
    assert scan_res.pages[1].needs_ocr_fallback is True

    # 3) > 30 pages rejected
    too_many_pdf = _make_pdf(tmp_path / "31pages.pdf", [f"Page {i} content text" for i in range(31)])
    with pytest.raises(PdfVerificationError) as exc_pages:
        verify_and_extract_pdf_subprocess(too_many_pdf, max_pages=30)
    assert exc_pages.value.error_code == "PDF_PAGE_LIMIT_EXCEEDED"

    # 4) Corrupt PDF rejected
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\nthis is corrupted garbage without xref or trailer")
    with pytest.raises(PdfVerificationError):
        verify_and_extract_pdf_subprocess(corrupt_pdf)

    # 5) Oversized PDF rejected
    with pytest.raises(PdfVerificationError) as exc_size:
        verify_and_extract_pdf_subprocess(digital_pdf, max_bytes=100)
    assert exc_size.value.error_code == "FILE_TOO_LARGE"


# ---------------------------------------------------------------------------
# 4. align_printed_template
# ---------------------------------------------------------------------------


def test_align_printed_template_with_perspective_shift() -> None:
    template_layout = {
        "fiducials": {
            "tl": [0.05, 0.05],
            "tr": [0.95, 0.05],
            "br": [0.95, 0.95],
            "bl": [0.05, 0.95],
        },
        "boxes": [
            {"question_label": "Q1", "norm_bbox": {"x": 0.12, "y": 0.15, "w": 0.76, "h": 0.25}},
            {"question_label": "Q2", "norm_bbox": {"x": 0.12, "y": 0.48, "w": 0.76, "h": 0.30}},
        ],
    }

    sheet = generate_synthetic_fiducial_sheet(
        width=1000,
        height=1400,
        boxes=template_layout["boxes"],
        perspective_shift=(0.04, 0.03),
    )

    aligned = align_printed_template(sheet, template_layout)
    assert aligned.aligned is True
    assert aligned.homography is not None and len(aligned.homography) == 3
    assert aligned.inverse_homography is not None and len(aligned.inverse_homography) == 3
    assert len(aligned.mapped_boxes) == 2
    assert aligned.mapped_boxes[0]["question_label"] == "Q1"
    assert aligned.mapped_boxes[0]["source"] == SpanSource.TEMPLATE_BOX
    assert aligned.mapped_boxes[0]["is_confirmed"] is True

    # Mapped boxes should shift positively due to perspective_shift=(0.04, 0.03)
    q1_bbox: NormBBox = aligned.mapped_boxes[0]["norm_bbox"]
    assert 0.12 < q1_bbox.x < 0.20
    assert 0.15 < q1_bbox.y < 0.22


# ---------------------------------------------------------------------------
# 5. map_ordinary_paper_pages (T04 Q3 before Q1 split + Q2 POTENTIALLY_BLANK)
# ---------------------------------------------------------------------------


def test_map_ordinary_paper_pages_out_of_order_split_and_blank() -> None:
    p1_id = uuid4()
    p2_id = uuid4()
    pages = [
        {"page_id": p1_id, "page_number": 1, "page_revision": 1},
        {"page_id": p2_id, "page_number": 2, "page_revision": 1},
    ]
    ocr_texts = {
        1: "Q3\nFirst half of Q3 answer written at the top of page 1.\nMore details for Q3.",
        2: "Q3 continued\nSecond half of Q3 answer continued on page 2.\nQ1\nComplete answer for question one.",
    }
    expected_labels = ["Q1", "Q2", "Q3"]

    suggestions = map_ordinary_paper_pages(pages, ocr_texts, expected_labels)
    by_label = {s.question_label: s for s in suggestions}

    assert by_label["Q3"].mapping_status == MappingStatus.MAPPED
    assert len(by_label["Q3"].spans) == 2
    assert [sp.span_order for sp in by_label["Q3"].spans] == [1, 2]
    assert by_label["Q3"].spans[0].page_id == p1_id
    assert by_label["Q3"].spans[1].page_id == p2_id
    assert by_label["Q3"].spans[0].source == SpanSource.OCR_SUGGESTED

    assert by_label["Q1"].mapping_status == MappingStatus.MAPPED
    assert len(by_label["Q1"].spans) == 1
    assert by_label["Q1"].spans[0].page_id == p2_id
    assert by_label["Q1"].spans[0].span_order == 1

    assert by_label["Q2"].mapping_status == MappingStatus.POTENTIALLY_BLANK
    assert by_label["Q2"].spans == []


# ---------------------------------------------------------------------------
# 6. grid_slicer 186-box deterministic slicing
# ---------------------------------------------------------------------------


def test_grid_slicer_186_cells_deterministic_and_flags(tmp_path: Path) -> None:
    sheet = generate_synthetic_186_grid_sheet(
        filled_keys=None,  # fill all except explicitly cleared below
        fill_all_default=True,
        blurry_keys={"LOWER_b_2"},
        merged_keys={"DIGIT_5_3"},
        perspective_shift=(0.02, 0.02),
    )

    # Clear UPPER_A_1 cell area on the unwarped/warped coordinates by testing unshifted blank box
    sheet_exact = generate_synthetic_186_grid_sheet(
        filled_keys={
            f"{cat}_{ch}_{idx}"
            for cat, chars in (
                ("UPPER", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
                ("LOWER", "abcdefghijklmnopqrstuvwxyz"),
                ("DIGIT", "0123456789"),
            )
            for ch in chars
            for idx in (1, 2, 3)
            if not (cat == "UPPER" and ch == "A" and idx == 1)
        },
        blurry_keys={"LOWER_b_2"},
        merged_keys={"DIGIT_5_3"},
        perspective_shift=(0.02, 0.015),
    )

    crops_dir = tmp_path / "grid_crops"
    out = slice_capture_grid(sheet_exact, output_dir=crops_dir, key_prefix="capture/test")

    assert out.aligned is True
    assert len(out.cells) == 186
    assert len(out.crop_paths) == 186
    # Verify case-insensitive Windows paths didn't collide between UPPER_A_1 and LOWER_a_1
    assert (crops_dir / "UPPER_A_1.png").is_file()
    assert (crops_dir / "LOWER_a_1.png").is_file()

    by_key = {f"{c.char_category}_{c.char_label}_{c.sample_index}": c for c in out.cells}
    assert "EMPTY" in by_key["UPPER_A_1"].flags
    assert by_key["UPPER_A_1"].quality_score == 0.0

    assert "BLURRY" in by_key["LOWER_b_2"].flags
    assert "MERGED" in by_key["DIGIT_5_3"].flags

    normal_cell = by_key["UPPER_C_1"]
    assert normal_cell.flags == []
    assert 0.0 < normal_cell.ink_ratio <= 1.0
    assert normal_cell.sharpness > 45.0
    assert 0.3 < normal_cell.quality_score <= 1.0

    payload = out.to_payload(uuid4())
    assert len(payload.cells) == 186


# ---------------------------------------------------------------------------
# 7. CpuLocalWorker, anti-leak guard, and KaggleWorkerRunner HTTP loop
# ---------------------------------------------------------------------------


def test_cpu_local_worker_and_anti_leak_guard(tmp_path: Path) -> None:
    worker = CpuLocalWorker()
    now = datetime.now(timezone.utc)

    # Anti-leak: forbidden ground_truth field inside payload must raise ValueError
    bad_job = JobClaimPayload(
        job_id=uuid4(),
        school_id=uuid4(),
        kind=TaskKind.GRADE_ANSWER,
        target_queue=TargetQueue.KAGGLE_GPU,
        attempt=1,
        lease_token="lease-bad",
        lease_until=now + timedelta(seconds=120),
        payload={
            "answer_id": str(uuid4()),
            "text_revision": 1,
            "key_version": 1,
            "transcript_text": "Photosynthesis uses light.",
            "ground_truth": "Photosynthesis uses light.",
            "criteria": [{"id": "c1", "description": "Concept", "max_marks": "2.0"}],
        },
    )
    with pytest.raises(ValueError, match="Forbidden evaluation/PII field"):
        worker.execute_job(bad_job)

    # Valid offline GRADE_ANSWER passes shared.grading_validator cleanly
    ans_id = str(uuid4())
    grade_req = {
        "answer_id": ans_id,
        "text_revision": 1,
        "key_version": 1,
        "question_label": "Q1",
        "question_text": "Explain photosynthesis.",
        "reference_answer": "Plants convert light energy to glucose.",
        "max_marks": "2.0",
        "mark_step": "0.5",
        "transcript_text": "Plants convert light energy to glucose using chlorophyll.",
        "criteria": [{"id": "c1", "description": "Core concept", "max_marks": "2.0"}],
    }
    good_job = JobClaimPayload(
        job_id=uuid4(),
        school_id=uuid4(),
        kind=TaskKind.GRADE_ANSWER,
        target_queue=TargetQueue.KAGGLE_GPU,
        attempt=1,
        lease_token="lease-good",
        lease_until=now + timedelta(seconds=120),
        payload=grade_req,
    )
    with pytest.raises(Exception, match="GPU/VLM worker"):
        worker.execute_job(good_job)

    fake_worker = CpuLocalWorker(allow_fake_engine=True)
    grade_out = fake_worker.execute_job(good_job)
    validated = validate_grading_suggestion(grade_req, grade_out)
    assert validated.validation_status.value == "VALID"


def test_kaggle_worker_runner_run_once_and_temp_cleanup(tmp_path: Path) -> None:
    pdf_path = _make_pdf(tmp_path / "staging.pdf", ["Q1 Explain gravity and acceleration."])
    pdf_bytes = pdf_path.read_bytes()
    uploaded: dict[str, bytes] = {}
    submitted_results: list[dict] = []

    job_id = uuid4()
    media_id = uuid4()
    school_id = uuid4()
    now = datetime.now(timezone.utc)
    claim_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal claim_count
        if request.url.path == "/v1/worker/jobs/claim":
            claim_count += 1
            if claim_count > 1:
                return httpx.Response(204)
            payload = JobClaimPayload(
                job_id=job_id,
                school_id=school_id,
                kind=TaskKind.VERIFY_MEDIA,
                target_queue=TargetQueue.CPU_LOCAL,
                attempt=1,
                lease_token="lease-123",
                lease_until=now + timedelta(seconds=120),
                payload={
                    "media_id": str(media_id),
                    "final_key": f"final/{school_id}/PDF_TEMPLATE/{media_id}.pdf",
                },
                download_urls={"staging": "/v1/storage/local/dl-token"},
                upload_urls={"final": "/v1/storage/local/ul-token"},
            )
            return httpx.Response(200, json=payload.model_dump(mode="json"))

        if request.url.path == "/v1/storage/local/dl-token" and request.method == "GET":
            return httpx.Response(200, content=pdf_bytes)

        if request.url.path == "/v1/storage/local/ul-token" and request.method == "PUT":
            uploaded["final"] = request.content
            return httpx.Response(200)

        if request.url.path == f"/v1/worker/jobs/{job_id}/result":
            submitted_results.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"status": "SUCCEEDED"})

        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    runner = KaggleWorkerRunner(
        backend_url="http://testserver",
        worker_id="cpu-test-worker",
        worker_token="test-token",
        http_client=client,
    )
    try:
        assert runner.run_once() is True
        assert runner.run_once() is False
    finally:
        runner.close()

    assert uploaded["final"] == pdf_bytes
    assert len(submitted_results) == 1
    assert submitted_results[0]["output"]["page_count"] == 1
    assert submitted_results[0]["output"]["media_id"] == str(media_id)


@pytest.mark.parametrize("load_fails", [False, True])
def test_manual_worker_loads_before_claiming(monkeypatch, caplog, load_fails):
    import sys
    from worker import worker_kaggle

    events = []

    def load(manager):
        events.append("load")
        if load_fails:
            raise ValueError("fixture-worker-secret")

    def run_once(runner):
        events.append("claim")

    monkeypatch.setattr(ModelManager, "ensure_loaded", load)
    monkeypatch.setattr(KaggleWorkerRunner, "run_once", run_once)
    monkeypatch.setattr(worker_kaggle.signal, "signal", lambda *_: None)
    monkeypatch.setattr(sys, "argv", ["worker", "--gpu", "--prewarm", "--once",
                                      "--worker-token", "fixture-worker-secret"])
    if load_fails:
        with pytest.raises(SystemExit) as caught:
            worker_kaggle.main()
        assert caught.value.code == 1
        assert events == ["load"]
        assert "fixture-worker-secret" not in caplog.text
    else:
        worker_kaggle.main()
        assert events == ["load", "claim"]


# ---------------------------------------------------------------------------
# 8. Kaggle metadata & co-located notebook validation
# ---------------------------------------------------------------------------


def test_kaggle_worker_metadata_is_valid_and_distinct() -> None:
    report = validate_kaggle_metadata()
    assert report.valid is True, f"Metadata errors: {report.errors}"
    assert report.kernel_id == "shivanshtiwari907/ml-lite-exam-worker"
    assert report.code_file == "run_worker_kaggle.ipynb"
    assert "shivanshtiwari907/exam-ocr-datalake" not in report.dataset_sources
    assert "shivanshtiwari907/exam-ocr-8b-model" in report.dataset_sources

    ml_lite_meta_path = Path(r"c:\Users\Shivansh\OneDrive\Desktop\ml_lite\kaggle\kernel-metadata.json")
    if ml_lite_meta_path.is_file():
        ml_lite_meta = json.loads(ml_lite_meta_path.read_text(encoding="utf-8"))
        assert ml_lite_meta["id"] != report.kernel_id


@pytest.mark.parametrize("first_task", ["printed", "text"])
def test_cold_start_disables_handwriting_adapter_before_base_inference(first_task, monkeypatch):
    model = _MockContextPeftModel()
    manager = ModelManager()

    def load():
        manager._model = model
        return model, None

    def generate(**kwargs):
        model.observed_during_inference.append(model.adapter_enabled)
        return '{"ok":true}'

    monkeypatch.setattr(manager, "ensure_loaded", load)
    monkeypatch.setattr(model, "generate_text", generate, raising=False)
    if first_task == "printed":
        manager.transcribe_printed_scan(Image.new("RGB", (400, 400)))
    else:
        manager.run_text_json("Return JSON")
    assert model.observed_during_inference == [False]
    assert model.adapter_enabled is True


@pytest.mark.parametrize("fault", ["missing", "conflict", "stale", "unknown", "duplicate", "none"])
def test_span_page_binding_before_download(tmp_path, monkeypatch, fault):
    from worker.cpu_verifier import WorkerTaskError
    from worker.worker_kaggle import _span_urls

    pages = [{"page_id": str(uuid4()), "media_id": str(uuid4()), "page_revision": 2} for _ in range(2)]
    spans = [{"page_id": p["page_id"], "page_revision": 2} for p in reversed(pages)]
    urls = {pages[0]["page_id"]: "first", pages[1]["media_id"]: "second"}
    if fault == "missing":
        del urls[pages[0]["page_id"]]
    elif fault == "conflict":
        urls[pages[1]["page_id"]] = "first"
    elif fault == "stale":
        spans[1]["page_revision"] = 1
    elif fault == "unknown":
        spans[1]["page_id"] = str(uuid4())
    elif fault == "duplicate":
        pages.append(pages[0])
    job = JobClaimPayload(
        job_id=uuid4(), school_id=uuid4(), kind=TaskKind.OCR_HANDWRITING,
        target_queue=TargetQueue.KAGGLE_GPU, attempt=1, lease_token="test",
        lease_until=datetime.now(timezone.utc) + timedelta(minutes=2),
        payload={"pages": pages, "spans": spans}, download_urls=urls,
    )
    if fault == "none":
        assert _span_urls(job) == ["second", "first"]
        return
    runner = KaggleWorkerRunner(backend_url="http://testserver", worker_token="test", use_gpu=True)
    monkeypatch.setattr(runner, "download_signed", lambda *_: pytest.fail("unexpected download"))
    try:
        with pytest.raises(WorkerTaskError, match="OCR"):
            runner._run_gpu_handwriting_ocr(job, tmp_path)
    finally:
        runner.close()
