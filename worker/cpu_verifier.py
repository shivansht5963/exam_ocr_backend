"""Standalone CPU task handlers and deterministic FakeVlmEngine / CpuLocalWorker for offline CI."""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable
from uuid import UUID

from shared.grading_validator import assert_no_forbidden_grading_fields
from shared.schemas import (
    BankAnalyzeResultPayload,
    CaptureMode,
    CriterionScoreItem,
    GradingSuggestionContract,
    GridSliceResultPayload,
    JobClaimPayload,
    KeyDraftResultPayload,
    MapPagesResultPayload,
    MappingStatus,
    MediaVerifyResultPayload,
    NormBBox,
    OcrResultPayload,
    PageAlignmentItem,
    PdfExtractResultPayload,
    RubricCriterionDef,
    SpanSource,
    SuggestedAnswerItem,
    SuggestedSpanItem,
    TaskKind,
    parse_decimal_mark,
)
from worker.grid_slicer import slice_capture_grid
from worker.ml_bridge import PREPROCESSING_VERSION, PROMPT_VERSION
from worker.pdf_and_template import (
    PdfVerificationError,
    align_printed_template,
    map_ordinary_paper_pages,
    verify_and_extract_pdf_subprocess,
)

DownloadFn = Callable[[str, Path], Path]
UploadFn = Callable[[str, Path, str], None]


class WorkerTaskError(RuntimeError):
    """Structured task failure carrying error_code and retryable flag for /fail."""

    def __init__(self, error_code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.retryable = retryable


def compute_canonical_digest(data: Any) -> str:
    """Deterministic SHA-256 hex digest of a JSON-serializable output dict."""
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _first_url(urls: dict[str, str], preferred_keys: tuple[str, ...]) -> str | None:
    for key in preferred_keys:
        if key in urls and urls[key]:
            return urls[key]
    for val in urls.values():
        if val:
            return val
    return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def handle_verify_media(
    job: JobClaimPayload,
    *,
    work_dir: Path,
    download_fn: DownloadFn,
    upload_fn: UploadFn,
) -> dict[str, Any]:
    """Verify a staged PDF via isolated pypdf subprocess and upload it to final storage."""
    payload = job.payload
    media_id = UUID(str(payload["media_id"]))
    final_key = str(payload["final_key"])
    max_bytes = int(payload.get("max_bytes", 25 * 1024 * 1024))
    max_pages = int(payload.get("max_pages", 30))

    staging_url = _first_url(job.download_urls, ("staging", str(media_id), "source"))
    final_url = _first_url(job.upload_urls, ("final", str(media_id), "target"))
    if not staging_url:
        raise WorkerTaskError("MISSING_DOWNLOAD_URL", "Missing staging download URL.", retryable=False)
    if not final_url:
        raise WorkerTaskError("MISSING_UPLOAD_URL", "Missing final upload URL.", retryable=False)

    local_pdf = work_dir / f"{media_id}.pdf"
    download_fn(staging_url, local_pdf)

    try:
        verified = verify_and_extract_pdf_subprocess(
            local_pdf,
            max_bytes=max_bytes,
            max_pages=max_pages,
        )
    except PdfVerificationError as exc:
        raise WorkerTaskError(exc.error_code, exc.message, retryable=False) from exc

    upload_fn(final_url, local_pdf, "application/pdf")

    result = MediaVerifyResultPayload(
        media_id=media_id,
        verified_size_bytes=verified.size_bytes,
        verified_sha256=verified.sha256,
        mime_type="application/pdf",
        width_px=None,
        height_px=None,
        page_count=verified.page_count,
        final_key=final_key,
    )
    return result.model_dump(mode="json")


def handle_extract_pdf_text(
    job: JobClaimPayload,
    *,
    work_dir: Path,
    download_fn: DownloadFn,
) -> dict[str, Any]:
    """Extract per-page text and low-text OCR fallback flags from a PDF."""
    payload = job.payload
    source_media_id = UUID(str(payload.get("source_media_id") or payload["media_id"]))
    pdf_url = _first_url(job.download_urls, (str(source_media_id), "source", "pdf", "final"))
    if not pdf_url:
        raise WorkerTaskError("MISSING_DOWNLOAD_URL", "Missing PDF download URL.", retryable=False)

    local_pdf = work_dir / f"{source_media_id}.pdf"
    download_fn(pdf_url, local_pdf)

    try:
        verified = verify_and_extract_pdf_subprocess(local_pdf)
    except PdfVerificationError as exc:
        raise WorkerTaskError(exc.error_code, exc.message, retryable=False) from exc

    result = PdfExtractResultPayload(
        source_media_id=source_media_id,
        page_count=verified.page_count,
        pages=verified.pages,
        extracted_questions=verified.extracted_questions,
    )
    return result.model_dump(mode="json")


def handle_map_submission_pages(
    job: JobClaimPayload,
    *,
    work_dir: Path,
    download_fn: DownloadFn,
    page_ocr_fn: Callable[[Path, dict[str, Any]], str] | None = None,
) -> dict[str, Any]:
    """Align printed template pages or parse ordinary-paper multi-page question spans."""
    payload = job.payload
    submission_id = UUID(str(payload["submission_id"]))
    submission_revision = int(payload.get("submission_revision", 1))
    capture_mode = CaptureMode(str(payload.get("capture_mode", CaptureMode.ORDINARY_PAPER.value)))
    pages = list(payload.get("pages", []))
    expected_labels = [str(x) for x in payload.get("expected_labels", [])]

    alignments: list[PageAlignmentItem] = []

    if capture_mode == CaptureMode.TEMPLATE_FIRST:
        template_layout = dict(payload.get("template_layout", {}))
        spans_by_label: dict[str, list[SuggestedSpanItem]] = {lbl: [] for lbl in expected_labels}

        for idx, page in enumerate(sorted(pages, key=lambda p: int(p.get("page_number", 1)))):
            page_id = UUID(str(page["page_id"]))
            page_num = int(page.get("page_number", idx + 1))
            page_rev = int(page.get("page_revision", 1))
            media_id = str(page.get("media_id", ""))
            url = (
                job.download_urls.get(str(page_id))
                or job.download_urls.get(media_id)
                or job.download_urls.get(f"page_{page_num}")
                or _first_url(job.download_urls, (str(page_id), media_id))
            )
            if not url:
                alignments.append(
                    PageAlignmentItem(
                        page_id=page_id,
                        page_revision=page_rev,
                        aligned=False,
                        homography=None,
                        quality_warnings=["missing_page_download_url"],
                    )
                )
                continue

            img_path = work_dir / f"page_{page_num}_{page_id}.png"
            download_fn(url, img_path)
            aligned_res = align_printed_template(
                img_path,
                template_layout,
                page_number=page_num if template_layout.get("multi_page") else None,
            )
            alignments.append(
                PageAlignmentItem(
                    page_id=page_id,
                    page_revision=page_rev,
                    aligned=aligned_res.aligned,
                    homography=aligned_res.homography,
                    quality_warnings=aligned_res.quality_warnings,
                )
            )
            for box in aligned_res.mapped_boxes:
                lbl = str(box["question_label"])
                spans_by_label.setdefault(lbl, []).append(
                    SuggestedSpanItem(
                        page_id=page_id,
                        page_revision=page_rev,
                        span_order=len(spans_by_label.get(lbl, [])) + 1,
                        norm_bbox=box["norm_bbox"],
                        source=SpanSource.TEMPLATE_BOX,
                        is_confirmed=bool(box["is_confirmed"]),
                    )
                )

        ordered_labels = expected_labels or list(spans_by_label.keys())
        suggested_answers = [
            SuggestedAnswerItem(
                question_label=lbl,
                mapping_status=(
                    MappingStatus.MAPPED
                    if spans_by_label.get(lbl)
                    else MappingStatus.POTENTIALLY_BLANK
                ),
                spans=spans_by_label.get(lbl, []),
            )
            for lbl in ordered_labels
        ]
    else:
        raw_ocr_texts = payload.get("ocr_texts")
        page_texts: dict[int, Any] = {}
        for idx, page in enumerate(sorted(pages, key=lambda p: int(p.get("page_number", 1)))):
            page_id = UUID(str(page["page_id"]))
            page_num = int(page.get("page_number", idx + 1))
            page_rev = int(page.get("page_revision", 1))
            alignments.append(
                PageAlignmentItem(
                    page_id=page_id,
                    page_revision=page_rev,
                    aligned=True,
                    homography=None,
                    quality_warnings=[],
                )
            )
            if isinstance(raw_ocr_texts, dict):
                if str(page_num) in raw_ocr_texts:
                    page_texts[page_num] = raw_ocr_texts[str(page_num)]
                    continue
                if page_num in raw_ocr_texts:
                    page_texts[page_num] = raw_ocr_texts[page_num]
                    continue
                if str(page_id) in raw_ocr_texts:
                    page_texts[page_num] = raw_ocr_texts[str(page_id)]
                    continue
            if "ocr_text" in page:
                page_texts[page_num] = page["ocr_text"]
                continue

            media_id = str(page.get("media_id", ""))
            url = (
                job.download_urls.get(str(page_id))
                or job.download_urls.get(media_id)
                or job.download_urls.get(f"page_{page_num}")
            )
            if url and page_ocr_fn is not None:
                img_path = work_dir / f"page_{page_num}_{page_id}.png"
                download_fn(url, img_path)
                page_texts[page_num] = page_ocr_fn(img_path, page)
            else:
                page_texts[page_num] = ""

        suggested_answers = map_ordinary_paper_pages(pages, page_texts, expected_labels)

    result = MapPagesResultPayload(
        submission_id=submission_id,
        submission_revision=submission_revision,
        capture_mode=capture_mode,
        alignments=alignments,
        suggested_answers=suggested_answers,
    )
    return result.model_dump(mode="json")


def handle_slice_capture_grid(
    job: JobClaimPayload,
    *,
    work_dir: Path,
    download_fn: DownloadFn,
    upload_fn: UploadFn | None = None,
) -> dict[str, Any]:
    """Deterministically align and slice a 186-box calibration capture sheet."""
    payload = job.payload
    capture_sheet_id = UUID(str(payload["capture_sheet_id"]))
    template_layout = payload.get("template_layout")
    key_prefix = str(payload.get("key_prefix", f"capture/{capture_sheet_id}"))

    sheet_url = _first_url(job.download_urls, ("sheet", "source", str(capture_sheet_id)))
    if not sheet_url:
        raise WorkerTaskError("MISSING_DOWNLOAD_URL", "Missing capture sheet download URL.", retryable=False)

    sheet_path = work_dir / f"{capture_sheet_id}.png"
    download_fn(sheet_url, sheet_path)

    crops_dir = work_dir / "crops"
    sliced = slice_capture_grid(
        sheet_path,
        template_layout=template_layout,
        output_dir=crops_dir,
        key_prefix=key_prefix,
    )

    if upload_fn is not None and job.upload_urls:
        for safe_key, crop_path in sliced.crop_paths.items():
            # Support either UPPER_A_1 or A_1 keys in upload_urls
            short_key = safe_key.split("_", 1)[1] if "_" in safe_key else safe_key
            up_url = job.upload_urls.get(safe_key) or job.upload_urls.get(short_key)
            if up_url:
                upload_fn(up_url, crop_path, "image/png")

    result = sliced.to_payload(capture_sheet_id)
    return result.model_dump(mode="json")


class FakeVlmEngine:
    """Deterministic offline VLM engine for CI and T01-T08 tests without GPU/Groq."""

    model_revision = "fake-qwen3-vl-8b"
    adapter_revision = "fake-exam-ocr-8b-v1"

    def ocr_handwriting(self, image_path: Path | None, context: dict[str, Any]) -> str:
        if context.get("fake_ocr_text") is not None:
            return str(context["fake_ocr_text"])
        if image_path is not None and image_path.is_file():
            digest = _sha256_file(image_path)[:8]
            return f"Handwritten answer transcribed deterministically ({digest})."
        return "Handwritten answer transcribed deterministically."

    def ocr_printed_scan(self, image_path: Path | None, context: dict[str, Any]) -> str:
        if context.get("fake_ocr_text") is not None:
            return str(context["fake_ocr_text"])
        return "Q1. Explain the core mechanism and provide one example. [2 marks]"

    def analyze_question_bank(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert_no_forbidden_grading_fields(payload)
        bank_id = UUID(str(payload["bank_id"]))
        texts = payload.get("extracted_texts") or []
        questions: list[dict[str, Any]] = []
        for idx, item in enumerate(texts, start=1):
            txt = item.get("text") if isinstance(item, dict) else str(item)
            if str(txt).strip():
                questions.append(
                    {
                        "label": f"Q{idx}",
                        "prompt_text": str(txt).strip()[:500],
                        "question_type": "SHORT_ANSWER",
                        "max_marks": "2.0",
                        "mark_step": "0.5",
                    }
                )
        if not questions:
            questions.append(
                {
                    "label": "Q1",
                    "prompt_text": "Define photosynthesis and write its word equation.",
                    "question_type": "SHORT_ANSWER",
                    "max_marks": "2.0",
                    "mark_step": "0.5",
                }
            )
        return BankAnalyzeResultPayload(
            bank_id=bank_id,
            summary={"question_count": len(questions), "source": "fake_vlm_offline"},
            questions=questions,
            duplicate_warnings=[],
        ).model_dump(mode="json")

    def generate_answer_key(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert_no_forbidden_grading_fields(payload)
        question_id = UUID(str(payload["question_id"]))
        question_version_id = UUID(str(payload["question_version_id"]))
        max_marks = parse_decimal_mark(payload.get("max_marks", "2.0"))
        prompt_text = str(payload.get("prompt_text", "Question"))
        criterion = RubricCriterionDef(
            id="c1",
            description=f"Key concept for: {prompt_text[:80]}",
            max_marks=max_marks,
            alternatives=[],
        )
        return KeyDraftResultPayload(
            question_id=question_id,
            question_version_id=question_version_id,
            reference_text=f"Reference answer covering {prompt_text[:120]}.",
            criteria=[criterion],
            warnings=[],
        ).model_dump(mode="json")

    def grade_answer(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert_no_forbidden_grading_fields(payload)
        transcript = str(payload.get("transcript_text", "")).strip()
        criteria_raw = payload.get("criteria", [])
        answer_id = str(payload["answer_id"])
        text_revision = int(payload["text_revision"])
        key_version = int(payload["key_version"])

        quote = transcript[: min(len(transcript), 48)].strip()
        scored: list[CriterionScoreItem] = []
        for raw_c in criteria_raw:
            c = RubricCriterionDef.model_validate(raw_c)
            if quote:
                marks = c.max_marks
                evidence = quote
            else:
                marks = Decimal("0.00")
                evidence = ""
            scored.append(CriterionScoreItem(id=c.id, marks=marks, evidence=evidence))

        return GradingSuggestionContract(
            answer_id=answer_id,
            text_revision=text_revision,
            key_version=key_version,
            criteria=scored,
            warnings=[],
            ai_confidence=0.9 if quote else 0.2,
            reasoning="Deterministic offline rubric scoring with verbatim transcript quote.",
        ).model_dump(mode="json")


class CpuLocalWorker:
    """Offline CPU task executor for VERIFY_MEDIA, EXTRACT_PDF_TEXT, MAP_SUBMISSION_PAGES, SLICE_CAPTURE_GRID, and FakeVLM."""

    def __init__(
        self,
        *,
        download_fn: DownloadFn | None = None,
        upload_fn: UploadFn | None = None,
        fake_vlm: FakeVlmEngine | None = None,
    ) -> None:
        self._download_fn = download_fn or self._default_download
        self._upload_fn = upload_fn or self._default_upload
        self.fake_vlm = fake_vlm or FakeVlmEngine()

    @staticmethod
    def _default_download(url: str, dest: Path) -> Path:
        src = Path(url)
        if src.is_file():
            dest.write_bytes(src.read_bytes())
            return dest
        import httpx

        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
        return dest

    @staticmethod
    def _default_upload(url: str, src: Path, content_type: str) -> None:
        if not url.startswith(("http://", "https://")):
            dest = Path(url)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(src.read_bytes())
            return
        import httpx

        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            resp = client.put(
                url,
                content=src.read_bytes(),
                headers={"Content-Type": content_type},
            )
            resp.raise_for_status()

    def execute_job(self, job: JobClaimPayload) -> dict[str, Any]:
        """Execute a claimed job inside an isolated temp directory cleaned up in finally."""
        assert_no_forbidden_grading_fields(job.payload)
        start = time.perf_counter()

        with tempfile.TemporaryDirectory(prefix="ml_lite_worker_") as tmp:
            work_dir = Path(tmp)
            kind = job.kind

            if kind == TaskKind.VERIFY_MEDIA:
                return handle_verify_media(
                    job,
                    work_dir=work_dir,
                    download_fn=self._download_fn,
                    upload_fn=self._upload_fn,
                )

            if kind == TaskKind.EXTRACT_PDF_TEXT:
                return handle_extract_pdf_text(
                    job,
                    work_dir=work_dir,
                    download_fn=self._download_fn,
                )

            if kind == TaskKind.MAP_SUBMISSION_PAGES:
                return handle_map_submission_pages(
                    job,
                    work_dir=work_dir,
                    download_fn=self._download_fn,
                    page_ocr_fn=lambda img_path, page: self.fake_vlm.ocr_handwriting(
                        img_path, page
                    ),
                )

            if kind == TaskKind.SLICE_CAPTURE_GRID:
                return handle_slice_capture_grid(
                    job,
                    work_dir=work_dir,
                    download_fn=self._download_fn,
                    upload_fn=self._upload_fn,
                )

            if kind in (TaskKind.OCR_HANDWRITING, TaskKind.OCR_WRITING_SAMPLE):
                img_url = _first_url(job.download_urls, ("crop", "page", "source"))
                img_path: Path | None = None
                crop_digest = hashlib.sha256(str(job.job_id).encode("utf-8")).hexdigest()
                if img_url:
                    img_path = work_dir / "ocr_input.png"
                    self._download_fn(img_url, img_path)
                    crop_digest = _sha256_file(img_path)
                raw_text = self.fake_vlm.ocr_handwriting(img_path, job.payload)
                elapsed_ms = int((time.perf_counter() - start) * 1000)
                return OcrResultPayload(
                    page_id=UUID(str(job.payload["page_id"])) if job.payload.get("page_id") else None,
                    answer_id=UUID(str(job.payload["answer_id"])) if job.payload.get("answer_id") else None,
                    text_revision=int(job.payload["text_revision"]) if job.payload.get("text_revision") is not None else None,
                    crop_digest=crop_digest,
                    engine="fake_vlm_cpu",
                    model_revision=self.fake_vlm.model_revision,
                    adapter_revision=self.fake_vlm.adapter_revision,
                    preprocessing_version=PREPROCESSING_VERSION,
                    prompt_version=PROMPT_VERSION,
                    raw_text=raw_text,
                    warnings=[],
                    duration_ms=elapsed_ms,
                ).model_dump(mode="json")

            if kind == TaskKind.OCR_PRINTED_SCAN:
                img_url = _first_url(job.download_urls, ("source", "page"))
                img_path = None
                crop_digest = hashlib.sha256(str(job.job_id).encode("utf-8")).hexdigest()
                if img_url:
                    img_path = work_dir / "scan_input.png"
                    self._download_fn(img_url, img_path)
                    crop_digest = _sha256_file(img_path)
                raw_text = self.fake_vlm.ocr_printed_scan(img_path, job.payload)
                elapsed_ms = int((time.perf_counter() - start) * 1000)
                return OcrResultPayload(
                    page_id=UUID(str(job.payload["page_id"])) if job.payload.get("page_id") else None,
                    crop_digest=crop_digest,
                    engine="fake_vlm_cpu_base",
                    model_revision=self.fake_vlm.model_revision,
                    adapter_revision=None,
                    preprocessing_version="raw_resized_v1",
                    prompt_version="printed_scan_v1",
                    raw_text=raw_text,
                    warnings=[],
                    duration_ms=elapsed_ms,
                ).model_dump(mode="json")

            if kind == TaskKind.ANALYZE_QUESTION_BANK:
                return self.fake_vlm.analyze_question_bank(job.payload)

            if kind == TaskKind.GENERATE_ANSWER_KEY:
                return self.fake_vlm.generate_answer_key(job.payload)

            if kind == TaskKind.GRADE_ANSWER:
                return self.fake_vlm.grade_answer(job.payload)

            if kind == TaskKind.GENERATE_WRITING_PROFILE:
                return {
                    "student_id": str(job.payload.get("student_id", "")),
                    "writing_style_summary": "Consistent medium-slant handwriting profile.",
                    "warnings": [],
                }

        raise WorkerTaskError("UNSUPPORTED_TASK_KIND", f"Unsupported task kind: {job.kind}", retryable=False)


__all__ = [
    "CpuLocalWorker",
    "FakeVlmEngine",
    "WorkerTaskError",
    "compute_canonical_digest",
    "handle_extract_pdf_text",
    "handle_map_submission_pages",
    "handle_slice_capture_grid",
    "handle_verify_media",
]
