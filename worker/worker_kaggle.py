"""Headless HTTPS pull worker for Kaggle GPU and local CPU execution.

Implements:
- ``POST /v1/worker/jobs/claim`` polling with adaptive idle backoff (2s -> 5s -> 15s -> 30s)
- Background 30s heartbeat daemon thread (``POST /v1/worker/jobs/{id}/heartbeat``)
- Signed GET/PUT object transfers via ``httpx`` (never logged)
- Strict temporary directory cleanup in ``finally``
- Single-pass ``run_once()`` for deterministic testing and graceful shutdown
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import re
import shutil
import signal
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Sequence
from uuid import UUID, uuid4

import httpx
from PIL import Image

from shared.grading_validator import assert_no_forbidden_grading_fields
from shared.schemas import (
    BankAnalyzeResultPayload,
    GradingSuggestionContract,
    JobClaimPayload,
    JobFailRequest,
    JobResultSubmitRequest,
    KeyDraftResultPayload,
    OcrResultPayload,
    TaskKind,
    WorkerClaimRequest,
    WorkerHeartbeatRequest,
)
from worker.cpu_verifier import (
    CpuLocalWorker,
    FakeVlmEngine,
    WorkerTaskError,
    compute_canonical_digest,
    handle_extract_pdf_text,
    handle_map_submission_pages,
    handle_slice_capture_grid,
    handle_verify_media,
)
from worker.ml_bridge import PREPROCESSING_VERSION, PROMPT_VERSION
from worker.model_manager import ModelManager
from worker.page_reads import PageReads

logger = logging.getLogger("worker.kaggle")

_SENSITIVE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(https?://[^\s\"'<>?]+)\?[^\s\"'<>]+"), r"\1?[REDACTED]"),
    (
        re.compile(
            r"([?&](?:sig|token|x-amz-[a-z0-9\-]+|awsaccesskeyid|signature|expires)=)[^&\s\"'<>]+",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
    (re.compile(r"\bgsk_[A-Za-z0-9_\-]{8,}\b"), "gsk_[REDACTED]"),
)


def redact_worker_text(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Strip signed URL query parameters, bearer tokens, and API secrets from worker logs/errors."""
    cleaned = str(text or "")
    for pat, repl in _SENSITIVE_PATTERNS:
        cleaned = pat.sub(repl, cleaned)
    for secret in extra_secrets:
        if secret and len(secret) >= 6 and secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


class _WorkerSecretRedactingFilter(logging.Filter):
    def __init__(self, extra_secrets: Sequence[str] = ()) -> None:
        super().__init__()
        self._extra_secrets = [s for s in extra_secrets if s and len(s) >= 6]

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            redacted = redact_worker_text(rendered, self._extra_secrets)
            if redacted != rendered:
                record.msg = redacted
                record.args = ()
            if record.exc_info and record.exc_info[1] is not None:
                err_msg = str(record.exc_info[1])
                if redact_worker_text(err_msg, self._extra_secrets) != err_msg:
                    record.exc_info = None
        except Exception:
            pass
        return True


def _configure_worker_logging(extra_secrets: Sequence[str] = ()) -> None:
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    redacting_filter = _WorkerSecretRedactingFilter(extra_secrets)
    for target_logger in (logger, logging.getLogger("worker")):
        if not any(isinstance(f, _WorkerSecretRedactingFilter) for f in target_logger.filters):
            target_logger.addFilter(redacting_filter)

DEFAULT_IDLE_BACKOFF_SECONDS: tuple[float, ...] = (2.0, 5.0, 15.0, 30.0)
DEFAULT_HEARTBEAT_INTERVAL_SECONDS: float = 30.0

ALL_WORKER_SKILLS: tuple[TaskKind, ...] = (
    TaskKind.VERIFY_MEDIA,
    TaskKind.EXTRACT_PDF_TEXT,
    TaskKind.OCR_HANDWRITING,
    TaskKind.OCR_PRINTED_SCAN,
    TaskKind.MAP_SUBMISSION_PAGES,
    TaskKind.ANALYZE_QUESTION_BANK,
    TaskKind.GENERATE_ANSWER_KEY,
    TaskKind.GRADE_ANSWER,
    TaskKind.SLICE_CAPTURE_GRID,
    TaskKind.OCR_WRITING_SAMPLE,
    TaskKind.GENERATE_WRITING_PROFILE,
)

CPU_ONLY_SKILLS: tuple[TaskKind, ...] = (
    TaskKind.VERIFY_MEDIA,
    TaskKind.EXTRACT_PDF_TEXT,
    TaskKind.MAP_SUBMISSION_PAGES,
    TaskKind.SLICE_CAPTURE_GRID,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _crop_by_norm_bbox(image_path: Path, norm_bbox: dict[str, Any], dest_path: Path) -> Path:
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        x = float(norm_bbox.get("x", 0.0))
        y = float(norm_bbox.get("y", 0.0))
        bw = float(norm_bbox.get("w", 1.0))
        bh = float(norm_bbox.get("h", 1.0))
        left = max(0, int(round(x * w)))
        top = max(0, int(round(y * h)))
        right = min(w, max(left + 1, int(round((x + bw) * w))))
        bottom = min(h, max(top + 1, int(round((y + bh) * h))))
        cropped = rgb.crop((left, top, right, bottom))
        cropped.save(dest_path, format="PNG")
    return dest_path


def _span_urls(job: JobClaimPayload) -> list[str]:
    """Resolve every span before downloading any page. Never borrow another page."""
    pages = job.payload.get("pages") or []
    by_id = {str(p["page_id"]): p for p in pages if p.get("page_id")}
    if len(by_id) != len(pages):
        raise WorkerTaskError("INVALID_OCR_INPUT", "Ambiguous OCR page list.", retryable=False)
    resolved = []
    for span in job.payload["spans"]:
        pid = str(span.get("page_id") or "")
        page = by_id.get(pid, {})
        if not pid or (pages and not page) or (
            "page_revision" in span and "page_revision" in page
            and span["page_revision"] != page["page_revision"]
        ):
            raise WorkerTaskError("INVALID_OCR_INPUT", "Unknown or stale OCR page.", retryable=False)
        keys = [pid]
        if page.get("media_id"):
            keys.append(str(page["media_id"]))
        urls = {job.download_urls[k] for k in keys if job.download_urls.get(k)}
        if len(urls) != 1:
            raise WorkerTaskError("MISSING_OCR_INPUT", "Missing or conflicting OCR page URLs.", retryable=False)
        resolved.append(urls.pop())
    return resolved


def _single_input(urls: dict[str, str], *aliases: str) -> str:
    for key in aliases:
        if urls.get(key):
            return urls[key]
    unique = set(filter(None, urls.values()))
    if len(unique) != 1:
        raise WorkerTaskError("MISSING_OCR_INPUT", "Missing or ambiguous OCR input.", retryable=False)
    return unique.pop()


class KaggleWorkerRunner:
    """Pull-based HTTPS worker driving CPU and GPU/VLM tasks with 30s heartbeats."""

    def __init__(
        self,
        *,
        backend_url: str,
        worker_id: str | None = None,
        worker_token: str,
        skills: Sequence[TaskKind] | None = None,
        use_gpu: bool = False,
        model_manager: ModelManager | None = None,
        fake_vlm: FakeVlmEngine | None = None,
        allow_fake_engine: bool = False,
        heartbeat_interval_seconds: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
        idle_backoff_seconds: Sequence[float] = DEFAULT_IDLE_BACKOFF_SECONDS,
        http_client: httpx.Client | None = None,
    ) -> None:
        if fake_vlm is not None and not allow_fake_engine:
            raise ValueError("FakeVlmEngine requires explicit allow_fake_engine=True opt-in.")
        self.backend_url = backend_url.rstrip("/")
        self.worker_id = worker_id or f"worker-{uuid4().hex[:8]}"
        self.worker_token = worker_token
        self.use_gpu = bool(use_gpu)
        self.allow_fake_engine = bool(allow_fake_engine)
        self.skills = (
            list(skills)
            if skills is not None
            else (list(ALL_WORKER_SKILLS) if self.use_gpu else list(CPU_ONLY_SKILLS))
        )
        self._page_reads = PageReads()
        self.model_manager = model_manager or (ModelManager.from_env() if self.use_gpu else None)
        self.fake_vlm = fake_vlm if fake_vlm is not None else (FakeVlmEngine() if self.allow_fake_engine else None)
        self.heartbeat_interval_seconds = float(heartbeat_interval_seconds)
        self.idle_backoff_seconds = tuple(float(s) for s in idle_backoff_seconds) or (2.0,)
        _configure_worker_logging((self.worker_token,))

        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=60.0, follow_redirects=True)
        self._stop_event = threading.Event()
        self._backoff_idx = 0
        self._connected = False

    def close(self) -> None:
        self._stop_event.set()
        self._page_reads.entries.clear()
        if self._owns_client:
            self._client.close()

    def stop(self) -> None:
        self._stop_event.set()

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.worker_token}"}

    def _resolve_signed_url(self, url: str) -> str:
        if url.startswith(("http://", "https://")):
            return url
        if url.startswith("/"):
            return f"{self.backend_url}{url}"
        return f"{self.backend_url}/{url}"

    def download_signed(self, url: str, dest: Path) -> Path:
        target = self._resolve_signed_url(url)
        try:
            resp = self._client.get(target)
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise WorkerTaskError(
                "STORAGE_DOWNLOAD_FAILED",
                redact_worker_text(
                    f"Signed download failed with HTTP {exc.response.status_code}",
                    (self.worker_token,),
                ),
                retryable=exc.response.status_code >= 500,
            ) from None
        except httpx.HTTPError as exc:
            raise WorkerTaskError(
                "STORAGE_DOWNLOAD_FAILED",
                redact_worker_text(f"Signed download transport error: {type(exc).__name__}", (self.worker_token,)),
                retryable=True,
            ) from None
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(resp.content)
        return dest

    def upload_signed(self, url: str, src: Path, content_type: str) -> None:
        target = self._resolve_signed_url(url)
        try:
            resp = self._client.put(
                target,
                content=src.read_bytes(),
                headers={"Content-Type": content_type},
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise WorkerTaskError(
                "STORAGE_UPLOAD_FAILED",
                redact_worker_text(
                    f"Signed upload failed with HTTP {exc.response.status_code}",
                    (self.worker_token,),
                ),
                retryable=exc.response.status_code >= 500,
            ) from None
        except httpx.HTTPError as exc:
            raise WorkerTaskError(
                "STORAGE_UPLOAD_FAILED",
                redact_worker_text(f"Signed upload transport error: {type(exc).__name__}", (self.worker_token,)),
                retryable=True,
            ) from None

    def claim_job(self, *, release_if_empty=False) -> JobClaimPayload | None:
        req = WorkerClaimRequest(
            worker_id=self.worker_id,
            skills=self.skills,
            max_jobs=1,
            release_if_empty=release_if_empty,
        )
        resp = self._client.post(
            f"{self.backend_url}/v1/worker/jobs/claim",
            json=req.model_dump(mode="json"),
            headers=self._auth_headers(),
        )
        resp.raise_for_status()
        if not self._connected:
            self._connected = True
            logger.info("Folio worker online. Railway accepted the queue connection.")
        if resp.status_code == 204:
            return None
        data = resp.json()
        if isinstance(data, list):
            if not data:
                return None
            data = data[0]
        elif isinstance(data, dict) and "jobs" in data:
            jobs = data["jobs"]
            if not jobs:
                return None
            data = jobs[0]
        return JobClaimPayload.model_validate(data)

    def send_heartbeat(self, job_id: UUID, lease_token: str) -> bool:
        req = WorkerHeartbeatRequest(worker_id=self.worker_id, lease_token=lease_token)
        resp = self._client.post(
            f"{self.backend_url}/v1/worker/jobs/{job_id}/heartbeat",
            json=req.model_dump(mode="json"),
            headers=self._auth_headers(),
        )
        if resp.status_code == 409:
            return False
        resp.raise_for_status()
        return True

    def submit_result(self, job_id: UUID, lease_token: str, output: dict[str, Any]) -> dict[str, Any]:
        digest = compute_canonical_digest(output)
        req = JobResultSubmitRequest(
            worker_id=self.worker_id,
            lease_token=lease_token,
            result_digest=digest,
            output=output,
        )
        resp = self._client.post(
            f"{self.backend_url}/v1/worker/jobs/{job_id}/result",
            json=req.model_dump(mode="json"),
            headers=self._auth_headers(),
        )
        resp.raise_for_status()
        return resp.json() if resp.content else {"status": "SUCCEEDED"}

    def submit_failure(
        self,
        job_id: UUID,
        lease_token: str,
        *,
        error_code: str,
        error_message: str,
        retryable: bool,
    ) -> dict[str, Any]:
        safe_message = redact_worker_text(error_message, (self.worker_token,))[:1000]
        req = JobFailRequest(
            worker_id=self.worker_id,
            lease_token=lease_token,
            error_code=error_code,
            error_message=safe_message,
            retryable=retryable,
        )
        resp = self._client.post(
            f"{self.backend_url}/v1/worker/jobs/{job_id}/fail",
            json=req.model_dump(mode="json"),
            headers=self._auth_headers(),
        )
        resp.raise_for_status()
        return resp.json() if resp.content else {"status": "FAILED"}

    def _start_heartbeat_thread(
        self,
        job_id: UUID,
        lease_token: str,
    ) -> tuple[threading.Event, threading.Thread]:
        done_event = threading.Event()

        def _beat() -> None:
            while not done_event.wait(self.heartbeat_interval_seconds):
                if self._stop_event.is_set():
                    break
                try:
                    ok = self.send_heartbeat(job_id, lease_token)
                    if not ok:
                        logger.warning("Heartbeat rejected (409) for job_id=%s", job_id)
                        break
                except Exception as exc:
                    logger.warning("Heartbeat error for job_id=%s: %s", job_id, type(exc).__name__)

        thread = threading.Thread(
            target=_beat,
            name=f"worker-hb-{str(job_id)[:8]}",
            daemon=True,
        )
        thread.start()
        return done_event, thread

    def _execute_job_in_workdir(self, job: JobClaimPayload, work_dir: Path) -> dict[str, Any]:
        assert_no_forbidden_grading_fields(job.payload)
        kind = job.kind

        if kind == TaskKind.VERIFY_MEDIA:
            return handle_verify_media(
                job,
                work_dir=work_dir,
                download_fn=self.download_signed,
                upload_fn=self.upload_signed,
            )

        if kind == TaskKind.EXTRACT_PDF_TEXT:
            return handle_extract_pdf_text(
                job,
                work_dir=work_dir,
                download_fn=self.download_signed,
            )

        if kind == TaskKind.MAP_SUBMISSION_PAGES:
            reads = []

            def _page_ocr(img_path: Path, page: dict[str, Any]) -> str:
                if self.use_gpu and self.model_manager is not None:
                    result = self.model_manager.transcribe_handwriting(img_path)
                    if len(job.payload.get("pages", [])) == 1 and job.payload.get("submission_revision"):
                        reads.append((_sha256_file(img_path), result))
                    return result.raw_text
                if self.allow_fake_engine and self.fake_vlm is not None:
                    return self.fake_vlm.ocr_handwriting(img_path, page)
                return ""

            mapping = handle_map_submission_pages(
                job,
                work_dir=work_dir,
                download_fn=self.download_signed,
                page_ocr_fn=_page_ocr,
            )
            if len(reads) == 1:
                self._page_reads.remember(job, *reads[0], mapping)
            return mapping

        if kind == TaskKind.SLICE_CAPTURE_GRID:
            return handle_slice_capture_grid(
                job,
                work_dir=work_dir,
                download_fn=self.download_signed,
                upload_fn=self.upload_signed,
            )

        if self.use_gpu and self.model_manager is not None:
            if kind in (TaskKind.OCR_HANDWRITING, TaskKind.OCR_WRITING_SAMPLE):
                return self._run_gpu_handwriting_ocr(job, work_dir)
            if kind == TaskKind.OCR_PRINTED_SCAN:
                return self._run_gpu_printed_scan_ocr(job, work_dir)
            if kind in (
                TaskKind.ANALYZE_QUESTION_BANK,
                TaskKind.GENERATE_ANSWER_KEY,
                TaskKind.GRADE_ANSWER,
                TaskKind.GENERATE_WRITING_PROFILE,
            ):
                prompt = json_prompt_for_task(kind, job.payload)
                validator = _json_validator_for_task(kind)
                try:
                    return self.model_manager.run_text_json(prompt, validator=validator)
                except ValueError as exc:
                    raise WorkerTaskError(
                        "MALFORMED_MODEL_OUTPUT",
                        redact_worker_text(str(exc), (self.worker_token,)),
                        retryable=False,
                    ) from None

        # CPU / explicit test fake fallback path
        local_worker = CpuLocalWorker(
            download_fn=self.download_signed,
            upload_fn=self.upload_signed,
            fake_vlm=self.fake_vlm,
            allow_fake_engine=self.allow_fake_engine,
        )
        return local_worker.execute_job(job)

    def _run_gpu_handwriting_ocr(self, job: JobClaimPayload, work_dir: Path) -> dict[str, Any]:
        assert self.model_manager is not None
        payload = job.payload
        spans = payload.get("spans") or []
        crop_paths: list[Path] = []
        structured = (job.kind == TaskKind.OCR_HANDWRITING and
                      getattr(getattr(self.model_manager, "profile", None), "OCR_STRUCTURED_ANSWERS", False))
        reused = None

        if spans:
            for idx, (span, url) in enumerate(zip(spans, _span_urls(job), strict=True)):
                raw_page = work_dir / f"span_page_{idx}.png"
                self.download_signed(url, raw_page)
                if not structured and len(spans) == 1 and self._page_reads.entries:
                    reused = self._page_reads.take(job, _sha256_file(raw_page))
                nb = span.get("norm_bbox")
                if nb:
                    crop_path = work_dir / f"span_crop_{idx}.png"
                    _crop_by_norm_bbox(raw_page, nb, crop_path)
                    crop_paths.append(crop_path)
                else:
                    crop_paths.append(raw_page)
        elif job.download_urls:
            url = _single_input(job.download_urls, "crop", "page", "source")
            raw_img = work_dir / "ocr_input.png"
            self.download_signed(url, raw_img)
            if payload.get("norm_bbox"):
                crop_path = work_dir / "ocr_crop.png"
                _crop_by_norm_bbox(raw_img, payload["norm_bbox"], crop_path)
                crop_paths.append(crop_path)
            else:
                crop_paths.append(raw_img)

        if not crop_paths:
            raise WorkerTaskError("MISSING_OCR_INPUT", "No image input URL provided for OCR.", retryable=False)

        texts: list[str] = []
        warnings: list[str] = []
        total_ms = 0
        retry_used = False
        alternates: list[str] = []
        digest_hasher = hashlib.sha256()

        for part, cpath in enumerate(crop_paths, 1):
            digest_hasher.update(_sha256_file(cpath).encode("utf-8"))
            if structured:
                res = self.model_manager.read_answer(cpath)
                warnings.extend(f"review:{part}:{w}" for w in res.warnings)
            else:
                res = reused or self.model_manager.transcribe_handwriting(cpath)
                warnings.extend(res.warnings)
                inspect = getattr(self.model_manager, "review_ink", None)
                if inspect and job.kind == TaskKind.OCR_HANDWRITING:
                    warnings.extend(f"review:{part}:{flag}" for flag in inspect(cpath))
            texts.append(res.raw_text)
            total_ms += res.duration_ms
            retry_used = retry_used or res.retry_used
            if res.alternate_text is not None:
                alternates.append(res.alternate_text)

        return OcrResultPayload(
            page_id=UUID(str(payload["page_id"])) if payload.get("page_id") else None,
            answer_id=UUID(str(payload["answer_id"])) if payload.get("answer_id") else None,
            text_revision=int(payload["text_revision"]) if payload.get("text_revision") is not None else None,
            crop_digest=digest_hasher.hexdigest(),
            engine="vlm_page_segment" if reused else ("vlm_lora" if self.model_manager.adapter_id else "vlm_base"),
            model_revision=getattr(self.model_manager, "model_revision", self.model_manager.base_model_id),
            adapter_revision=getattr(self.model_manager, "adapter_revision", self.model_manager.adapter_id),
            preprocessing_version="original_ink_v1" if structured else PREPROCESSING_VERSION,
            prompt_version="answer_json_v2" if structured else PROMPT_VERSION,
            raw_text="\n".join(t for t in texts if t),
            warnings=warnings,
            duration_ms=total_ms,
            retry_used=retry_used,
            alternate_text="\n".join(alternates) if alternates else None,
        ).model_dump(mode="json")

    def _run_gpu_printed_scan_ocr(self, job: JobClaimPayload, work_dir: Path) -> dict[str, Any]:
        assert self.model_manager is not None
        payload = job.payload
        url = _single_input(job.download_urls, "source", "page")
        img_path = work_dir / "printed_scan.png"
        self.download_signed(url, img_path)
        res = self.model_manager.transcribe_printed_scan(img_path)
        return OcrResultPayload(
            page_id=UUID(str(payload["page_id"])) if payload.get("page_id") else None,
            crop_digest=_sha256_file(img_path),
            engine="vlm_base",
            model_revision=getattr(self.model_manager, "model_revision", self.model_manager.base_model_id),
            adapter_revision=None,
            preprocessing_version=res.preprocessing_version,
            prompt_version=res.prompt_version,
            raw_text=res.raw_text,
            warnings=res.warnings,
            duration_ms=res.duration_ms,
        ).model_dump(mode="json")

    def run_once(self, *, release_if_empty=False) -> bool:
        """Attempt to claim and execute a single job. Returns True if a job was claimed."""
        job = self.claim_job(release_if_empty=release_if_empty)
        if job is None:
            return False

        self._backoff_idx = 0
        hb_done, hb_thread = self._start_heartbeat_thread(job.job_id, job.lease_token)
        work_dir = Path(tempfile.mkdtemp(prefix=f"worker_{str(job.job_id)[:8]}_"))
        try:
            output = self._execute_job_in_workdir(job, work_dir)
            self.submit_result(job.job_id, job.lease_token, output)
        except WorkerTaskError as exc:
            logger.warning(
                "Task failed job_id=%s code=%s retryable=%s",
                job.job_id,
                exc.error_code,
                exc.retryable,
            )
            try:
                self.submit_failure(
                    job.job_id,
                    job.lease_token,
                    error_code=exc.error_code,
                    error_message=exc.message,
                    retryable=exc.retryable,
                )
            except Exception:
                logger.exception("Failed reporting failure for job_id=%s", job.job_id)
        except Exception as exc:
            safe_err = redact_worker_text(str(exc) or type(exc).__name__, (self.worker_token,))
            logger.error("Unexpected error executing job_id=%s: %s", job.job_id, safe_err)
            try:
                self.submit_failure(
                    job.job_id,
                    job.lease_token,
                    error_code=type(exc).__name__.upper(),
                    error_message=safe_err,
                    retryable=True,
                )
            except Exception:
                logger.exception("Failed reporting unexpected failure for job_id=%s", job.job_id)
        finally:
            hb_done.set()
            hb_thread.join(timeout=2.0)
            shutil.rmtree(work_dir, ignore_errors=True)

        return True

    def run_forever(self, *, max_iterations: int | None = None, idle_seconds: float = 0) -> None:
        """Continuously poll for jobs with adaptive backoff until stopped."""
        iterations = 0
        last_activity = time.monotonic()
        while not self._stop_event.is_set():
            if max_iterations is not None and iterations >= max_iterations:
                break
            iterations += 1
            claimed = False
            final_poll = idle_seconds > 0 and time.monotonic() - last_activity >= idle_seconds
            try:
                claimed = self.run_once(release_if_empty=final_poll)
            except Exception as exc:
                logger.warning("Claim/poll loop error: %s", type(exc).__name__)

            if claimed:
                last_activity = time.monotonic()
                self._backoff_idx = 0
                continue

            if final_poll:
                logger.info("Idle limit reached, releasing compute.")
                break
            delay = self.idle_backoff_seconds[
                min(self._backoff_idx, len(self.idle_backoff_seconds) - 1)
            ]
            self._backoff_idx = min(self._backoff_idx + 1, len(self.idle_backoff_seconds) - 1)
            if idle_seconds > 0:
                delay = min(delay, 5.0, max(0, last_activity + idle_seconds - time.monotonic()))
            self._stop_event.wait(delay)


_TASK_JSON_SCHEMAS: dict[TaskKind, str] = {
    TaskKind.ANALYZE_QUESTION_BANK: (
        '{"bank_id":"<uuid>","summary":{"question_count":1},"questions":[{"label":"Q1","prompt_text":"...","question_type":"SHORT_ANSWER","max_marks":"2.00","mark_step":"0.50"}],"duplicate_warnings":[]}'
    ),
    TaskKind.GENERATE_ANSWER_KEY: (
        '{"question_id":"<uuid>","question_version_id":"<uuid>","reference_text":"...","criteria":[{"id":"c1","description":"...","max_marks":"2.00","alternatives":[]}],"warnings":[]}'
    ),
    TaskKind.GRADE_ANSWER: (
        '{"answer_id":"<uuid>","text_revision":1,"key_version":1,"criteria":[{"id":"c1","marks":"1.00","evidence":"verbatim quote from transcript"}],"warnings":[],"ai_confidence":0.9,"reasoning":"..."}'
    ),
    TaskKind.GENERATE_WRITING_PROFILE: (
        '{"student_id":"<uuid>","writing_style_summary":"...","common_confusions":[],"warnings":[]}'
    ),
}


def _json_validator_for_task(kind: TaskKind):
    def _validate(parsed: dict[str, Any]) -> dict[str, Any]:
        if kind == TaskKind.ANALYZE_QUESTION_BANK:
            return BankAnalyzeResultPayload.model_validate(parsed).model_dump(mode="json")
        if kind == TaskKind.GENERATE_ANSWER_KEY:
            return KeyDraftResultPayload.model_validate(parsed).model_dump(mode="json")
        if kind == TaskKind.GRADE_ANSWER:
            return GradingSuggestionContract.model_validate(parsed).model_dump(mode="json")
        if kind == TaskKind.GENERATE_WRITING_PROFILE:
            if not str(parsed.get("writing_style_summary", "")).strip():
                raise ValueError("Missing writing_style_summary")
            return parsed
        return parsed

    return _validate


def json_prompt_for_task(kind: TaskKind, payload: dict[str, Any]) -> str:
    """Build strict anonymized JSON prompt with explicit schema contract for base-model fallback tasks."""
    import json

    assert_no_forbidden_grading_fields(payload)
    serialized = json.dumps(payload, ensure_ascii=False)
    schema_hint = _TASK_JSON_SCHEMAS.get(kind, "{}")
    return (
        f"You are executing offline exam task {kind.value}. "
        f"Respond ONLY with valid JSON (no markdown fences, no commentary) matching this exact JSON schema:\n"
        f"{schema_hint}\n"
        f"Input payload:\n{serialized}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run headless Exam Management worker.")
    parser.add_argument(
        "--backend-url",
        default=os.environ.get("BACKEND_URL", "http://127.0.0.1:8000"),
    )
    parser.add_argument(
        "--worker-id",
        default=os.environ.get("WORKER_ID", "kaggle-gpu-worker-1"),
    )
    parser.add_argument(
        "--worker-token",
        default=os.environ.get("WORKER_TOKEN", "dev-worker-token-local"),
    )
    parser.add_argument("--gpu", action="store_true", help="Enable Qwen3-VL GPU inference.")
    parser.add_argument("--prewarm", action="store_true", help="Load the GPU model before claiming any job.")
    parser.add_argument("--idle-seconds", type=float, default=0, help="Exit after this long without work.")
    parser.add_argument("--once", action="store_true", help="Run one claim cycle and exit.")
    args = parser.parse_args()
    if args.prewarm and not args.gpu:
        parser.error("--prewarm requires --gpu")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    _configure_worker_logging((args.worker_token,))

    runner = KaggleWorkerRunner(
        backend_url=args.backend_url,
        worker_id=args.worker_id,
        worker_token=args.worker_token,
        use_gpu=args.gpu,
    )

    def _handle_sig(signum: int, _frame: Any) -> None:
        logger.info("Received signal %s; shutting down gracefully...", signum)
        runner.stop()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        if args.prewarm:
            logger.info("Loading the Folio OCR model and LoRA adapter.")
            try:
                runner.model_manager.ensure_loaded()
            except Exception as exc:
                logger.error("Folio model failed to load: %s", redact_worker_text(str(exc), (args.worker_token,)))
                raise SystemExit(1) from None
            logger.info("Folio OCR model ready. Connecting to the queue.")
            if runner._stop_event.is_set():
                return
        if args.once:
            runner.run_once()
        else:
            runner.run_forever(idle_seconds=args.idle_seconds)
    finally:
        runner.close()


if __name__ == "__main__":
    main()


__all__ = [
    "ALL_WORKER_SKILLS",
    "CPU_ONLY_SKILLS",
    "DEFAULT_HEARTBEAT_INTERVAL_SECONDS",
    "DEFAULT_IDLE_BACKOFF_SECONDS",
    "KaggleWorkerRunner",
    "json_prompt_for_task",
    "redact_worker_text",
]
