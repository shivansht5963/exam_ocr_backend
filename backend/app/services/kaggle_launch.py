"""Launch the fixed private worker, never accepting notebook code or URLs from a client."""
from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import secrets
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import select

from shared.ocr_profile import OCRProfile
from backend.app.core.errors import AppError
from backend.app.core.security import hash_token
from backend.app.db.models import AuditLog, Worker
from backend.app.services.audit_service import write_audit_log
from backend.app.services.job_service import get_ai_status
from backend.app.services.worker_session import KERNEL, SessionRun

FOLDER = Path(__file__).resolve().parents[3] / "worker/kaggle"
ACTIVE = {"QUEUED", "RUNNING", "CANCEL_REQUESTED"}
PENDING = "Kaggle is already starting or running. Watch the queue for updates."


def render_worker(folder: Path, revision: str, profile: OCRProfile, *, run_id=None, manual_origin=None):
    """Pin the worker source and attach only the selected weights. Never serialize backend settings."""
    if revision and not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Invalid deployment revision")
    shutil.copytree(FOLDER, folder, dirs_exist_ok=True)
    manifest = folder / "kernel-metadata.json"
    meta = json.loads(manifest.read_text())
    if meta["id"] != KERNEL or meta["is_private"] is not True or meta["enable_gpu"] is not True:
        raise ValueError("Invalid worker metadata")
    adapter = profile.OCR_ADAPTER_DATASET
    meta["dataset_sources"] = [] if adapter == "off" else [adapter]
    meta["kernel_sources"] = [profile.OCR_RUNTIME_KERNEL] if profile.OCR_RUNTIME_KERNEL else []
    manifest.write_text(json.dumps(meta))
    notebook = folder / meta["code_file"]
    nb = json.loads(notebook.read_text())
    lines = nb["cells"][0]["source"]
    marker = "profile = {}  # FOLIO_OCR_PROFILE\n"
    checkout = 'backend = checkout("exam_ocr_backend", "main")\n'
    if lines.count(marker) != 1 or lines.count(checkout) != 1:
        raise ValueError("Unrecognized worker template")
    lines[lines.index(marker)] = "profile = " + repr(profile.worker_env()) + "\n"
    if manual_origin:
        if run_id or not re.fullmatch("https://[A-Za-z0-9.-]+", manual_origin):
            raise ValueError("Invalid manual worker origin")
        index = lines.index("manual_origin = None  # FOLIO_MANUAL_ORIGIN\n")
        lines[index] = "manual_origin = " + repr(manual_origin) + "\n"
    if run_id:
        origin = profile.KAGGLE_SESSION_ORIGIN
        if not re.fullmatch("https://[A-Za-z0-9.-]+", origin) or not re.fullmatch("[0-9a-f]{32}", run_id):
            raise ValueError("Invalid session configuration")
        index = lines.index("connection = None  # FOLIO_SESSION\n")
        lines[index] = "connection = " + repr((origin, run_id)) + "\n"
    if revision:
        lines[lines.index(checkout)] = checkout.replace('"main"', repr(revision))
    notebook.write_text(json.dumps(nb))


def launch(settings) -> str | SessionRun:
    from kaggle import api

    state = api.kernels_status(KERNEL).status.name
    if state in ACTIVE:
        return PENDING
    if state not in {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "NEW_SCRIPT"}:
        raise ValueError("Unexpected notebook state")
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        run_id = secrets.token_hex(16) if settings.KAGGLE_SESSION_ORIGIN else None
        render_worker(folder, settings.RAILWAY_GIT_COMMIT_SHA, settings, run_id=run_id)
        result = api.kernels_push(work, timeout=str(settings.OCR_RUN_SECONDS), acc="NvidiaTeslaT4")
        if not result or result.error or result.invalidDatasetSources or getattr(result, "invalidKernelSources", []):
            raise RuntimeError("Notebook launch failed")
        if run_id:
            if not result.versionNumber or int(result.versionNumber) < 1:
                raise RuntimeError("Missing private notebook version")
            return SessionRun(int(result.versionNumber), run_id)
    return "Kaggle accepted the GPU run. The worker will connect after setup."


async def start(db, principal, settings, request_id, *, exam_id=None):
    if not settings.KAGGLE_LAUNCH_ENABLED:
        raise AppError(503, "KAGGLE_DISABLED", "Kaggle launch is not configured on this server.")
    if settings.ENVIRONMENT.lower() in {"prod", "production"} and not settings.kaggle_token_configured:
        raise AppError(503, "KAGGLE_DISABLED", "Ask the administrator to configure Kaggle access on the API server.")
    school = principal.school_id
    worker = await db.scalar(select(Worker).where(
        Worker.school_id == school, Worker.is_active.is_(True),
        Worker.token_hash == (settings.WORKER_TOKEN_HASH or hash_token(settings.WORKER_TOKEN)),
    ).with_for_update())
    if not worker:
        raise AppError(403, "NO_WORKER", "No Kaggle worker is linked to this school.")
    if exam_id is not None:
        from backend.app.services.exam_service import _get_exam_with_access
        from backend.app.services.job_service import exam_job_filter
        from backend.app.db.models import AIJob
        from shared.schemas import JobStatus
        if not settings.KAGGLE_SESSION_ORIGIN:
            raise AppError(503, "SESSION_REQUIRED", "An exam-specific run requires a verified session.")
        await _get_exam_with_access(db, school_id=school, teacher=principal.teacher, exam_id=exam_id)
        pending = await db.scalar(select(AIJob.id).where(
            AIJob.school_id == school, AIJob.status == JobStatus.QUEUED,
            exam_job_filter(school, exam_id)).limit(1))
        if not pending:
            raise AppError(409, "QUEUE_EMPTY", "This exam has no queued jobs.")
    status = await get_ai_status(db, school_id=school, settings=settings)
    if not status["queue_depth"]:
        raise AppError(409, "QUEUE_EMPTY", "There are no queued jobs.")
    if status["workers_online"]:
        return "A worker is already online."
    recent = await db.scalar(select(AuditLog.action).where(
        AuditLog.school_id == school, AuditLog.action.in_(("KAGGLE_START", "KAGGLE_START_FAILED")),
        AuditLog.created_at >= datetime.now(timezone.utc) - timedelta(minutes=3),
    ).order_by(AuditLog.created_at.desc()).limit(1))
    if recent == "KAGGLE_START":
        return PENDING
    worker_id = worker.id

    async def record(action):
        await write_audit_log(db, school_id=school, actor_id=principal.teacher_id,
            actor_type="TEACHER", action=action, resource_type="workers",
            resource_id=worker_id, request_id=request_id)

    await record("KAGGLE_START")
    # Release the worker row before network I/O. A concurrent request sees the reservation.
    await db.commit()
    try:
        result = await asyncio.wait_for(asyncio.to_thread(launch, settings), 50)
        if isinstance(result, SessionRun):
            await remember_run(db, worker_id, result, exam_id=exam_id)
            return "Kaggle accepted the GPU run. Check the queue for progress."
        return result
    except asyncio.TimeoutError:
        # The background thread can still succeed. Keep its reservation.
        raise AppError(503, "KAGGLE_UNAVAILABLE",
                       "Could not confirm the Kaggle run. Check its status and retry in three minutes.",
                       retryable=True, retry_after_seconds=180) from None
    except (Exception, SystemExit):
        await record("KAGGLE_START_FAILED")
        await db.commit()
        raise AppError(503, "KAGGLE_UNAVAILABLE",
                       "Kaggle launch failed. Check worker access and GPU quota before retrying.",
                       retryable=True) from None


def _remote_state():
    from kaggle import api
    return api.kernels_status(KERNEL).status.name


async def verify_and_run(session_maker, settings):
    """Fail closed until the configured worker and private notebook are reachable."""
    if not settings.prepare_kaggle():
        logging.getLogger(__name__).warning("Folio worker check failed: missing or invalid token format")
        return
    while not await check_connection(session_maker, settings):
        await asyncio.sleep(180)
    settings._kaggle_verified = True
    tasks = []
    if settings.kaggle_launch_configured and settings.KAGGLE_SESSION_ORIGIN:
        from backend.app.services.worker_session import monitor
        tasks.append(monitor(session_maker, settings))
    if settings.kaggle_archive_configured:
        from backend.app.services.kaggle_storage import archive_loop
        tasks.append(archive_loop(settings))
    if tasks:
        await asyncio.gather(*tasks)


async def check_connection(session_maker, settings):
    """Verify both sides of server configuration without launching a run or claiming jobs."""
    log = logging.getLogger(__name__)
    try:
        async with session_maker() as session:
            registered = await session.scalar(select(Worker.id).where(
                Worker.is_active.is_(True),
                Worker.token_hash == (settings.WORKER_TOKEN_HASH or hash_token(settings.WORKER_TOKEN)),
            ).limit(1))
        if registered is None:
            log.warning("Folio worker check failed: no matching active registration")
            return False
        state = await asyncio.wait_for(asyncio.to_thread(_remote_state), timeout=15)
        if state not in ACTIVE | {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "NEW_SCRIPT"}:
            log.warning("Folio worker check failed: unknown notebook state")
            return False
    except (Exception, SystemExit) as exc:
        # The SDK can include request credentials and URLs in its exception message.
        log.warning("Folio worker check unavailable (%s)", type(exc).__name__)
        return False
    log.info("Folio worker check passed: registration matched and private notebook accessible")
    return True


_state_lock = asyncio.Lock()
_last_probe = None


async def progress(db, school, settings, status):
    """Query Kaggle only while waiting for a requested launch. Share probes across polling clients."""
    global _last_probe
    if status["workers_online"]:
        busy = any(status["queue_by_status"].get(key) for key in ("CLAIMED", "RUNNING"))
        return "processing" if busy else "online"
    if not status["queue_depth"]:
        return "idle"
    if not settings.kaggle_launch_configured:
        return "unconfigured"
    now = datetime.now(timezone.utc)
    recent = await db.scalar(select(AuditLog).where(
        AuditLog.school_id == school,
        AuditLog.action.in_(("KAGGLE_START", "KAGGLE_START_FAILED")),
        AuditLog.created_at >= now - timedelta(hours=24),
    ).order_by(AuditLog.created_at.desc()).limit(1))
    if not recent:
        return "ready"
    if recent.action == "KAGGLE_START_FAILED":
        return "failed"
    age = (now - recent.created_at.replace(tzinfo=timezone.utc)).total_seconds()
    if age < 15:
        return "requested"
    async with _state_lock:
        if not _last_probe or _last_probe[0] != recent.id or (now - _last_probe[1]).total_seconds() > 30:
            try:
                state = await asyncio.wait_for(asyncio.to_thread(_remote_state), timeout=4)
            except (Exception, SystemExit):
                state = "UNKNOWN"
            _last_probe = (recent.id, now, state)
        state = _last_probe[2]
    if state == "QUEUED":
        return "queued"
    if state == "RUNNING":
        return "connecting"
    if age < 180:
        return "requested"
    return "failed" if state == "ERROR" else "ready"

async def remember_run(db, worker_id, run, *, exam_id=None):
    worker = await db.scalar(select(Worker).where(Worker.id == worker_id, Worker.is_active.is_(True))
                             .with_for_update().execution_options(populate_existing=True))
    if not worker or (worker.run_version and worker.run_version >= run.version):
        raise RuntimeError("Inactive or superseded run")
    worker.run_exam_id = exam_id
    worker.run_id = run.run_id
    worker.run_version = run.version
    worker.run_digest = None
    worker.run_until = datetime.now(timezone.utc) + timedelta(hours=24)
    await db.commit()
