"""Private ZeroGPU OCR over the existing signed, leased worker protocol."""
import asyncio
import logging
import secrets
from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from backend.app.core.errors import AppError
from backend.app.core.security import hash_token
from backend.app.db.models import AIJob, AuditLog, Worker
from backend.app.services import kaggle_launch
from backend.app.services.audit_service import write_audit_log
from backend.app.services.exam_service import _get_exam_with_access
from backend.app.services.job_service import exam_job_filter, get_ai_status, reclaim_expired_leases
from shared.schemas import JobStatus, TaskKind

SKILLS = (TaskKind.MAP_SUBMISSION_PAGES, TaskKind.OCR_HANDWRITING)
STATES = {
    "HF_QUOTA": ("quota", "Free GPU time is low. Pages are saved. Retry after the quota resets or use Kaggle."),
    "HF_LIMIT": ("ready", "Batch limit reached. Start the next batch to continue."),
    "HF_PAUSED": ("failed", "Private OCR could not finish. Pages are saved. Check Space access and retry."),
    "HF_DONE": ("ready", "The last handwriting batch finished. Check any outstanding jobs."),
}
_tasks = set()
log = logging.getLogger(__name__)


def _worker(school, cfg):
    return select(Worker).where(Worker.school_id == school, Worker.is_active.is_(True),
        Worker.token_hash == (cfg.WORKER_TOKEN_HASH or hash_token(cfg.WORKER_TOKEN)))


def _active(worker):
    return bool(worker and worker.run_until and
                worker.run_until.replace(tzinfo=timezone.utc) > datetime.now(timezone.utc))


async def _latest(db, school):
    return await db.scalar(select(AuditLog).where(AuditLog.school_id == school,
        AuditLog.action.in_((*STATES, "HF_START", "KAGGLE_START", "KAGGLE_START_FAILED")),
        AuditLog.created_at >= datetime.now(timezone.utc) - timedelta(hours=24))
        .order_by(AuditLog.created_at.desc()).limit(1))


async def status(db, school, cfg, data):
    worker = await db.scalar(_worker(school, cfg))
    latest = await _latest(db, school)
    fallback = bool(cfg.HF_ALLOW_KAGGLE_FALLBACK and cfg.kaggle_launch_configured
                    and cfg.KAGGLE_SESSION_ORIGIN)
    info = dict(ocr_provider="huggingface", kaggle_fallback=fallback)
    if not worker or not cfg.HF_TOKEN:
        return dict(info, launch_state="unconfigured")
    if _active(worker) and worker.run_version == -1:
        return dict(info, launch_state="processing" if data["workers_online"] else "connecting",
                    launch_message="Reading handwriting for the selected exam. You can leave this screen.")
    if latest and latest.action == "KAGGLE_START":
        state = await kaggle_launch.progress(db, school, cfg, data)
        if state in ("queued", "connecting", "requested", "processing", "online"):
            return dict(ocr_provider="kaggle", launch_state=state)
    if data["workers_online"]:
        return dict(info, launch_state="online")
    if not data["queue_depth"]:
        return dict(info, launch_state="idle")
    if latest and latest.action in STATES:
        state, message = STATES[latest.action]
        return dict(info, launch_state=state, launch_message=message)
    return dict(info, launch_state="ready")


def _runner(cfg, token, reader):
    from worker.worker_kaggle import KaggleWorkerRunner
    return KaggleWorkerRunner(backend_url="http://127.0.0.1:" + str(cfg.HF_LOOPBACK_PORT),
        worker_token=token, use_gpu=True, model_manager=reader, skills=SKILLS)


def _process(cfg, token):
    from worker.hf_reader import SpaceReader
    reader = SpaceReader(cfg)
    runner = _runner(cfg, token, reader)
    try:
        for _ in range(100):
            if not runner.run_once(release_if_empty=True):
                return "HF_DONE"
            if reader.paused:
                return reader.paused
        return "HF_LIMIT"
    finally:
        runner.close()
        reader.close()


async def _run(maker, cfg, token, worker_id, run_id, school):
    event = "HF_PAUSED"
    try:
        event = await asyncio.to_thread(_process, cfg, token)
    except Exception as exc:
        log.warning("OCR worker paused (%s)", type(exc).__name__)
    finally:
        async with maker() as db:
            worker = await db.scalar(select(Worker).where(
                Worker.id == worker_id, Worker.run_id == run_id, Worker.run_version == -1
            ).with_for_update())
            if worker:
                worker.run_until = worker.run_version = worker.run_digest = None
                worker.run_exam_id = worker.run_id = worker.last_heartbeat_at = None
                await write_audit_log(db, school_id=school, actor_id=worker_id,
                    actor_type="WORKER", action=event, resource_type="workers", resource_id=worker_id)
                await db.commit()


def _finished(task):
    _tasks.discard(task)
    if not task.cancelled() and task.exception():
        log.error("OCR session cleanup failed. The worker lease will expire.")


async def start(db, principal, cfg, request_id, maker, exam_id, provider):
    if not exam_id:
        raise AppError(422, "EXAM_REQUIRED", "Open the exam or its script to start private OCR.")
    school = principal.school_id
    await _get_exam_with_access(db, school_id=school, teacher=principal.teacher, exam_id=exam_id)
    worker = await db.scalar(_worker(school, cfg).with_for_update())
    if not worker:
        raise AppError(403, "NO_WORKER", "This school has no linked worker.")
    if _active(worker):
        raise AppError(409, "WORKER_BUSY", "Another session is still active. Check progress before starting again.")
    latest = await _latest(db, school)
    now = datetime.now(timezone.utc)
    if (latest and latest.action == "KAGGLE_START"
            and latest.created_at.replace(tzinfo=timezone.utc) > now - timedelta(minutes=3)):
        raise AppError(409, "WORKER_BUSY", "Kaggle is starting. Check the queue for progress.")
    if provider == "kaggle":
        if not (cfg.HF_ALLOW_KAGGLE_FALLBACK and cfg.KAGGLE_SESSION_ORIGIN):
            raise AppError(403, "FALLBACK_DISABLED", "Exam-specific fallback is disabled.")
        return await kaggle_launch.start(db, principal, cfg, request_id, exam_id=exam_id)
    if not cfg.HF_TOKEN:
        raise AppError(503, "HF_DISABLED", "Private Space access is not configured.")
    if (await get_ai_status(db, school_id=school, settings=cfg))["workers_online"]:
        raise AppError(409, "WORKER_BUSY", "A worker is already online.")
    reclaimed = await reclaim_expired_leases(db, school_id=school, exam_id=exam_id, now=now)
    pending = await db.scalar(select(AIJob.id).where(
        AIJob.school_id == school, AIJob.status == JobStatus.QUEUED,
        AIJob.available_at <= now, AIJob.attempts < AIJob.max_attempts,
        AIJob.kind.in_([s for s in SKILLS if s.value in worker.allowed_skills_json]),
        exam_job_filter(school, exam_id),
    ).limit(1))
    if not pending:
        if reclaimed:
            await db.commit()
        raise AppError(409, "QUEUE_EMPTY", "This exam has no ready handwriting jobs.")
    token = "folio_run_" + secrets.token_urlsafe(32)
    run_id = secrets.token_hex(16)
    worker_id = worker.id
    worker.run_version = -1
    worker.run_id, worker.run_exam_id = run_id, exam_id
    worker.run_until = now + timedelta(minutes=5)
    worker.run_digest = hash_token(token)
    await write_audit_log(db, school_id=school, actor_id=principal.teacher_id,
        actor_type="TEACHER", action="HF_START", resource_type="exams",
        resource_id=exam_id, request_id=request_id)
    await db.commit()
    task = asyncio.create_task(_run(maker, cfg, token, worker_id, run_id, school))
    _tasks.add(task)
    task.add_done_callback(_finished)
    return "Private handwriting processing started for this exam."
