"""One exam, one reservation, no automatic retries or fallback to the school queue."""
from datetime import datetime, timedelta, timezone
import secrets

import httpx
from sqlalchemy import select

from backend.app.core.errors import AppError
from backend.app.core.security import hash_token
from backend.app.db.models import AIJob, AuditLog, Worker
from backend.app.services.audit_service import write_audit_log
from backend.app.services.exam_service import _get_exam_with_access
from backend.app.services.job_service import exam_job_filter, get_ai_status
from shared.schemas import JobStatus, TaskKind

START = "MODAL_PILOT_START"
FAILED = "MODAL_PILOT_FAILED"
SKILLS = (TaskKind.MAP_SUBMISSION_PAGES, TaskKind.OCR_HANDWRITING)


async def _trigger(settings, session):
    async with httpx.AsyncClient(timeout=35, follow_redirects=False) as client:
        response = await client.post(
            settings.MODAL_PILOT_URL,
            headers={"Modal-Key": settings.MODAL_PROXY_KEY, "Modal-Secret": settings.MODAL_PROXY_SECRET},
            json={"session": session},
        )
        if response.status_code != 200 or response.json() != {"accepted": True}:
            raise ValueError("Pilot trigger not acknowledged")


async def _reservation(db, school):
    return await db.scalar(select(AuditLog).where(
        AuditLog.school_id == school, AuditLog.action.in_((START, FAILED)),
    ).order_by(AuditLog.created_at.desc()).limit(1))


async def start(db, principal, settings, request_id, *, exam_id=None):
    if not settings.modal_pilot_configured:
        raise AppError(503, "MODAL_DISABLED", "Pilot configuration incomplete.")
    scope = settings.MODAL_PILOT_EXAM_ID
    if exam_id is not None and scope != exam_id:
        raise AppError(403, "PILOT_SCOPE", "This exam is outside the pilot.")
    school = principal.school_id
    await _get_exam_with_access(db, school_id=school, teacher=principal.teacher, exam_id=scope)
    worker = await db.scalar(select(Worker).where(
        Worker.school_id == school, Worker.is_active.is_(True),
        Worker.token_hash == (settings.WORKER_TOKEN_HASH or hash_token(settings.WORKER_TOKEN)),
    ).with_for_update())
    if not worker:
        raise AppError(403, "NO_WORKER", "No worker is linked to this school.")
    if await _reservation(db, school):
        raise AppError(409, "PILOT_USED", "The one-run pilot has already been requested.")
    now = datetime.now(timezone.utc)
    if ((worker.run_until and worker.run_until.replace(tzinfo=timezone.utc) > now)
            or (await get_ai_status(db, school_id=school, settings=settings))["workers_online"]):
        raise AppError(409, "WORKER_BUSY", "Another worker session is active.")
    pending = await db.scalar(select(AIJob.id).where(
        AIJob.school_id == school, AIJob.status == JobStatus.QUEUED,
        AIJob.available_at <= now, AIJob.attempts < AIJob.max_attempts,
        AIJob.kind.in_([s for s in SKILLS if s.value in worker.allowed_skills_json]),
        exam_job_filter(school, scope),
    ).limit(1))
    if not pending:
        raise AppError(409, "QUEUE_EMPTY", "No eligible pilot exam pages are waiting.")
    token = "folio_run_" + secrets.token_urlsafe(32)
    # Kaggle uses positive notebook versions. Zero binds a pre-authorized, expiring pilot.
    worker.run_version = 0
    worker.run_id = secrets.token_hex(16)
    worker.run_exam_id = scope
    worker.run_until = now + timedelta(minutes=13)
    worker.run_digest = hash_token(token)
    audit = dict(school_id=school, actor_id=principal.teacher_id, actor_type="TEACHER",
                 resource_type="workers", resource_id=worker.id, request_id=request_id)
    await write_audit_log(db, action=START, **audit)
    await db.commit()  # A second click sees the reservation even if the first POST times out.
    try:
        await _trigger(settings, token)
    except (httpx.HTTPError, ValueError):
        await write_audit_log(db, action=FAILED, **audit)
        await db.commit()
        raise AppError(503, "MODAL_UNCONFIRMED", "Check the Modal run before retrying.") from None
    return "Modal accepted the pilot exam. Other exams remain queued."


async def progress(db, school, settings, status):
    if status["workers_online"]:
        return "processing" if any(status["queue_by_status"].get(k) for k in ("CLAIMED", "RUNNING")) else "online"
    if not status["queue_depth"]:
        return "idle"
    if not settings.modal_pilot_configured:
        return "unconfigured"
    event = await _reservation(db, school)
    if not event:
        return "ready"
    if event.action == FAILED:
        return "failed"
    if event.created_at.replace(tzinfo=timezone.utc) + timedelta(minutes=13) > datetime.now(timezone.utc):
        return "requested"
    return "pilot_used"
