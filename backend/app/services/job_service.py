"""Dialect-safe async job queue, lease management, handler registry, and worker protocol."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.config import Settings, get_settings
from backend.app.core.errors import AppError
from backend.app.core.security import generate_opaque_token, hash_token
from backend.app.db.models import (
    AIJob,
    Answer,
    Enrolment,
    Exam,
    MediaObject,
    Question,
    QuestionBank,
    School,
    Submission,
    SubmissionPage,
    Teacher,
    Worker,
)
from backend.app.services.audit_service import write_audit_log
from backend.app.services.auth_service import verify_class_access
from backend.app.services.storage_service import (
    MAX_IMAGE_BYTES,
    MAX_PDF_BYTES,
    StorageBackend,
    get_storage_backend,
)
from shared.grading_validator import assert_no_forbidden_grading_fields
from shared.schemas import (
    JobClaimPayload,
    JobFailRequest,
    JobResultSubmitRequest,
    JobStatus,
    MediaLifecycleState,
    TargetQueue,
    TaskKind,
    UserRole,
    WorkerUrlsRequest,
)

LEASE_DURATION_SECONDS = 120
ONLINE_HEARTBEAT_WINDOW_SECONDS = 90
RETRY_BACKOFF_SECONDS: dict[int, int] = {
    1: 15,
    2: 60,
}

ResultHandler = Callable[
    [AsyncSession, AIJob, dict[str, Any], StorageBackend | None],
    Awaitable[Any],
]
FailHandler = Callable[
    [AsyncSession, AIJob, str, str, StorageBackend | None],
    Awaitable[Any],
]

_RESULT_HANDLERS: dict[TaskKind, ResultHandler] = {}
_FAIL_HANDLERS: dict[TaskKind, FailHandler] = {}

# Serializes SQLite claim read+reclaim+update+commit in-process so concurrent workers
# never observe the same QUEUED row or contend on SQLite's single writer lock.
_SQLITE_CLAIM_LOCK = asyncio.Lock()


def _ensure_aware_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def register_job_result_handler(kind: TaskKind, handler: ResultHandler) -> None:
    """Register an async result-commit handler for a TaskKind."""
    _RESULT_HANDLERS[kind] = handler


def register_job_fail_handler(kind: TaskKind, handler: FailHandler) -> None:
    """Register an async terminal-failure cleanup handler for a TaskKind."""
    _FAIL_HANDLERS[kind] = handler


def get_job_result_handler(kind: TaskKind) -> ResultHandler | None:
    return _RESULT_HANDLERS.get(kind)


def get_job_fail_handler(kind: TaskKind) -> FailHandler | None:
    return _FAIL_HANDLERS.get(kind)


def register_handlers() -> None:
    """Router discovery hook (handler registrations live in owning service modules)."""
    return None


async def authenticate_worker_token(
    session: AsyncSession,
    *,
    token: str,
) -> Worker:
    """Validate worker Bearer token against workers.token_hash and active school."""
    cleaned = token.strip()
    if not cleaned:
        raise AppError(401, "INVALID_WORKER_TOKEN", "Missing worker token.")

    token_hash = hash_token(cleaned)
    identity = Worker.token_hash == token_hash
    if cleaned.startswith("folio_run_"):
        identity = identity | (
            (Worker.run_digest == token_hash)
            & (Worker.run_version.is_not(None))
            & (Worker.run_id.is_not(None))
            & (Worker.run_until > datetime.now(timezone.utc))
        )
    worker = await session.scalar(select(Worker).where(identity))
    if worker is None or not worker.is_active:
        raise AppError(401, "INVALID_WORKER_TOKEN", "Invalid or inactive worker token.")

    school = await session.scalar(select(School).where(School.id == worker.school_id))
    if school is None or school.status != "ACTIVE":
        raise AppError(401, "SCHOOL_INACTIVE", "Worker school is inactive.")

    return worker


async def enqueue_job(
    session: AsyncSession,
    *,
    school_id: UUID,
    kind: TaskKind,
    target_queue: TargetQueue,
    idempotency_key: str,
    target_entity_type: str,
    target_entity_id: UUID,
    target_revision: int | None = None,
    payload: dict[str, Any] | None = None,
    priority: int = 0,
    max_attempts: int = 3,
    available_at: datetime | None = None,
    commit: bool = False,
) -> AIJob:
    """Create or idempotently return an AIJob keyed by idempotency_key."""
    job_payload = dict(payload or {})
    assert_no_forbidden_grading_fields(job_payload)

    existing = await session.scalar(
        select(AIJob).where(AIJob.idempotency_key == idempotency_key)
    )
    if existing is not None:
        if existing.school_id != school_id:
            raise AppError(
                409,
                "IDEMPOTENCY_CONFLICT",
                "Job idempotency_key belongs to another school.",
            )
        return existing

    now = datetime.now(timezone.utc)
    job = AIJob(
        school_id=school_id,
        kind=kind,
        target_queue=target_queue,
        priority=priority,
        status=JobStatus.QUEUED,
        available_at=available_at or now,
        attempts=0,
        max_attempts=max_attempts,
        idempotency_key=idempotency_key,
        target_entity_type=target_entity_type,
        target_entity_id=target_entity_id,
        target_revision=target_revision,
        payload_json=job_payload,
    )
    try:
        async with session.begin_nested():
            session.add(job)
            await session.flush()
    except IntegrityError:
        existing = await session.scalar(
            select(AIJob).where(AIJob.idempotency_key == idempotency_key)
        )
        if existing is not None and existing.school_id == school_id:
            return existing
        raise

    if commit:
        await session.commit()
    return job


def exam_job_filter(school_id: UUID, exam_id: UUID):
    """Match only submission and answer jobs belonging to this school and exam."""
    submissions = select(Submission.id).where(Submission.school_id == school_id, Submission.exam_id == exam_id)
    answers = select(Answer.id).where(Answer.school_id == school_id, Answer.submission_id.in_(submissions))
    return (
        ((AIJob.target_entity_type == "submissions") & AIJob.target_entity_id.in_(submissions))
        | ((AIJob.target_entity_type == "answers") & AIJob.target_entity_id.in_(answers))
    )


async def reclaim_expired_leases(
    session: AsyncSession,
    *,
    school_id: UUID | None = None,
    exam_id: UUID | None = None,
    now: datetime | None = None,
    storage: StorageBackend | None = None,
) -> int:
    """Re-queue expired CLAIMED/RUNNING jobs below max_attempts, or mark LEASE_EXPIRED."""
    current = now or datetime.now(timezone.utc)
    stmt = select(AIJob).where(
        AIJob.status.in_([JobStatus.CLAIMED, JobStatus.RUNNING]),
        AIJob.lease_until.is_not(None),
    )
    if school_id is not None:
        stmt = stmt.where(AIJob.school_id == school_id)

    if exam_id is not None:
        stmt = stmt.where(exam_job_filter(school_id, exam_id))
    active_rows = list((await session.scalars(stmt)).all())
    reclaimed = 0
    for job in active_rows:
        if job.lease_until is None or _ensure_aware_utc(job.lease_until) >= current:
            continue

        reclaimed += 1
        if job.attempts < job.max_attempts:
            job.status = JobStatus.QUEUED
            job.lease_token = None
            job.lease_until = None
            job.worker_id = None
            job.available_at = current
            job.updated_at = current
        else:
            job.status = JobStatus.FAILED
            job.lease_token = None
            job.lease_until = None
            job.error_code = "LEASE_EXPIRED"
            job.error_message = "Job lease expired after maximum attempts."
            job.completed_at = current
            job.updated_at = current
            fail_handler = _FAIL_HANDLERS.get(job.kind)
            if fail_handler is not None:
                await fail_handler(
                    session,
                    job,
                    "LEASE_EXPIRED",
                    "Job lease expired after maximum attempts.",
                    storage,
                )
            await write_audit_log(
                session,
                school_id=job.school_id,
                actor_type="SYSTEM",
                actor_id=job.worker_id,
                action="JOB_FAILED_LEASE_EXPIRED",
                resource_type="ai_jobs",
                resource_id=job.id,
                revision=job.target_revision,
                reason="LEASE_EXPIRED",
                request_id=f"job:{job.id}",
                metadata={"kind": job.kind.value, "attempts": job.attempts},
            )

    if reclaimed:
        await session.flush()
    return reclaimed


def _parse_uuid(value: Any) -> UUID | None:
    if value is None:
        return None
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value))
    except (ValueError, TypeError):
        return None


async def _build_job_urls(
    session: AsyncSession,
    storage: StorageBackend,
    job: AIJob,
    *,
    ttl: int,
    extra_media_ids: list[UUID] | None = None,
    upload_purposes: list[str] | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Build scoped download_urls and upload_urls for a claimed job."""
    payload = dict(job.payload_json or {})
    download_urls: dict[str, str] = {}
    upload_urls: dict[str, str] = {}

    candidate_media_ids: set[UUID] = set(extra_media_ids or [])
    for key_name in ("media_id", "raw_media_id", "source_media_id", "crop_media_id", "clean_media_id"):
        parsed = _parse_uuid(payload.get(key_name))
        if parsed is not None:
            candidate_media_ids.add(parsed)

    raw_media_list = payload.get("media_ids")
    if isinstance(raw_media_list, list):
        for item in raw_media_list:
            parsed = _parse_uuid(item)
            if parsed is not None:
                candidate_media_ids.add(parsed)

    pages_raw = payload.get("pages")
    if isinstance(pages_raw, list):
        for page in pages_raw:
            if isinstance(page, dict):
                parsed = _parse_uuid(page.get("media_id"))
                if parsed is not None:
                    candidate_media_ids.add(parsed)

    media_by_id: dict[UUID, MediaObject] = {}
    if candidate_media_ids:
        rows = (
            await session.scalars(
                select(MediaObject).where(
                    MediaObject.school_id == job.school_id,
                    MediaObject.id.in_(list(candidate_media_ids)),
                )
            )
        ).all()
        media_by_id = {m.id: m for m in rows}

    # Issue GET URLs for READY media objects
    for mid, media in media_by_id.items():
        if media.lifecycle_state == MediaLifecycleState.READY and media.final_key:
            download_urls[str(mid)] = storage.presign_get(media.final_key, expires_in=ttl)

    # Aliases expected by worker handlers
    if job.kind == TaskKind.VERIFY_MEDIA:
        mid = _parse_uuid(payload.get("media_id")) or job.target_entity_id
        media_obj = media_by_id.get(mid)
        staging_key = str(
            payload.get("staging_key")
            or (media_obj.staging_key if media_obj else f"staging/{mid}")
        )
        if staging_key.startswith("staging/"):
            download_urls["staging"] = storage.presign_get(staging_key, expires_in=ttl)

        purpose_val = str(
            payload.get("purpose")
            or (media_obj.purpose.value if media_obj else "PDF_TEMPLATE")
        )
        default_final = f"final/{job.school_id}/{purpose_val}/{mid}.pdf"
        final_key = str(payload.get("final_key") or default_final)
        if not final_key.startswith(f"final/{job.school_id}/"):
            final_key = default_final
        mime_type = str(payload.get("mime_type") or (media_obj.mime_type if media_obj else "application/pdf"))
        upload_urls["final"] = storage.presign_put(
            final_key,
            content_type=mime_type,
            max_bytes=MAX_PDF_BYTES,
            expires_in=ttl,
        )
    else:
        staging_key = payload.get("staging_key")
        if isinstance(staging_key, str) and staging_key.startswith("staging/"):
            download_urls.setdefault("staging", storage.presign_get(staging_key, expires_in=ttl))

        source_mid = _parse_uuid(payload.get("source_media_id")) or _parse_uuid(payload.get("media_id"))
        if source_mid and str(source_mid) in download_urls:
            download_urls.setdefault("source", download_urls[str(source_mid)])
            if job.kind == TaskKind.SLICE_CAPTURE_GRID:
                download_urls.setdefault("sheet", download_urls[str(source_mid)])

        raw_mid = _parse_uuid(payload.get("raw_media_id"))
        if raw_mid and str(raw_mid) in download_urls:
            download_urls.setdefault("page", download_urls[str(raw_mid)])

        crop_mid = _parse_uuid(payload.get("crop_media_id"))
        if crop_mid and str(crop_mid) in download_urls:
            download_urls.setdefault("crop", download_urls[str(crop_mid)])

        if isinstance(pages_raw, list):
            for idx, page in enumerate(pages_raw, start=1):
                if not isinstance(page, dict):
                    continue
                pmid = _parse_uuid(page.get("media_id"))
                pid = _parse_uuid(page.get("page_id"))
                pnum = page.get("page_number", idx)
                if pmid and str(pmid) in download_urls:
                    url = download_urls[str(pmid)]
                    if pid:
                        download_urls.setdefault(str(pid), url)
                    download_urls.setdefault(f"page_{pnum}", url)

        cleaned_upload_key = payload.get("cleaned_upload_key")
        if isinstance(cleaned_upload_key, str) and (
            cleaned_upload_key.startswith(f"final/{job.school_id}/")
            or cleaned_upload_key.startswith(f"cleaned/{job.school_id}/")
        ):
            upload_urls["cleaned"] = storage.presign_put(
                cleaned_upload_key,
                content_type="image/png",
                max_bytes=MAX_IMAGE_BYTES,
                expires_in=ttl,
            )

        final_key = payload.get("final_key")
        if isinstance(final_key, str) and final_key.startswith(f"final/{job.school_id}/"):
            mime = str(payload.get("mime_type") or "application/octet-stream")
            max_b = MAX_PDF_BYTES if mime == "application/pdf" else MAX_IMAGE_BYTES
            upload_urls["final"] = storage.presign_put(
                final_key,
                content_type=mime,
                max_bytes=max_b,
                expires_in=ttl,
            )

    if upload_purposes:
        for purpose in upload_purposes:
            safe_purpose = "".join(ch for ch in purpose.strip() if ch.isalnum() or ch in ("_", "-"))
            if not safe_purpose:
                continue
            target_key = f"final/{job.school_id}/{safe_purpose}/{job.id}.png"
            upload_urls[purpose] = storage.presign_put(
                target_key,
                content_type="image/png",
                max_bytes=MAX_IMAGE_BYTES,
                expires_in=ttl,
            )

    return download_urls, upload_urls


async def claim_job(
    session: AsyncSession,
    *,
    worker: Worker,
    skills: list[TaskKind],
    exam_id: UUID | None = None,
    release_if_empty: bool = False,
    storage: StorageBackend | None = None,
    settings: Settings | None = None,
) -> JobClaimPayload | None:
    """Atomically claim the highest-priority eligible job for a worker."""
    cfg = settings or get_settings()
    store = storage or get_storage_backend(cfg)
    now = datetime.now(timezone.utc)

    worker_allowed = {
        TaskKind(s) for s in (worker.allowed_skills_json or []) if s in {k.value for k in TaskKind}
    }
    requested_skills = set(skills) if skills else set(TaskKind)
    effective_skills = [k for k in TaskKind if k in worker_allowed and k in requested_skills]

    if worker.run_version == -1 and exam_id and worker.run_exam_id == exam_id:
        worker.run_until = now + timedelta(minutes=5)
    lease_token = generate_opaque_token(24)
    lease_until = now + timedelta(seconds=LEASE_DURATION_SECONDS)
    dialect_name = session.get_bind().dialect.name

    claimed_job: AIJob | None = None

    pick = select(AIJob.id).where(
        AIJob.school_id == worker.school_id,
        AIJob.status == JobStatus.QUEUED,
        AIJob.available_at <= now,
        AIJob.attempts < AIJob.max_attempts,
        AIJob.kind.in_(effective_skills),
    )
    if exam_id is not None:
        pick = pick.where(exam_job_filter(worker.school_id, exam_id))
    pick = pick.order_by(AIJob.priority.desc(), AIJob.available_at.asc(), AIJob.created_at.asc())

    if dialect_name == "postgresql":
        worker.last_heartbeat_at = now
        await reclaim_expired_leases(
            session, school_id=worker.school_id, exam_id=exam_id, now=now, storage=store,
        )
        if not effective_skills:
            await session.commit()
            return None

        candidate = pick.limit(1).with_for_update(skip_locked=True).cte("pick")
        stmt = (
            update(AIJob)
            .where(AIJob.id == candidate.c.id)
            .values(status=JobStatus.CLAIMED, attempts=AIJob.attempts + 1, worker_id=worker.id,
                    lease_token=lease_token, lease_until=lease_until, updated_at=now)
            .returning(AIJob.id)
            .execution_options(synchronize_session=False)
        )
        claimed_id = await session.scalar(stmt)
        if claimed_id is not None:
            claimed_job = await session.scalar(
                select(AIJob)
                .where(AIJob.id == claimed_id)
                .execution_options(populate_existing=True)
            )
        elif release_if_empty:
            worker.last_heartbeat_at = None
        await session.commit()
    else:
        async with _SQLITE_CLAIM_LOCK:
            worker.last_heartbeat_at = now
            await reclaim_expired_leases(
                session,
                school_id=worker.school_id,
                exam_id=exam_id,
                now=now,
                storage=store,
            )
            if not effective_skills:
                await session.commit()
                return None

            candidates = list((await session.scalars(pick.limit(10))).all())
            for cand_id in candidates:
                res = await session.execute(
                    update(AIJob)
                    .where(
                        AIJob.id == cand_id,
                        AIJob.status == JobStatus.QUEUED,
                        AIJob.attempts < AIJob.max_attempts,
                    )
                    .values(
                        status=JobStatus.CLAIMED,
                        attempts=AIJob.attempts + 1,
                        worker_id=worker.id,
                        lease_token=lease_token,
                        lease_until=lease_until,
                        updated_at=now,
                    )
                )
                if res.rowcount == 1:
                    claimed_job = await session.scalar(
                        select(AIJob)
                        .where(AIJob.id == cand_id)
                        .execution_options(populate_existing=True)
                    )
                    break
            if release_if_empty and claimed_job is None:
                worker.last_heartbeat_at = None
            await session.commit()

    if claimed_job is None:
        return None

    assert_no_forbidden_grading_fields(claimed_job.payload_json or {})
    download_urls, upload_urls = await _build_job_urls(
        session,
        store,
        claimed_job,
        ttl=cfg.PRESIGN_TTL_SECONDS,
    )
    input_revisions: dict[str, Any] = {}
    if claimed_job.target_revision is not None:
        input_revisions["target_revision"] = claimed_job.target_revision

    return JobClaimPayload(
        job_id=claimed_job.id,
        school_id=claimed_job.school_id,
        kind=claimed_job.kind,
        target_queue=claimed_job.target_queue,
        attempt=claimed_job.attempts,
        lease_token=claimed_job.lease_token or lease_token,
        lease_until=_ensure_aware_utc(claimed_job.lease_until or lease_until),
        input_revisions=input_revisions,
        payload=dict(claimed_job.payload_json or {}),
        download_urls=download_urls,
        upload_urls=upload_urls,
    )


async def _validate_active_lease(
    session: AsyncSession,
    *,
    job_id: UUID,
    worker: Worker,
    lease_token: str,
    now: datetime,
) -> AIJob:
    job = await session.scalar(
        select(AIJob).where(
            AIJob.school_id == worker.school_id,
            AIJob.id == job_id,
        )
    )
    if job is None:
        raise AppError(404, "JOB_NOT_FOUND", "Job not found.")

    if job.status == JobStatus.CANCELLED:
        raise AppError(409, "JOB_CANCELLED", "Job has been cancelled.")

    if job.status not in (JobStatus.CLAIMED, JobStatus.RUNNING):
        raise AppError(
            409,
            "LEASE_NOT_ACTIVE",
            f"Job is in state {job.status.value} and cannot accept lease operations.",
        )

    if job.worker_id != worker.id or not job.lease_token or job.lease_token != lease_token:
        raise AppError(
            409,
            "LEASE_TOKEN_MISMATCH",
            "Lease token or worker does not match the active lease.",
        )

    if job.lease_until is None or _ensure_aware_utc(job.lease_until) < now:
        raise AppError(409, "LEASE_EXPIRED", "Job lease has expired.")

    return job


async def _is_target_revision_stale(session: AsyncSession, job: AIJob) -> bool:
    if job.target_revision is None:
        return False

    entity_type = (job.target_entity_type or "").lower()
    if entity_type in ("submissions", "submission"):
        sub = await session.scalar(
            select(Submission).where(
                Submission.school_id == job.school_id,
                Submission.id == job.target_entity_id,
            )
        )
        return sub is None or sub.revision != job.target_revision

    if entity_type in ("answers", "answer"):
        ans = await session.scalar(
            select(Answer).where(
                Answer.school_id == job.school_id,
                Answer.id == job.target_entity_id,
            )
        )
        return ans is None or ans.current_revision_num != job.target_revision

    if entity_type in ("media_objects", "media_object"):
        media = await session.scalar(
            select(MediaObject).where(
                MediaObject.school_id == job.school_id,
                MediaObject.id == job.target_entity_id,
            )
        )
        if media is None:
            return True
        return media.lifecycle_state in (
            MediaLifecycleState.REJECTED,
            MediaLifecycleState.EXPIRED,
            MediaLifecycleState.PURGED,
        )

    return False


async def heartbeat_job(
    session: AsyncSession,
    *,
    job_id: UUID,
    worker: Worker,
    lease_token: str,
) -> AIJob:
    """Validate lease, move CLAIMED -> RUNNING on first heartbeat, and extend lease by 120s."""
    now = datetime.now(timezone.utc)
    job = await _validate_active_lease(
        session,
        job_id=job_id,
        worker=worker,
        lease_token=lease_token,
        now=now,
    )
    if job.status == JobStatus.CLAIMED:
        job.status = JobStatus.RUNNING
    if worker.run_version == -1:
        worker.run_until = now + timedelta(minutes=5)
    job.lease_until = now + timedelta(seconds=LEASE_DURATION_SECONDS)
    job.updated_at = now
    worker.last_heartbeat_at = now
    await session.commit()
    return job


async def get_job_urls(
    session: AsyncSession,
    *,
    job_id: UUID,
    worker: Worker,
    req: WorkerUrlsRequest,
    storage: StorageBackend | None = None,
    settings: Settings | None = None,
) -> tuple[dict[str, str], dict[str, str], datetime]:
    """Validate lease and issue fresh scoped GET/PUT URLs for a claimed/running job."""
    cfg = settings or get_settings()
    store = storage or get_storage_backend(cfg)
    now = datetime.now(timezone.utc)
    job = await _validate_active_lease(
        session,
        job_id=job_id,
        worker=worker,
        lease_token=req.lease_token,
        now=now,
    )
    ttl = cfg.PRESIGN_TTL_SECONDS
    download_urls, upload_urls = await _build_job_urls(
        session,
        store,
        job,
        ttl=ttl,
        extra_media_ids=req.media_ids,
        upload_purposes=req.upload_purposes,
    )
    expires_at = now + timedelta(seconds=ttl)
    return download_urls, upload_urls, expires_at


async def submit_job_result(
    session: AsyncSession,
    *,
    job_id: UUID,
    worker: Worker,
    req: JobResultSubmitRequest,
    storage: StorageBackend | None = None,
    settings: Settings | None = None,
    request_id: str = "",
) -> tuple[AIJob, bool]:
    """Commit job result via registered handler with idempotent replay and 409 stale guards."""
    cfg = settings or get_settings()
    store = storage or get_storage_backend(cfg)
    now = datetime.now(timezone.utc)

    job = await session.scalar(
        select(AIJob).where(
            AIJob.school_id == worker.school_id,
            AIJob.id == job_id,
        )
    )
    if job is None:
        raise AppError(404, "JOB_NOT_FOUND", "Job not found.")

    # Idempotent replay on already-succeeded job with matching lease_token & result_digest
    if job.status == JobStatus.SUCCEEDED:
        receipt = job.receipt_json if isinstance(job.receipt_json, dict) else {}
        if (
            job.lease_token == req.lease_token
            and receipt.get("result_digest") == req.result_digest
        ):
            return job, True
        raise AppError(
            409,
            "JOB_ALREADY_SUCCEEDED",
            "Job has already succeeded with a different lease token or digest.",
        )

    await _validate_active_lease(
        session,
        job_id=job_id,
        worker=worker,
        lease_token=req.lease_token,
        now=now,
    )

    if await _is_target_revision_stale(session, job):
        raise AppError(
            409,
            "STALE_TARGET_REVISION",
            "Target entity revision is stale; discarding late worker result.",
        )

    assert_no_forbidden_grading_fields(req.output)

    handler = _RESULT_HANDLERS.get(job.kind)
    if handler is not None:
        had_prev_settings = "settings" in session.info
        prev_settings = session.info.get("settings")
        session.info["settings"] = cfg
        try:
            await handler(session, job, req.output, store)
        finally:
            if had_prev_settings:
                session.info["settings"] = prev_settings
            else:
                session.info.pop("settings", None)

    job.status = JobStatus.SUCCEEDED
    job.completed_at = now
    job.updated_at = now
    job.error_code = None
    job.error_message = None
    job.receipt_json = {
        "result_digest": req.result_digest,
        "worker_id": str(worker.id),
        "worker_label": req.worker_id,
        "attempt": job.attempts,
        "completed_at": now.isoformat(),
    }

    worker.last_heartbeat_at = now
    if isinstance(req.output, dict):
        model_rev = req.output.get("model_revision")
        adapter_rev = req.output.get("adapter_revision")
        if isinstance(model_rev, str) and model_rev:
            worker.last_model_revision = model_rev[:128]
        if isinstance(adapter_rev, str) and adapter_rev:
            worker.last_adapter_revision = adapter_rev[:128]

    await write_audit_log(
        session,
        school_id=job.school_id,
        actor_type="WORKER",
        actor_id=worker.id,
        action="JOB_SUCCEEDED",
        resource_type="ai_jobs",
        resource_id=job.id,
        revision=job.target_revision,
        request_id=request_id or f"job:{job.id}",
        metadata={
            "kind": job.kind.value,
            "attempt": job.attempts,
            "result_digest": req.result_digest,
        },
    )
    await session.commit()
    return job, False


async def fail_job(
    session: AsyncSession,
    *,
    job_id: UUID,
    worker: Worker,
    req: JobFailRequest,
    storage: StorageBackend | None = None,
    settings: Settings | None = None,
    request_id: str = "",
) -> tuple[AIJob, bool]:
    """Handle worker failure: exponential backoff retry (15s, 60s) or terminal FAILED + hook."""
    cfg = settings or get_settings()
    store = storage or get_storage_backend(cfg)
    now = datetime.now(timezone.utc)

    job = await _validate_active_lease(
        session,
        job_id=job_id,
        worker=worker,
        lease_token=req.lease_token,
        now=now,
    )

    worker.last_heartbeat_at = now
    requeued = False

    # A shared GPU outage is not a failed student answer. Pause this run without
    # consuming the job's retry budget. Only the server's scoped HF session can do this.
    if worker.run_version == -1 and req.error_code in {"HF_QUOTA", "HF_PAUSED", "HF_LIMIT"}:
        job.attempts = max(0, job.attempts - 1)
        job.status = JobStatus.QUEUED
        job.available_at = now
        job.lease_token = job.lease_until = job.worker_id = None
        job.error_code = req.error_code
        job.error_message = "OCR paused. The page is saved for the next run."
        job.updated_at = now
        await write_audit_log(session, school_id=job.school_id, actor_type="WORKER",
            actor_id=worker.id, action="OCR_PAUSED", resource_type="ai_jobs",
            resource_id=job.id, reason=job.error_code, request_id=request_id)
        await session.commit()
        return job, True

    if req.retryable and job.attempts < job.max_attempts:
        backoff_seconds = RETRY_BACKOFF_SECONDS.get(
            job.attempts, 60 * (2 ** max(0, job.attempts - 2))
        )
        job.status = JobStatus.QUEUED
        job.available_at = now + timedelta(seconds=backoff_seconds)
        job.lease_token = None
        job.lease_until = None
        job.worker_id = None
        job.error_code = (req.error_code or "WORKER_ERROR")[:128]
        job.error_message = (req.error_message or "")[:2000]
        job.updated_at = now
        requeued = True

        await write_audit_log(
            session,
            school_id=job.school_id,
            actor_type="WORKER",
            actor_id=worker.id,
            action="JOB_RETRY_SCHEDULED",
            resource_type="ai_jobs",
            resource_id=job.id,
            revision=job.target_revision,
            reason=job.error_code,
            request_id=request_id or f"job:{job.id}",
            metadata={
                "kind": job.kind.value,
                "attempt": job.attempts,
                "backoff_seconds": backoff_seconds,
            },
        )
    else:
        job.status = JobStatus.FAILED
        job.lease_token = None
        job.lease_until = None
        job.error_code = (req.error_code or "WORKER_FAILED")[:128]
        job.error_message = (req.error_message or "")[:2000]
        job.completed_at = now
        job.updated_at = now

        fail_handler = _FAIL_HANDLERS.get(job.kind)
        if fail_handler is not None:
            await fail_handler(
                session,
                job,
                job.error_code,
                job.error_message,
                store,
            )

        await write_audit_log(
            session,
            school_id=job.school_id,
            actor_type="WORKER",
            actor_id=worker.id,
            action="JOB_FAILED",
            resource_type="ai_jobs",
            resource_id=job.id,
            revision=job.target_revision,
            reason=job.error_code,
            request_id=request_id or f"job:{job.id}",
            metadata={
                "kind": job.kind.value,
                "attempt": job.attempts,
                "retryable": req.retryable,
            },
        )

    await session.commit()
    return job, requeued


async def _verify_job_access(
    session: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    job: AIJob,
) -> None:
    """Enforce school + class/owner authorization for teacher job inspection/retry."""
    entity_type = (job.target_entity_type or "").lower()
    payload = dict(job.payload_json or {})

    if entity_type in ("media_objects", "media_object"):
        media = await session.scalar(
            select(MediaObject).where(
                MediaObject.school_id == school_id,
                MediaObject.id == job.target_entity_id,
            )
        )
        if media is not None and (
            media.owner_teacher_id == teacher.id or teacher.role == UserRole.SCHOOL_ADMIN
        ):
            return
        sub_page_class_id = await session.scalar(
            select(Exam.class_id)
            .join(
                Submission,
                (Submission.school_id == Exam.school_id) & (Submission.exam_id == Exam.id),
            )
            .join(
                SubmissionPage,
                (SubmissionPage.school_id == Submission.school_id)
                & (SubmissionPage.submission_id == Submission.id),
            )
            .where(
                SubmissionPage.school_id == school_id,
                (SubmissionPage.raw_media_id == job.target_entity_id)
                | (SubmissionPage.clean_media_id == job.target_entity_id),
            )
            .limit(1)
        )
        if sub_page_class_id is not None:
            await verify_class_access(
                session,
                school_id=school_id,
                teacher=teacher,
                class_id=sub_page_class_id,
                allow_admin=False,
            )
            return
        raise AppError(403, "JOB_ACCESS_DENIED", "You do not have access to this job.")

    if entity_type in ("submissions", "submission"):
        class_id = await session.scalar(
            select(Exam.class_id)
            .join(
                Submission,
                (Submission.school_id == Exam.school_id) & (Submission.exam_id == Exam.id),
            )
            .where(Submission.school_id == school_id, Submission.id == job.target_entity_id)
        )
        if class_id is None:
            raise AppError(404, "SUBMISSION_NOT_FOUND", "Target submission not found.")
        await verify_class_access(
            session,
            school_id=school_id,
            teacher=teacher,
            class_id=class_id,
            allow_admin=False,
        )
        return

    if entity_type in ("answers", "answer"):
        class_id = await session.scalar(
            select(Exam.class_id)
            .join(
                Submission,
                (Submission.school_id == Exam.school_id) & (Submission.exam_id == Exam.id),
            )
            .join(
                Answer,
                (Answer.school_id == Submission.school_id)
                & (Answer.submission_id == Submission.id),
            )
            .where(Answer.school_id == school_id, Answer.id == job.target_entity_id)
        )
        if class_id is None:
            raise AppError(404, "ANSWER_NOT_FOUND", "Target answer not found.")
        await verify_class_access(
            session,
            school_id=school_id,
            teacher=teacher,
            class_id=class_id,
            allow_admin=False,
        )
        return

    if entity_type in ("exams", "exam"):
        exam = await session.scalar(
            select(Exam).where(Exam.school_id == school_id, Exam.id == job.target_entity_id)
        )
        if exam is None:
            raise AppError(404, "EXAM_NOT_FOUND", "Target exam not found.")
        await verify_class_access(
            session,
            school_id=school_id,
            teacher=teacher,
            class_id=exam.class_id,
            subject_id=exam.subject_id,
            allow_admin=False,
        )
        return

    if entity_type in ("question_banks", "question_bank"):
        bank = await session.scalar(
            select(QuestionBank).where(
                QuestionBank.school_id == school_id,
                QuestionBank.id == job.target_entity_id,
            )
        )
        if bank is not None and (
            bank.owner_teacher_id == teacher.id or teacher.role == UserRole.SCHOOL_ADMIN
        ):
            return
        raise AppError(403, "JOB_ACCESS_DENIED", "You do not have access to this job.")

    if entity_type in ("questions", "question"):
        q = await session.scalar(
            select(Question).where(
                Question.school_id == school_id,
                Question.id == job.target_entity_id,
            )
        )
        if q is not None and (
            q.owner_teacher_id == teacher.id or teacher.role == UserRole.SCHOOL_ADMIN
        ):
            return
        raise AppError(403, "JOB_ACCESS_DENIED", "You do not have access to this job.")

    # Check class_id or student_id in payload_json
    payload_class_id = _parse_uuid(payload.get("class_id"))
    if payload_class_id is not None:
        await verify_class_access(
            session,
            school_id=school_id,
            teacher=teacher,
            class_id=payload_class_id,
            allow_admin=False,
        )
        return

    payload_student_id = _parse_uuid(payload.get("student_id"))
    if payload_student_id is not None:
        enrol_class_id = await session.scalar(
            select(Enrolment.class_id)
            .where(
                Enrolment.school_id == school_id,
                Enrolment.student_id == payload_student_id,
                Enrolment.status == "ACTIVE",
            )
            .limit(1)
        )
        if enrol_class_id is not None:
            await verify_class_access(
                session,
                school_id=school_id,
                teacher=teacher,
                class_id=enrol_class_id,
                allow_admin=False,
            )
            return

    if teacher.role == UserRole.SCHOOL_ADMIN:
        return
    raise AppError(403, "JOB_ACCESS_DENIED", "You do not have access to this job.")


async def get_job_status(
    session: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    job_id: UUID,
) -> AIJob:
    """Return job details after enforcing school + class/owner authorization."""
    job = await session.scalar(
        select(AIJob).where(
            AIJob.school_id == school_id,
            AIJob.id == job_id,
        )
    )
    if job is None:
        raise AppError(404, "JOB_NOT_FOUND", "Job not found.")
    await _verify_job_access(session, school_id=school_id, teacher=teacher, job=job)
    return job


async def retry_job(
    session: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    job_id: UUID,
    request_id: str,
    reason: str | None = None,
) -> AIJob:
    """Manually re-queue a FAILED or CANCELLED job after verifying access and freshness."""
    job = await session.scalar(
        select(AIJob).where(
            AIJob.school_id == school_id,
            AIJob.id == job_id,
        )
    )
    if job is None:
        raise AppError(404, "JOB_NOT_FOUND", "Job not found.")

    await _verify_job_access(session, school_id=school_id, teacher=teacher, job=job)

    if job.status not in (JobStatus.FAILED, JobStatus.CANCELLED):
        raise AppError(
            409,
            "INVALID_JOB_STATE",
            f"Only FAILED or CANCELLED jobs can be retried (current status: {job.status.value}).",
        )

    if await _is_target_revision_stale(session, job):
        raise AppError(
            409,
            "STALE_TARGET_REVISION",
            "Cannot retry job because the target entity revision is stale.",
        )

    now = datetime.now(timezone.utc)
    job.status = JobStatus.QUEUED
    job.attempts = 0
    job.available_at = now
    job.lease_token = None
    job.lease_until = None
    job.worker_id = None
    job.error_code = None
    job.error_message = None
    job.completed_at = None
    job.updated_at = now

    await write_audit_log(
        session,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="JOB_MANUAL_RETRY",
        resource_type="ai_jobs",
        resource_id=job.id,
        revision=job.target_revision,
        reason=reason or "Manual teacher retry",
        request_id=request_id,
        metadata={"kind": job.kind.value},
    )
    await session.commit()
    return job


async def get_ai_status(
    session: AsyncSession,
    *,
    school_id: UUID,
    settings: Settings,
) -> dict[str, Any]:
    """Return school worker online status, queue depths, and Groq configuration status."""
    now = datetime.now(timezone.utc)
    online_cutoff = now - timedelta(seconds=ONLINE_HEARTBEAT_WINDOW_SECONDS)

    workers = list(
        (
            await session.scalars(
                select(Worker)
                .where(Worker.school_id == school_id, Worker.is_active.is_(True))
                .order_by(Worker.created_at.asc())
            )
        ).all()
    )

    workers_online = 0
    active_workers: list[dict[str, Any]] = []
    for w in workers:
        is_online = (
            w.last_heartbeat_at is not None
            and _ensure_aware_utc(w.last_heartbeat_at) >= online_cutoff
        )
        if is_online:
            workers_online += 1
        active_workers.append(
            {
                "worker_id": w.id,
                "name": w.name,
                "allowed_skills": list(w.allowed_skills_json or []),
                "is_active": w.is_active,
                "is_online": is_online,
                "last_heartbeat_at": w.last_heartbeat_at,
                "last_model_revision": w.last_model_revision,
                "last_adapter_revision": w.last_adapter_revision,
            }
        )

    pending_statuses = (JobStatus.QUEUED, JobStatus.CLAIMED, JobStatus.RUNNING)
    status_rows = (
        await session.execute(
            select(AIJob.status, AIJob.target_queue, func.count(AIJob.id))
            .where(
                AIJob.school_id == school_id,
                AIJob.status.in_(pending_statuses),
            )
            .group_by(AIJob.status, AIJob.target_queue)
        )
    ).all()

    queue_by_status: dict[str, int] = {s.value: 0 for s in pending_statuses}
    queue_by_target: dict[str, int] = {q.value: 0 for q in TargetQueue}
    queue_depth = 0
    for st, tq, cnt in status_rows:
        c = int(cnt)
        queue_depth += c
        st_key = st.value if isinstance(st, JobStatus) else str(st)
        tq_key = tq.value if isinstance(tq, TargetQueue) else str(tq)
        queue_by_status[st_key] = queue_by_status.get(st_key, 0) + c
        queue_by_target[tq_key] = queue_by_target.get(tq_key, 0) + c

    return {
        "workers_online": workers_online,
        "active_workers": active_workers,
        "queue_depth": queue_depth,
        "queue_by_status": queue_by_status,
        "queue_by_target": queue_by_target,
        "cloud_ai_enabled": settings.cloud_configured,
        "groq_model": settings.cloud_model,
    }


async def cancel_active_jobs_for_entity(
    session: AsyncSession,
    *,
    school_id: UUID,
    target_entity_type: str,
    target_entity_id: UUID,
    target_revision: int | None = None,
    reason: str = "Superseded",
    actor_type: str = "SYSTEM",
    actor_id: UUID | None = None,
    request_id: str = "internal",
    commit: bool = False,
) -> int:
    """Cancel QUEUED/CLAIMED/RUNNING jobs for a target entity (and optional revision)."""
    now = datetime.now(timezone.utc)
    stmt = select(AIJob).where(
        AIJob.school_id == school_id,
        AIJob.target_entity_type == target_entity_type,
        AIJob.target_entity_id == target_entity_id,
        AIJob.status.in_([JobStatus.QUEUED, JobStatus.CLAIMED, JobStatus.RUNNING]),
    )
    if target_revision is not None:
        stmt = stmt.where(AIJob.target_revision == target_revision)

    jobs = list((await session.scalars(stmt)).all())
    for job in jobs:
        job.status = JobStatus.CANCELLED
        job.lease_token = None
        job.lease_until = None
        job.error_code = "CANCELLED"
        job.error_message = reason[:2000]
        job.completed_at = now
        job.updated_at = now
        await write_audit_log(
            session,
            school_id=school_id,
            actor_type=actor_type,
            actor_id=actor_id,
            action="JOB_CANCELLED",
            resource_type="ai_jobs",
            resource_id=job.id,
            revision=job.target_revision,
            reason=reason,
            request_id=request_id,
            metadata={"kind": job.kind.value},
        )

    if jobs:
        await session.flush()
    if commit:
        await session.commit()
    return len(jobs)
