"""Worker pull-protocol API endpoints (/v1/worker/*)."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Response, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import get_db, get_request_id, get_storage
from backend.app.config import Settings, get_settings
from backend.app.core.errors import AppError
from backend.app.core.security import hash_token
from backend.app.db.models import Worker
from backend.app.schemas.jobs import (
    JobClaimPayload,
    JobFailAckResponse,
    JobFailRequest,
    JobResultAckResponse,
    JobResultSubmitRequest,
    WorkerClaimRequest,
    WorkerHeartbeatRequest,
    WorkerHeartbeatResponse,
    WorkerUrlsRequest,
    WorkerUrlsResponse,
)
from backend.app.services.job_service import (
    authenticate_worker_token,
    claim_job,
    fail_job,
    get_job_urls,
    heartbeat_job,
    submit_job_result,
)
from backend.app.services.storage_service import StorageBackend

router = APIRouter(prefix="/worker", tags=["worker"])

_worker_bearer = HTTPBearer(auto_error=False)


def get_worker_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(_worker_bearer),
) -> str:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise AppError(401, "UNAUTHORIZED", "Missing worker Bearer authentication token.")
    return credentials.credentials.strip()


async def get_current_worker(
    token: str = Depends(get_worker_token),
    db: AsyncSession = Depends(get_db),
) -> Worker:
    return await authenticate_worker_token(db, token=token)


@router.get("/modal-ready", status_code=204)
async def verify_modal_session(
    worker: Worker = Depends(get_current_worker),
    token: str = Depends(get_worker_token),
    settings: Settings = Depends(get_settings),
) -> Response:
    if (not settings.modal_pilot_configured or worker.run_version != 0
            or worker.run_exam_id != settings.MODAL_PILOT_EXAM_ID
            or worker.run_digest != hash_token(token)):
        raise AppError(403, "INVALID_PILOT", "A valid pilot session is required.")
    return Response(status_code=204)


@router.get("/ready", status_code=204)
async def verify_worker(worker: Worker = Depends(get_current_worker)) -> Response:
    """Confirm an authenticated worker without claiming a job or advertising availability."""
    return Response(status_code=204)


@router.post(
    "/jobs/claim",
    response_model=JobClaimPayload,
    responses={204: {"description": "No eligible jobs available"}},
)
async def claim_worker_job(
    payload: WorkerClaimRequest,
    worker: Worker = Depends(get_current_worker),
    token: str = Depends(get_worker_token),
    db: AsyncSession = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> Any:
    if worker.run_version == -1 and hash_token(token) != worker.token_hash:
        from backend.app.services.hf_launch import SKILLS
        if (settings.OCR_PROVIDER != "huggingface" or not worker.run_exam_id
                or not payload.skills or not set(payload.skills).issubset(SKILLS)):
            raise AppError(403, "OCR_SCOPE", "This worker can only read handwriting for one exam.")
    if worker.run_version == 0 and hash_token(token) != worker.token_hash:
        from backend.app.services.modal_launch import SKILLS
        if (not settings.modal_pilot_configured or worker.run_exam_id != settings.MODAL_PILOT_EXAM_ID
                or not payload.skills or not set(payload.skills).issubset(SKILLS)):
            raise AppError(403, "PILOT_SCOPE", "The pilot only processes handwriting and page mapping.")
    claimed = await claim_job(
        db,
        worker=worker,
        skills=payload.skills,
        exam_id=worker.run_exam_id if hash_token(token) != worker.token_hash else None,
        release_if_empty=payload.release_if_empty,
        storage=storage,
        settings=settings,
    )
    if claimed is None:
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    return claimed


@router.post("/jobs/{job_id}/heartbeat", response_model=WorkerHeartbeatResponse)
async def heartbeat_worker_job(
    job_id: UUID,
    payload: WorkerHeartbeatRequest,
    worker: Worker = Depends(get_current_worker),
    db: AsyncSession = Depends(get_db),
) -> WorkerHeartbeatResponse:
    job = await heartbeat_job(
        db,
        job_id=job_id,
        worker=worker,
        lease_token=payload.lease_token,
    )
    return WorkerHeartbeatResponse(
        job_id=job.id,
        status=job.status,
        lease_until=job.lease_until,
    )


@router.post("/jobs/{job_id}/urls", response_model=WorkerUrlsResponse)
async def issue_worker_job_urls(
    job_id: UUID,
    payload: WorkerUrlsRequest,
    worker: Worker = Depends(get_current_worker),
    db: AsyncSession = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> WorkerUrlsResponse:
    download_urls, upload_urls, expires_at = await get_job_urls(
        db,
        job_id=job_id,
        worker=worker,
        req=payload,
        storage=storage,
        settings=settings,
    )
    return WorkerUrlsResponse(
        download_urls=download_urls,
        upload_urls=upload_urls,
        expires_at=expires_at,
    )


@router.post("/jobs/{job_id}/result", response_model=JobResultAckResponse)
async def submit_worker_job_result(
    job_id: UUID,
    payload: JobResultSubmitRequest,
    worker: Worker = Depends(get_current_worker),
    db: AsyncSession = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
    settings: Settings = Depends(get_settings),
    request_id: str = Depends(get_request_id),
) -> JobResultAckResponse:
    job, replayed = await submit_job_result(
        db,
        job_id=job_id,
        worker=worker,
        req=payload,
        storage=storage,
        settings=settings,
        request_id=request_id,
    )
    return JobResultAckResponse(
        job_id=job.id,
        status=job.status,
        completed_at=job.completed_at,
        idempotent_replay=replayed,
    )


@router.post("/jobs/{job_id}/fail", response_model=JobFailAckResponse)
async def fail_worker_job(
    job_id: UUID,
    payload: JobFailRequest,
    worker: Worker = Depends(get_current_worker),
    db: AsyncSession = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
    settings: Settings = Depends(get_settings),
    request_id: str = Depends(get_request_id),
) -> JobFailAckResponse:
    job, requeued = await fail_job(
        db,
        job_id=job_id,
        worker=worker,
        req=payload,
        storage=storage,
        settings=settings,
        request_id=request_id,
    )
    return JobFailAckResponse(
        job_id=job.id,
        status=job.status,
        attempts=job.attempts,
        max_attempts=job.max_attempts,
        available_at=job.available_at,
        requeued=requeued,
    )
