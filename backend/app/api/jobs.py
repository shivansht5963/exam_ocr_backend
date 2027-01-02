"""Teacher-facing job inspection, retry, and AI queue status endpoints."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Body, Depends, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import Principal, get_current_principal, get_db, get_request_id
from backend.app.config import Settings, get_settings
from backend.app.db.models import AIJob
from backend.app.schemas.jobs import (
    AIStatusResponse,
    JobRetryRequest,
    JobRetryResponse,
    JobStatusResponse,
)
from backend.app.services.job_service import get_ai_status, get_job_status, retry_job

router = APIRouter(tags=["jobs"])


def _to_job_status_response(job: AIJob) -> JobStatusResponse:
    return JobStatusResponse(
        job_id=job.id,
        school_id=job.school_id,
        kind=job.kind,
        target_queue=job.target_queue,
        priority=job.priority,
        status=job.status,
        attempts=job.attempts,
        max_attempts=job.max_attempts,
        available_at=job.available_at,
        worker_id=job.worker_id,
        lease_until=job.lease_until,
        target_entity_type=job.target_entity_type,
        target_entity_id=job.target_entity_id,
        target_revision=job.target_revision,
        receipt=job.receipt_json,
        error_code=job.error_code,
        error_message=job.error_message,
        created_at=job.created_at,
        updated_at=job.updated_at,
        completed_at=job.completed_at,
    )


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def read_job_status(
    job_id: UUID,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
) -> JobStatusResponse:
    job = await get_job_status(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        job_id=job_id,
    )
    return _to_job_status_response(job)


@router.get("/ai/status", response_model=AIStatusResponse)
async def read_ai_status(
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AIStatusResponse:
    data = await get_ai_status(
        db,
        school_id=principal.school_id,
        settings=settings,
    )
    if settings.OCR_PROVIDER == "huggingface":
        from backend.app.services import hf_launch
        return AIStatusResponse(**data, **await hf_launch.status(db, principal.school_id, settings, data))
    if settings.MODAL_PILOT_URL:
        from backend.app.services.modal_launch import progress
    else:
        from backend.app.services.kaggle_launch import progress

    return AIStatusResponse(**data, ocr_provider="modal" if settings.MODAL_PILOT_URL else "kaggle", launch_state=await progress(db, principal.school_id, settings, data))


@router.post(
    "/jobs/{job_id}/retry",
    response_model=JobRetryResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def retry_failed_job(
    job_id: UUID,
    payload: JobRetryRequest | None = Body(default=None),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> JobRetryResponse:
    job = await retry_job(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        job_id=job_id,
        request_id=request_id,
        reason=payload.reason if payload else None,
    )
    return JobRetryResponse(
        job_id=job.id,
        status=job.status,
        attempts=job.attempts,
        max_attempts=job.max_attempts,
        available_at=job.available_at,
    )


@router.post("/ai/start", status_code=202)
async def start_processing(
    request: Request,
    provider: Literal["kaggle"] | None = None,
    exam_id: UUID | None = None,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
    request_id: str = Depends(get_request_id),
) -> dict[str, str]:
    """Start a GPU worker for the authenticated school's pending jobs."""
    if settings.OCR_PROVIDER == "huggingface":
        from backend.app.services import hf_launch
        message = await hf_launch.start(db, principal, settings, request_id,
            request.app.state.session_maker, exam_id, provider)
        return {"message": message}
    if settings.MODAL_PILOT_URL:
        from backend.app.services.modal_launch import start
    else:
        from backend.app.services.kaggle_launch import start

    return {"message": await start(db, principal, settings, request_id, exam_id=exam_id)}
