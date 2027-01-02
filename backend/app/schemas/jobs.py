"""Job queue, AI status, and worker protocol schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from shared.schemas import (
    JobClaimPayload,
    JobFailRequest,
    JobResultSubmitRequest,
    JobStatus,
    TargetQueue,
    TaskKind,
    WorkerClaimRequest,
    WorkerHeartbeatRequest,
    WorkerHeartbeatResponse,
    WorkerUrlsRequest,
    WorkerUrlsResponse,
)


class JobStatusResponse(BaseModel):
    job_id: UUID
    school_id: UUID
    kind: TaskKind
    target_queue: TargetQueue
    priority: int
    status: JobStatus
    attempts: int
    max_attempts: int
    available_at: datetime
    worker_id: UUID | None = None
    lease_until: datetime | None = None
    target_entity_type: str
    target_entity_id: UUID
    target_revision: int | None = None
    receipt: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None = None


class ActiveWorkerSummary(BaseModel):
    worker_id: UUID
    name: str
    allowed_skills: list[str] = Field(default_factory=list)
    is_active: bool
    is_online: bool
    last_heartbeat_at: datetime | None = None
    last_model_revision: str | None = None
    last_adapter_revision: str | None = None


class AIStatusResponse(BaseModel):
    launch_state: str = "idle"
    ocr_provider: str = "kaggle"
    launch_message: str | None = None
    kaggle_fallback: bool = False
    workers_online: int
    active_workers: list[ActiveWorkerSummary] = Field(default_factory=list)
    queue_depth: int
    queue_by_status: dict[str, int] = Field(default_factory=dict)
    queue_by_target: dict[str, int] = Field(default_factory=dict)
    cloud_ai_enabled: bool
    groq_model: str


class JobRetryRequest(BaseModel):
    reason: str | None = Field(default=None, max_length=500)


class JobRetryResponse(BaseModel):
    job_id: UUID
    status: JobStatus
    attempts: int
    max_attempts: int
    available_at: datetime


class JobResultAckResponse(BaseModel):
    job_id: UUID
    status: JobStatus
    completed_at: datetime | None = None
    idempotent_replay: bool = False


class JobFailAckResponse(BaseModel):
    job_id: UUID
    status: JobStatus
    attempts: int
    max_attempts: int
    available_at: datetime
    requeued: bool


__all__ = [
    "AIStatusResponse",
    "ActiveWorkerSummary",
    "JobClaimPayload",
    "JobFailAckResponse",
    "JobFailRequest",
    "JobResultAckResponse",
    "JobResultSubmitRequest",
    "JobRetryRequest",
    "JobRetryResponse",
    "JobStatus",
    "JobStatusResponse",
    "TargetQueue",
    "TaskKind",
    "WorkerClaimRequest",
    "WorkerHeartbeatRequest",
    "WorkerHeartbeatResponse",
    "WorkerUrlsRequest",
    "WorkerUrlsResponse",
]
