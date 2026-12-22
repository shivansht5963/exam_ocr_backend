"""Media upload, verification, access, and retention purge schemas."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field

from shared.schemas import MediaLifecycleState, MediaPurpose


class PresignUploadRequest(BaseModel):
    purpose: MediaPurpose
    mime_type: str = Field(min_length=3, max_length=128)
    size_bytes: int = Field(gt=0)
    class_id: UUID | None = None


class PresignUploadResponse(BaseModel):
    media_id: UUID
    upload_url: str
    expires_at: datetime
    headers: dict[str, str] = Field(default_factory=dict)
    lifecycle_state: MediaLifecycleState


class ConfirmUploadRequest(BaseModel):
    class_id: UUID | None = None
    exam_id: UUID | None = None


class MediaStatusResponse(BaseModel):
    media_id: UUID
    school_id: UUID
    owner_teacher_id: UUID
    purpose: MediaPurpose
    mime_type: str
    claimed_size_bytes: int
    verified_size_bytes: int | None = None
    verified_sha256: str | None = None
    width_px: int | None = None
    height_px: int | None = None
    page_count: int | None = None
    lifecycle_state: MediaLifecycleState
    rejection_code: str | None = None
    final_key: str | None = None
    canonical_media_id: UUID | None = None
    job_id: UUID | None = None
    warnings: list[str] = Field(default_factory=list)
    retention_until: datetime | None = None
    created_at: datetime
    verified_at: datetime | None = None
    purged_at: datetime | None = None


class MediaAccessResponse(BaseModel):
    media_id: UUID
    access_url: str
    expires_at: datetime


class MediaDeleteResponse(BaseModel):
    media_id: UUID
    lifecycle_state: MediaLifecycleState
    deleted: bool


class RetentionPurgeRequest(BaseModel):
    reason: str = Field(default="Scheduled retention purge", min_length=1, max_length=500)


class RetentionPurgeResponse(BaseModel):
    expired_staging_count: int
    purged_rejected_count: int
    purged_retention_count: int
    deleted_storage_objects: int
