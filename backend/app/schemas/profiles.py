"""Pydantic v2 request and response schemas for Milestone 7 Handwriting Profiles & Research Exports."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field


class CaptureSheetCreateRequest(BaseModel):
    sheet_code: str = Field(min_length=1, max_length=128)
    media_id: UUID


class CaptureSheetResponse(BaseModel):
    id: UUID
    school_id: UUID
    student_id: UUID
    template_version: str
    sheet_code: str
    source_media_id: UUID | None = None
    status: str
    alignment_json: dict[str, Any] | None = None
    job_id: UUID | None = None
    created_by_teacher_id: UUID
    created_at: datetime


class CharacterSampleCreateRequest(BaseModel):
    capture_sheet_id: UUID
    char_label: str = Field(min_length=1, max_length=16)
    char_category: Literal["UPPER", "LOWER", "DIGIT"]
    sample_index: int = Field(ge=1, le=3)
    crop_media_id: UUID | None = None
    bbox_json: dict[str, Any] | None = None
    quality_score: float | None = Field(default=None, ge=0.0, le=1.0)
    ink_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    sharpness: float | None = Field(default=None, ge=0.0)
    flags: list[str] | None = None


class CharacterSamplePatchRequest(BaseModel):
    is_accepted: bool | None = None
    char_label: str | None = Field(default=None, min_length=1, max_length=16)
    sample_index: int | None = Field(default=None, ge=1)
    rejection_reason: str | None = Field(default=None, max_length=512)


class CharacterSampleResponse(BaseModel):
    id: UUID
    school_id: UUID
    capture_sheet_id: UUID
    student_id: UUID
    char_label: str
    char_category: str
    sample_index: int
    crop_media_id: UUID | None = None
    bbox_json: dict[str, Any] | None = None
    quality_score: float | None = None
    ink_ratio: float | None = None
    sharpness: float | None = None
    flags: list[str] = Field(default_factory=list)
    is_accepted: bool | None = None
    reviewer_teacher_id: UUID | None = None
    rejection_reason: str | None = None
    created_at: datetime
    reviewed_at: datetime | None = None


class WritingSampleCreateRequest(BaseModel):
    prompt_text: str = Field(min_length=1)
    media_id: UUID


class WritingSampleVerifyRequest(BaseModel):
    verified_text: str = Field(min_length=1)


class WritingSampleResponse(BaseModel):
    id: UUID
    school_id: UUID
    student_id: UUID
    prompt_text: str
    source_media_id: UUID
    ocr_text: str | None = None
    verified_text: str | None = None
    word_count: int | None = None
    line_count: int | None = None
    cer: float | None = None
    confusion_pairs: list[dict[str, Any]] = Field(default_factory=list)
    is_verified: bool
    verified_by_teacher_id: UUID | None = None
    job_id: UUID | None = None
    access_url: str | None = None
    created_at: datetime
    verified_at: datetime | None = None


class HandwritingProfileResponse(BaseModel):
    student_id: UUID
    school_id: UUID
    label_coverage: dict[str, Any] = Field(default_factory=dict)
    common_confusions: list[dict[str, Any]] = Field(default_factory=list)
    writing_style_summary: str | None = None
    mean_ocr_cer: float | None = None
    character_sample_count: int = 0
    accepted_character_count: int = 0
    writing_sample_count: int = 0
    verified_writing_sample_count: int = 0
    capture_sheets: list[CaptureSheetResponse] = Field(default_factory=list)
    updated_at: datetime | None = None


class ResearchExportCreateRequest(BaseModel):
    dataset_version: str = Field(default="v1.0", min_length=1, max_length=64)
    purpose: str = Field(default="RESEARCH_EXPORT", min_length=1, max_length=64)
    student_ids: list[UUID] | None = None
    class_id: UUID | None = None
    include_unverified: bool = False
    train_ratio: float = Field(default=0.8, gt=0.0, lt=1.0)


class ResearchExportResponse(BaseModel):
    id: UUID
    school_id: UUID
    requested_by_teacher_id: UUID
    dataset_version: str
    purpose: str
    export_media_id: UUID | None = None
    record_count: int
    writer_splits: dict[str, Any] = Field(default_factory=dict)
    consent_lineage: list[dict[str, Any]] = Field(default_factory=list)
    download_url: str | None = None
    created_at: datetime


__all__ = [
    "CaptureSheetCreateRequest",
    "CaptureSheetResponse",
    "CharacterSampleCreateRequest",
    "CharacterSamplePatchRequest",
    "CharacterSampleResponse",
    "HandwritingProfileResponse",
    "ResearchExportCreateRequest",
    "ResearchExportResponse",
    "WritingSampleCreateRequest",
    "WritingSampleResponse",
    "WritingSampleVerifyRequest",
]
