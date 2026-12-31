"""Pydantic v2 schemas for submissions, spans, revisions, AI/teacher grading, roster attendance, and result releases."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from backend.app.schemas.jobs import AIStatusResponse
from shared.schemas import (
    AttendanceStatus,
    CaptureMode,
    CriterionScoreItem,
    DecimalMark,
    MappingStatus,
    NormBBox,
    SpanSource,
    SubmissionState,
    ValidationStatus,
)


class SubmissionCreateRequest(BaseModel):
    exam_roster_id: UUID
    attempt_number: int = Field(default=1, ge=1, le=20)
    capture_mode: CaptureMode | None = None


class SubmissionResponse(BaseModel):
    id: UUID
    school_id: UUID
    exam_id: UUID
    exam_version_id: UUID
    exam_roster_id: UUID
    attempt_number: int
    revision: int
    state: SubmissionState
    capture_mode: CaptureMode
    uploaded_by_teacher_id: UUID
    total_awarded_marks: DecimalMark | None = None
    approved_by_teacher_id: UUID | None = None
    approved_at: datetime | None = None
    reopen_reason: str | None = None
    reopened_by_teacher_id: UUID | None = None
    etag: int
    created_at: datetime
    updated_at: datetime
    roll_number: str | None = None
    student_display_name: str | None = None
    page_count: int | None = None
    mapped_answer_count: int | None = None
    unresolved_answer_count: int | None = None
    total_answer_count: int | None = None


class SubmissionPagesAttachRequest(BaseModel):
    media_ids: list[UUID] = Field(min_length=1)


class SubmissionPageResponse(BaseModel):
    id: UUID
    school_id: UUID
    submission_id: UUID
    page_number: int
    page_revision: int
    raw_media_id: UUID
    clean_media_id: UUID | None = None
    access_url: str | None = None
    clean_access_url: str | None = None
    template_alignment_json: dict[str, Any] | None = None
    capture_quality_json: dict[str, Any] | None = None
    is_active: bool
    created_at: datetime


class SubmissionProcessRequest(BaseModel):
    ocr_texts: dict[str, Any] | None = None


class SubmissionProcessResponse(BaseModel):
    submission_id: UUID
    revision: int
    state: SubmissionState
    job_ids: list[UUID] = Field(default_factory=list)


class AnswerSpanResponse(BaseModel):
    id: UUID
    school_id: UUID
    answer_id: UUID
    submission_id: UUID
    page_id: UUID
    page_revision: int
    span_order: int
    norm_bbox: NormBBox
    source: SpanSource
    is_confirmed: bool
    created_at: datetime


class AnswerRevisionResponse(BaseModel):
    id: UUID
    school_id: UUID
    answer_id: UUID
    revision_num: int
    linked_ocr_run_id: UUID | None = None
    transcript_text: str
    editor_teacher_id: UUID | None = None
    edit_reason: str | None = None
    created_at: datetime


class GradeDraftResponse(BaseModel):
    id: UUID
    school_id: UUID
    answer_id: UUID
    answer_revision_id: UUID
    answer_key_id: UUID
    model_id: str
    prompt_version: str
    criteria: list[CriterionScoreItem]
    raw_total: DecimalMark
    ai_confidence: float | None = None
    warnings: list[str] = Field(default_factory=list)
    validation_status: ValidationStatus
    rejection_reasons: list[str] = Field(default_factory=list)
    is_stale: bool
    created_at: datetime


class GradeDecisionResponse(BaseModel):
    id: UUID
    school_id: UUID
    answer_id: UUID
    answer_revision_id: UUID
    optional_draft_id: UUID | None = None
    is_counted: bool
    criterion_marks: list[CriterionScoreItem]
    total_marks: DecimalMark
    override_reason: str | None = None
    reviewer_teacher_id: UUID
    decided_at: datetime
    is_current: bool
    created_at: datetime


class AnswerDetailResponse(BaseModel):
    id: UUID
    school_id: UUID
    submission_id: UUID
    exam_question_id: UUID
    question_label: str
    max_marks: DecimalMark
    mark_step: DecimalMark
    is_required: bool
    choice_group_id: UUID | None = None
    current_revision_num: int
    mapping_status: MappingStatus
    current_draft_id: UUID | None = None
    current_decision_id: UUID | None = None
    etag: int
    spans: list[AnswerSpanResponse] = Field(default_factory=list)
    visual_review: list[str] = Field(default_factory=list)
    revisions: list[AnswerRevisionResponse] = Field(default_factory=list)
    drafts: list[GradeDraftResponse] = Field(default_factory=list)
    decisions: list[GradeDecisionResponse] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class SubmissionDetailResponse(SubmissionResponse):
    pages: list[SubmissionPageResponse] = Field(default_factory=list)
    answers: list[AnswerDetailResponse] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class AnswerSpanInput(BaseModel):
    page_id: UUID
    page_revision: int | None = Field(default=None, ge=1)
    span_order: int = Field(ge=1)
    norm_bbox: NormBBox
    source: SpanSource = SpanSource.TEACHER_MANUAL
    is_confirmed: bool = True


class AnswerSpansPatchRequest(BaseModel):
    mapping_status: MappingStatus | None = None
    spans: list[AnswerSpanInput] | None = None
    expected_etag: int | str | None = None


class AnswerTextPatchRequest(BaseModel):
    transcript_text: str
    edit_reason: str | None = Field(default=None, max_length=512)
    expected_etag: int | str | None = None


class ManualTakeoverRequest(BaseModel):
    reason: str | None = Field(default=None, max_length=512)


class ManualTakeoverResponse(BaseModel):
    submission_id: UUID
    revision: int
    state: SubmissionState
    cancelled_job_ids: list[UUID] = Field(default_factory=list)
    etag: int


class AnswerGradeRequest(BaseModel):
    force_worker: bool = False


class AnswerGradeResponse(BaseModel):
    mode: Literal["inline_groq", "inline_xai", "queued_worker", "fallback"]
    answer_id: UUID
    job_id: UUID | None = None
    draft: GradeDraftResponse | None = None


class CriterionMarkInput(BaseModel):
    id: str = Field(min_length=1)
    marks: DecimalMark
    evidence: str = ""


class AnswerDecisionPutRequest(BaseModel):
    criterion_marks: list[CriterionMarkInput] = Field(min_length=1)
    is_counted: bool = True
    override_reason: str | None = Field(default=None, max_length=1000)
    optional_draft_id: UUID | None = None
    expected_etag: int | str | None = None


class SubmissionApproveRequest(BaseModel):
    expected_etag: int | str | None = None


class ExamRosterPatchRequest(BaseModel):
    attendance_status: AttendanceStatus
    exclusion_reason: str | None = Field(default=None, max_length=512)


class ExamRosterResponse(BaseModel):
    id: UUID
    school_id: UUID
    exam_version_id: UUID
    enrolment_id: UUID
    student_id: UUID
    roll_number: str
    display_name: str | None = None
    school_record_id: str | None = None
    attendance_status: AttendanceStatus
    exclusion_reason: str | None = None
    updated_by_teacher_id: UUID | None = None
    predecessor_roster_id: UUID | None = None
    created_at: datetime
    updated_at: datetime


class SubmissionReopenRequest(BaseModel):
    reason: str = Field(min_length=1, max_length=1000)
    expected_etag: int | str | None = None


class ResultsPublishRequest(BaseModel):
    expected_etag: int | str | None = None


class ReleaseItemResponse(BaseModel):
    id: UUID
    school_id: UUID
    result_release_id: UUID
    exam_roster_id: UUID
    submission_id: UUID | None = None
    roll_number: str
    attendance_status: AttendanceStatus
    per_question_marks: dict[str, Any] = Field(default_factory=dict)
    total_marks: DecimalMark | None = None
    max_marks: DecimalMark
    decision_ids: list[str] = Field(default_factory=list)
    created_at: datetime


class ResultReleaseResponse(BaseModel):
    id: UUID
    school_id: UUID
    exam_id: UUID
    exam_version_id: UUID
    release_revision: int
    superseded_release_id: UUID | None = None
    released_by_teacher_id: UUID
    reopen_reason: str | None = None
    released_at: datetime
    items: list[ReleaseItemResponse] = Field(default_factory=list)


class InboxSubmissionItem(BaseModel):
    id: UUID
    submission_id: UUID
    exam_id: UUID
    exam_title: str
    subject_code: str
    class_name: str
    exam_roster_id: UUID
    roll_number: str
    student_display_name: str
    attempt_number: int
    revision: int
    state: SubmissionState
    page_count: int
    mapped_answer_count: int
    unresolved_answer_count: int
    total_answer_count: int
    total_awarded_marks: DecimalMark | None = None
    etag: int
    updated_at: datetime


class InboxResponse(BaseModel):
    items: list[InboxSubmissionItem]
    next_cursor: str | None = None
    ai_status: AIStatusResponse
