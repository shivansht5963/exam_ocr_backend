"""Pydantic v2 request and response schemas for exams, questions, answer keys, and printing."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from shared.schemas import (
    AnswerKeySource,
    CaptureMode,
    DecimalMark,
    ExamState,
    NormBBox,
    RubricCriterionDef,
)


class ChoiceGroupConfig(BaseModel):
    group_code: str = Field(min_length=1, max_length=64)
    title: str | None = Field(default=None, max_length=255)
    required_count: int = Field(ge=1)
    selection_policy: Literal["BEST_K", "TEACHER_SELECT"] = "BEST_K"


class ChoiceGroupResponse(BaseModel):
    id: UUID
    exam_version_id: UUID
    group_code: str
    title: str
    required_count: int
    total_options: int
    selection_policy: str
    created_at: datetime


class ExamCreateRequest(BaseModel):
    class_id: UUID
    subject_id: UUID
    title: str = Field(min_length=1, max_length=255)
    exam_date: date | None = None
    capture_mode: CaptureMode = CaptureMode.TEMPLATE_FIRST
    total_marks: DecimalMark | None = None


class ExamPatchRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=255)
    exam_date: date | None = None
    capture_mode: CaptureMode | None = None
    total_marks: DecimalMark | None = None
    choice_groups: list[ChoiceGroupConfig] | None = None
    expected_etag: int | str | None = None


class ExamQuestionCreateRequest(BaseModel):
    label: str = Field(min_length=1, max_length=64)
    subpart: str | None = Field(default=None, max_length=64)
    prompt_text: str = Field(min_length=1)
    question_type: str = Field(default="SHORT_ANSWER", max_length=64)
    topic: str | None = Field(default=None, max_length=128)
    difficulty: str | None = Field(default=None, max_length=64)
    bloom_level: str | None = Field(default=None, max_length=64)
    max_marks: DecimalMark
    mark_step: DecimalMark = Field(default="0.50")
    display_order: int | None = Field(default=None, ge=1)
    diagram_media_id: UUID | None = None
    choice_group_code: str | None = Field(default=None, max_length=64)
    choice_group_title: str | None = Field(default=None, max_length=255)
    choice_group_required_count: int | None = Field(default=None, ge=1)
    choice_group_selection_policy: Literal["BEST_K", "TEACHER_SELECT"] | None = None
    is_required: bool | None = None


class QuestionPatchRequest(BaseModel):
    exam_id: UUID | None = None
    label: str | None = Field(default=None, min_length=1, max_length=64)
    subpart: str | None = Field(default=None, max_length=64)
    prompt_text: str | None = Field(default=None, min_length=1)
    question_type: str | None = Field(default=None, max_length=64)
    topic: str | None = Field(default=None, max_length=128)
    difficulty: str | None = Field(default=None, max_length=64)
    bloom_level: str | None = Field(default=None, max_length=64)
    max_marks: DecimalMark | None = None
    mark_step: DecimalMark | None = None
    display_order: int | None = Field(default=None, ge=1)
    diagram_media_id: UUID | None = None
    choice_group_code: str | None = Field(default=None, max_length=64)
    is_required: bool | None = None


class AnswerKeyPutRequest(BaseModel):
    source: AnswerKeySource = AnswerKeySource.TEACHER_TYPED
    reference_text: str = Field(min_length=1)
    supporting_media_id: UUID | None = None
    criteria: list[RubricCriterionDef] = Field(min_length=1)


class AnswerKeyResponse(BaseModel):
    id: UUID
    school_id: UUID
    question_id: UUID
    question_version_id: UUID
    key_version: int
    source: AnswerKeySource
    reference_text: str
    supporting_media_id: UUID | None = None
    criteria: list[RubricCriterionDef]
    is_approved: bool
    approved_by_teacher_id: UUID | None = None
    approved_at: datetime | None = None
    created_by_teacher_id: UUID
    created_at: datetime


class ExamQuestionResponse(BaseModel):
    id: UUID
    school_id: UUID
    exam_version_id: UUID
    source_question_id: UUID | None = None
    source_question_version_id: UUID | None = None
    pinned_answer_key_id: UUID | None = None
    choice_group_id: UUID | None = None
    choice_group_code: str | None = None
    display_order: int
    label: str
    subpart: str | None = None
    prompt_text: str
    diagram_media_id: UUID | None = None
    max_marks: DecimalMark
    mark_step: DecimalMark
    criteria: list[RubricCriterionDef] | None = None
    is_required: bool
    latest_answer_key: AnswerKeyResponse | None = None
    created_at: datetime


class QuestionPatchResponse(BaseModel):
    question_id: UUID
    question_version_id: UUID
    version_num: int
    label: str
    prompt_text: str
    question_type: str
    topic: str | None = None
    difficulty: str | None = None
    bloom_level: str | None = None
    max_marks: DecimalMark
    mark_step: DecimalMark
    media_id: UUID | None = None
    status: str
    updated_draft_exam_question_ids: list[UUID] = Field(default_factory=list)
    created_at: datetime


class ExamVersionResponse(BaseModel):
    id: UUID
    exam_id: UUID
    paper_revision: int
    template_version: str
    capture_mode: CaptureMode
    total_marks: DecimalMark
    student_pdf_media_id: UUID | None = None
    teacher_key_pdf_media_id: UUID | None = None
    template_layout_json: dict[str, Any] | None = None
    published_by_teacher_id: UUID | None = None
    published_at: datetime | None = None
    created_at: datetime


class ExamResponse(BaseModel):
    id: UUID
    school_id: UUID
    class_id: UUID
    subject_id: UUID
    created_by_teacher_id: UUID
    title: str
    exam_date: date | None = None
    capture_mode: CaptureMode
    total_marks: DecimalMark
    state: ExamState
    current_version_id: UUID | None = None
    latest_release_id: UUID | None = None
    etag: int
    created_at: datetime
    updated_at: datetime


class ExamDetailResponse(ExamResponse):
    current_version: ExamVersionResponse | None = None
    choice_groups: list[ChoiceGroupResponse] = Field(default_factory=list)
    questions: list[ExamQuestionResponse] = Field(default_factory=list)
    roster_count: int = 0


class ExamPublishRequest(BaseModel):
    choice_groups: list[ChoiceGroupConfig] | None = None
    expected_etag: int | str | None = None


class ExamPublishResponse(BaseModel):
    exam: ExamResponse
    exam_version: ExamVersionResponse
    choice_groups: list[ChoiceGroupResponse] = Field(default_factory=list)
    questions: list[ExamQuestionResponse] = Field(default_factory=list)
    roster_count: int
    student_pdf_media_id: UUID
    teacher_key_pdf_media_id: UUID


class PrintTemplateBoxMeta(BaseModel):
    question_label: str
    exam_question_id: UUID
    page_number: int
    span_order: int = 1
    norm_bbox: NormBBox
    max_marks: DecimalMark
    is_required: bool
    choice_group_code: str | None = None


class PrintLayoutJsonResponse(BaseModel):
    exam_id: UUID
    exam_version_id: UUID
    paper_revision: int
    paper_version: str
    template_version: str
    variant: Literal["student", "teacher_key"]
    capture_mode: CaptureMode
    student_pdf_media_id: UUID | None = None
    teacher_key_pdf_media_id: UUID | None = None
    template_layout: dict[str, Any]
    teacher_keys: list[dict[str, Any]] | None = None


class ExamQuestionDeleteResponse(BaseModel):
    deleted_exam_question_id: UUID
    exam_id: UUID
    etag: int
