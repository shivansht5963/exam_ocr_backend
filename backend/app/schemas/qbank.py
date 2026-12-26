"""Pydantic v2 request and response schemas for Milestone 6 Question Banks."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from backend.app.schemas.exams import AnswerKeyResponse, ExamQuestionResponse
from shared.schemas import DecimalMark


class QuestionBankCreateRequest(BaseModel):
    subject_id: UUID
    title: str = Field(min_length=1, max_length=255)
    media_ids: list[UUID] = Field(default_factory=list)
    prompts: list[str] = Field(default_factory=list, max_length=100)
    source_types: list[Literal["DIGITAL_PDF", "SCAN_IMAGE"]] | None = None

    @model_validator(mode="after")
    def validate_source(self):
        self.title = self.title.strip()
        if not self.title or bool(self.media_ids) == bool(self.prompts):
            raise ValueError("Provide a title and either files or questions.")
        self.prompts = [p.strip() for p in self.prompts]
        if any(not p or len(p) > 4000 for p in self.prompts):
            raise ValueError("Each prompt must contain 1 to 4000 characters.")
        if len(set(self.prompts)) != len(self.prompts):
            raise ValueError("Remove duplicate questions before creating the bank.")
        return self


class BankFileResponse(BaseModel):
    id: UUID
    school_id: UUID
    question_bank_id: UUID
    media_id: UUID
    file_order: int
    source_type: str
    extraction_status: str
    page_count: int | None = None
    warnings: list[Any] = Field(default_factory=list)
    created_at: datetime


class BankQuestionItemResponse(BaseModel):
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
    source_page_ref: str | None = None
    source_bbox: dict[str, Any] | None = None
    status: str
    is_bank_approved: bool
    latest_answer_key_id: UUID | None = None
    latest_answer_key_approved: bool | None = None
    created_at: datetime


class QuestionBankSummaryResponse(BaseModel):
    id: UUID
    school_id: UUID
    owner_teacher_id: UUID
    subject_id: UUID
    title: str
    status: str
    is_saved: bool
    question_count: int = 0
    file_count: int = 0
    created_at: datetime
    updated_at: datetime


class QuestionBankAnalyzeRequest(BaseModel):
    use_cloud_ai: bool = True


class QuestionBankAnalyzeResponse(BaseModel):
    bank_id: UUID
    status: str
    job_ids: list[UUID] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
    duplicate_warnings: list[str] = Field(default_factory=list)
    questions: list[BankQuestionItemResponse] = Field(default_factory=list)


class QuestionBankDetailResponse(BaseModel):
    id: UUID
    school_id: UUID
    owner_teacher_id: UUID
    subject_id: UUID
    title: str
    status: str
    is_saved: bool
    analysis_summary: dict[str, Any] | None = None
    files: list[BankFileResponse] = Field(default_factory=list)
    questions: list[BankQuestionItemResponse] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class QuestionBankSaveItem(BaseModel):
    question_id: UUID
    label: str | None = Field(default=None, min_length=1, max_length=64)
    prompt_text: str | None = Field(default=None, min_length=1)
    question_type: str | None = Field(default=None, max_length=64)
    topic: str | None = Field(default=None, max_length=128)
    difficulty: str | None = Field(default=None, max_length=64)
    bloom_level: str | None = Field(default=None, max_length=64)
    max_marks: DecimalMark | None = None
    mark_step: DecimalMark | None = None
    approve: bool = True


class QuestionBankSaveRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=255)
    questions: list[QuestionBankSaveItem] | None = None
    approve_all: bool = True


class QuestionBankSaveResponse(BaseModel):
    bank_id: UUID
    status: str
    is_saved: bool
    saved_question_count: int
    questions: list[BankQuestionItemResponse] = Field(default_factory=list)


class ExamImportQuestionsRequest(BaseModel):
    question_version_ids: list[UUID] = Field(min_length=1)
    update_exam_total_marks: bool = True
    is_required: bool = True


class ExamImportQuestionsResponse(BaseModel):
    exam_id: UUID
    exam_version_id: UUID
    imported_count: int
    exam_total_marks: DecimalMark
    questions: list[ExamQuestionResponse] = Field(default_factory=list)


class GenerateKeyRequest(BaseModel):
    use_cloud_ai: bool = True


class GenerateKeyResponse(BaseModel):
    question_id: UUID
    question_version_id: UUID
    status: Literal["CREATED", "QUEUED"]
    answer_key: AnswerKeyResponse | None = None
    job_id: UUID | None = None


__all__ = [
    "BankFileResponse",
    "BankQuestionItemResponse",
    "ExamImportQuestionsRequest",
    "ExamImportQuestionsResponse",
    "GenerateKeyRequest",
    "GenerateKeyResponse",
    "QuestionBankAnalyzeRequest",
    "QuestionBankAnalyzeResponse",
    "QuestionBankCreateRequest",
    "QuestionBankDetailResponse",
    "QuestionBankSummaryResponse",
    "QuestionBankSaveItem",
    "QuestionBankSaveRequest",
    "QuestionBankSaveResponse",
]
