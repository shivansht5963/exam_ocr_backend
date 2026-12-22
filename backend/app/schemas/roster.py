"""Class, subject, student, enrolment, CSV import, and consent schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from shared.schemas import ConsentPurpose


class ClassCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    division: str = Field(default="", max_length=64)
    term: str = Field(min_length=1, max_length=64)
    academic_year: str = Field(default="2026", max_length=32)


class ClassResponse(BaseModel):
    id: UUID
    school_id: UUID
    name: str
    division: str
    term: str
    academic_year: str
    is_active: bool
    created_at: datetime


class SubjectCreateRequest(BaseModel):
    code: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=255)


class SubjectResponse(BaseModel):
    id: UUID
    school_id: UUID
    code: str
    name: str
    created_at: datetime


class StudentCreateRequest(BaseModel):
    display_name: str = Field(min_length=1, max_length=255)
    school_record_id: str = Field(min_length=1, max_length=128)


class StudentResponse(BaseModel):
    id: UUID
    school_id: UUID
    display_name: str
    school_record_id: str
    is_active: bool
    created_at: datetime


class ClassStudentEnrolRequest(BaseModel):
    student_id: UUID | None = None
    display_name: str | None = Field(default=None, min_length=1, max_length=255)
    school_record_id: str | None = Field(default=None, min_length=1, max_length=128)
    term: str | None = Field(default=None, min_length=1, max_length=64)
    roll_number: str = Field(min_length=1, max_length=64)


class EnrolmentResponse(BaseModel):
    id: UUID
    school_id: UUID
    student_id: UUID
    class_id: UUID
    term: str
    roll_number: str
    status: str
    display_name: str | None = None
    school_record_id: str | None = None
    started_at: datetime
    ended_at: datetime | None = None
    created_at: datetime


class EnrolmentPatchRequest(BaseModel):
    roll_number: str | None = Field(default=None, min_length=1, max_length=64)
    status: Literal["ACTIVE", "WITHDRAWN", "ARCHIVED"] | None = None


class RosterImportRequest(BaseModel):
    mode: Literal["preview", "commit"]
    csv_text: str = Field(min_length=1)
    term: str | None = None


class RosterImportRowResult(BaseModel):
    row_number: int
    school_record_id: str
    display_name: str
    roll_number: str
    action: str
    error: str | None = None


class RosterImportResponse(BaseModel):
    mode: Literal["preview", "commit"]
    class_id: UUID
    term: str
    valid_count: int
    error_count: int
    committed_count: int
    rows: list[RosterImportRowResult]


class ConsentCreateRequest(BaseModel):
    purpose: ConsentPurpose
    policy_revision: str = Field(default="2026.1", min_length=1, max_length=64)
    evidence_ref: str | None = Field(default=None, max_length=255)
    expires_at: datetime | None = None


class ConsentWithdrawRequest(BaseModel):
    reason: str | None = Field(default=None, max_length=500)


class ConsentResponse(BaseModel):
    id: UUID
    school_id: UUID
    student_id: UUID
    purpose: ConsentPurpose
    policy_revision: str
    recorded_by_teacher_id: UUID
    evidence_ref: str | None = None
    granted_at: datetime
    expires_at: datetime | None = None
    withdrawn_at: datetime | None = None
    created_at: datetime
