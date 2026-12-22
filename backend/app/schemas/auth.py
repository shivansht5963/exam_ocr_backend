"""Authentication, RBAC, admin, and audit schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from shared.schemas import UserRole


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=255)
    password: str = Field(min_length=1, max_length=256)
    school_slug: str | None = None


class RefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=16, max_length=512)


class LogoutRequest(BaseModel):
    refresh_token: str | None = None


class TeacherSummary(BaseModel):
    id: UUID
    school_id: UUID
    email: str
    full_name: str
    role: UserRole
    is_active: bool
    created_at: datetime


class AssignedClassInfo(BaseModel):
    class_id: UUID
    class_name: str
    division: str
    term: str
    subject_id: UUID
    subject_code: str
    subject_name: str


class MeResponse(BaseModel):
    teacher: TeacherSummary
    classes: list[AssignedClassInfo] = Field(default_factory=list)


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int
    teacher: TeacherSummary


class AdminCreateTeacherRequest(BaseModel):
    email: str = Field(min_length=3, max_length=255)
    password: str = Field(min_length=8, max_length=256)
    full_name: str = Field(min_length=1, max_length=255)
    role: UserRole = UserRole.TEACHER
    reason: str = Field(min_length=1, max_length=500)


class AdminPatchTeacherRequest(BaseModel):
    full_name: str | None = Field(default=None, min_length=1, max_length=255)
    role: UserRole | None = None
    is_active: bool | None = None
    reason: str = Field(min_length=1, max_length=500)


class ClassTeacherAssignmentInput(BaseModel):
    teacher_id: UUID
    subject_id: UUID


class AssignClassTeachersRequest(BaseModel):
    assignments: list[ClassTeacherAssignmentInput]
    reason: str = Field(min_length=1, max_length=500)


class AssignClassTeachersResponse(BaseModel):
    class_id: UUID
    assignments: list[AssignedClassInfo]


class AuditLogItem(BaseModel):
    id: UUID
    school_id: UUID
    actor_type: str
    actor_id: UUID | None = None
    action: str
    resource_type: str
    resource_id: UUID | None = None
    revision: int | None = None
    reason: str | None = None
    request_id: str
    metadata: dict[str, Any] | None = None
    created_at: datetime
