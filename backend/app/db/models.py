"""Normalized ORM models for the Exam Management Backend."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Enum as SAEnum,
    Float,
    ForeignKeyConstraint,
    Index,
    Integer,
    LargeBinary,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.db.base import Base, JSONType, SchoolOwnedMixin, school_table_args, utcnow
from shared.schemas import (
    AnswerKeySource,
    AttendanceStatus,
    CaptureMode,
    ConsentPurpose,
    ExamState,
    JobStatus,
    MappingStatus,
    MediaLifecycleState,
    MediaPurpose,
    SpanSource,
    SubmissionState,
    TargetQueue,
    TaskKind,
    UserRole,
    ValidationStatus,
)


def _enum(enum_cls: type) -> SAEnum:
    return SAEnum(enum_cls, native_enum=False, length=50)


# ---------------------------------------------------------------------------
# 1. Identity, Classrooms & Consent (9 tables)
# ---------------------------------------------------------------------------


class School(Base):
    __tablename__ = "schools"

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    slug: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="ACTIVE")
    policy_version: Mapped[str] = mapped_column(String(64), nullable=False, default="2026.1")
    retention_days: Mapped[int] = mapped_column(Integer, nullable=False, default=30)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class Teacher(SchoolOwnedMixin, Base):
    __tablename__ = "teachers"
    __table_args__ = school_table_args(
        "teachers",
        UniqueConstraint("school_id", "email_normalized", name="uq_teachers_school_email"),
    )

    email_normalized: Mapped[str] = mapped_column(String(255), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(512), nullable=False)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[UserRole] = mapped_column(_enum(UserRole), nullable=False, default=UserRole.TEACHER)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class Session(SchoolOwnedMixin, Base):
    __tablename__ = "sessions"
    __table_args__ = school_table_args(
        "sessions",
        ForeignKeyConstraint(
            ["school_id", "teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_sessions_teacher",
            ondelete="CASCADE",
        ),
        Index("ix_sessions_teacher_revoked", "teacher_id", "revoked_at"),
        Index("ix_sessions_family_id", "family_id"),
    )

    teacher_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    refresh_token_hash: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    family_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    rotated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class SchoolClass(SchoolOwnedMixin, Base):
    __tablename__ = "classes"
    __table_args__ = school_table_args(
        "classes",
        UniqueConstraint("school_id", "name", "division", "term", name="uq_classes_school_name_div_term"),
    )

    name: Mapped[str] = mapped_column(String(128), nullable=False)
    division: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    term: Mapped[str] = mapped_column(String(64), nullable=False)
    academic_year: Mapped[str] = mapped_column(String(32), nullable=False, default="2026")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class Subject(SchoolOwnedMixin, Base):
    __tablename__ = "subjects"
    __table_args__ = school_table_args(
        "subjects",
        UniqueConstraint("school_id", "code", name="uq_subjects_school_code"),
    )

    code: Mapped[str] = mapped_column(String(64), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class TeacherClass(SchoolOwnedMixin, Base):
    __tablename__ = "teacher_classes"
    __table_args__ = school_table_args(
        "teacher_classes",
        ForeignKeyConstraint(
            ["school_id", "teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_teacher_classes_teacher",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "class_id"],
            ["classes.school_id", "classes.id"],
            name="fk_teacher_classes_class",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "subject_id"],
            ["subjects.school_id", "subjects.id"],
            name="fk_teacher_classes_subject",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "assigned_by_teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_teacher_classes_assigned_by",
            ondelete="SET NULL",
        ),
        UniqueConstraint(
            "teacher_id", "class_id", "subject_id", name="uq_teacher_classes_teacher_class_subj"
        ),
    )

    teacher_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    class_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    subject_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    assigned_by_teacher_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class Student(SchoolOwnedMixin, Base):
    __tablename__ = "students"
    __table_args__ = school_table_args(
        "students",
        UniqueConstraint("school_id", "school_record_id", name="uq_students_school_record"),
    )

    display_name: Mapped[str] = mapped_column(String(255), nullable=False)
    school_record_id: Mapped[str] = mapped_column(String(128), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class Enrolment(SchoolOwnedMixin, Base):
    __tablename__ = "enrolments"
    __table_args__ = school_table_args(
        "enrolments",
        ForeignKeyConstraint(
            ["school_id", "student_id"],
            ["students.school_id", "students.id"],
            name="fk_enrolments_student",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "class_id"],
            ["classes.school_id", "classes.id"],
            name="fk_enrolments_class",
            ondelete="CASCADE",
        ),
        Index(
            "ix_enrolments_active_roll",
            "school_id",
            "class_id",
            "term",
            "roll_number",
            unique=True,
            postgresql_where=text("status = 'ACTIVE'"),
            sqlite_where=text("status = 'ACTIVE'"),
        ),
        Index(
            "ix_enrolments_active_student",
            "school_id",
            "class_id",
            "term",
            "student_id",
            unique=True,
            postgresql_where=text("status = 'ACTIVE'"),
            sqlite_where=text("status = 'ACTIVE'"),
        ),
    )

    student_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    class_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    term: Mapped[str] = mapped_column(String(64), nullable=False)
    roll_number: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="ACTIVE")
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class Consent(SchoolOwnedMixin, Base):
    __tablename__ = "consents"
    __table_args__ = school_table_args(
        "consents",
        ForeignKeyConstraint(
            ["school_id", "student_id"],
            ["students.school_id", "students.id"],
            name="fk_consents_student",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "recorded_by_teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_consents_recorded_by",
            ondelete="RESTRICT",
        ),
    )

    student_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    purpose: Mapped[ConsentPurpose] = mapped_column(_enum(ConsentPurpose), nullable=False)
    policy_revision: Mapped[str] = mapped_column(String(64), nullable=False, default="2026.1")
    recorded_by_teacher_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    evidence_ref: Mapped[str | None] = mapped_column(String(255), nullable=True)
    granted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    withdrawn_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


# ---------------------------------------------------------------------------
# 2. Media & Verification (1 table)
# ---------------------------------------------------------------------------


class MediaBlob(SchoolOwnedMixin, Base):
    """Postgres staging and private Kaggle object index. Keys never leave the database."""
    __tablename__ = "media_blobs"
    object_key: Mapped[str] = mapped_column(String(512), unique=True)
    encryption_key: Mapped[bytes] = mapped_column(LargeBinary)
    ciphertext: Mapped[bytes | None] = mapped_column(LargeBinary)
    dataset: Mapped[str | None] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class MediaObject(SchoolOwnedMixin, Base):
    __tablename__ = "media_objects"
    __table_args__ = school_table_args(
        "media_objects",
        ForeignKeyConstraint(
            ["school_id", "owner_teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_media_owner_teacher",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["school_id", "canonical_media_id"],
            ["media_objects.school_id", "media_objects.id"],
            name="fk_media_canonical_self",
            ondelete="SET NULL",
        ),
        ForeignKeyConstraint(
            ["school_id", "parent_media_id"],
            ["media_objects.school_id", "media_objects.id"],
            name="fk_media_parent_self",
            ondelete="SET NULL",
        ),
        Index(
            "ix_media_dedup_lookup",
            "school_id",
            "owner_teacher_id",
            "purpose",
            "verified_sha256",
        ),
    )

    owner_teacher_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    purpose: Mapped[MediaPurpose] = mapped_column(_enum(MediaPurpose), nullable=False)
    bucket: Mapped[str] = mapped_column(String(128), nullable=False, default="local")
    staging_key: Mapped[str] = mapped_column(String(512), nullable=False)
    final_key: Mapped[str | None] = mapped_column(String(512), nullable=True, unique=True)
    canonical_media_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    claimed_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    verified_size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    mime_type: Mapped[str] = mapped_column(String(128), nullable=False)
    verified_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    width_px: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height_px: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    lifecycle_state: Mapped[MediaLifecycleState] = mapped_column(
        _enum(MediaLifecycleState),
        nullable=False,
        default=MediaLifecycleState.PENDING_PUT,
    )
    rejection_code: Mapped[str | None] = mapped_column(String(128), nullable=True)
    parent_media_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    retention_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    purged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


# ---------------------------------------------------------------------------
# 3. Question Banks, Questions, Keys & Exams (10 tables)
# ---------------------------------------------------------------------------


class QuestionBank(SchoolOwnedMixin, Base):
    __tablename__ = "question_banks"
    __table_args__ = school_table_args(
        "question_banks",
        ForeignKeyConstraint(
            ["school_id", "owner_teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_qbanks_owner",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["school_id", "subject_id"],
            ["subjects.school_id", "subjects.id"],
            name="fk_qbanks_subject",
            ondelete="RESTRICT",
        ),
    )

    owner_teacher_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    subject_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="UPLOADED")
    analysis_summary_json: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    is_saved: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )


class BankFile(SchoolOwnedMixin, Base):
    __tablename__ = "bank_files"
    __table_args__ = school_table_args(
        "bank_files",
        ForeignKeyConstraint(
            ["school_id", "question_bank_id"],
            ["question_banks.school_id", "question_banks.id"],
            name="fk_bank_files_bank",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "media_id"],
            ["media_objects.school_id", "media_objects.id"],
            name="fk_bank_files_media",
            ondelete="RESTRICT",
        ),
    )

    question_bank_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    media_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    file_order: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    extraction_status: Mapped[str] = mapped_column(String(32), nullable=False, default="PENDING")
    page_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    warnings_json: Mapped[list[Any] | None] = mapped_column(JSONType, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class Question(SchoolOwnedMixin, Base):
    __tablename__ = "questions"
    __table_args__ = school_table_args(
        "questions",
        ForeignKeyConstraint(
            ["school_id", "owner_teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_questions_owner",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["school_id", "question_bank_id"],
            ["question_banks.school_id", "question_banks.id"],
            name="fk_questions_qbank",
            ondelete="SET NULL",
        ),
    )

    owner_teacher_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    question_bank_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    # Circular back-pointer: indexed UUID without DB-level FK
    current_version_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), nullable=True, index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class QuestionVersion(SchoolOwnedMixin, Base):
    __tablename__ = "question_versions"
    __table_args__ = school_table_args(
        "question_versions",
        ForeignKeyConstraint(
            ["school_id", "question_id"],
            ["questions.school_id", "questions.id"],
            name="fk_qversions_question",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "media_id"],
            ["media_objects.school_id", "media_objects.id"],
            name="fk_qversions_media",
            ondelete="SET NULL",
        ),
        ForeignKeyConstraint(
            ["school_id", "created_by_teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_qversions_created_by",
            ondelete="RESTRICT",
        ),
        UniqueConstraint("question_id", "version_num", name="uq_question_versions_num"),
    )

    question_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    version_num: Mapped[int] = mapped_column(Integer, nullable=False)
    label: Mapped[str] = mapped_column(String(64), nullable=False)
    prompt_text: Mapped[str] = mapped_column(Text, nullable=False)
    question_type: Mapped[str] = mapped_column(String(64), nullable=False, default="SHORT_ANSWER")
    topic: Mapped[str | None] = mapped_column(String(128), nullable=True)
    difficulty: Mapped[str | None] = mapped_column(String(64), nullable=True)
    bloom_level: Mapped[str | None] = mapped_column(String(64), nullable=True)
    max_marks: Mapped[Decimal] = mapped_column(Numeric(7, 2), nullable=False)
    mark_step: Mapped[Decimal] = mapped_column(
        Numeric(7, 2), nullable=False, default=Decimal("0.50")
    )
    media_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    source_page_ref: Mapped[str | None] = mapped_column(String(128), nullable=True)
    source_bbox_json: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="DRAFT")
    is_bank_approved: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_by_teacher_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class AnswerKey(SchoolOwnedMixin, Base):
    __tablename__ = "answer_keys"
    __table_args__ = school_table_args(
        "answer_keys",
        ForeignKeyConstraint(
            ["school_id", "question_version_id"],
            ["question_versions.school_id", "question_versions.id"],
            name="fk_answer_keys_qversion",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "supporting_media_id"],
            ["media_objects.school_id", "media_objects.id"],
            name="fk_answer_keys_media",
            ondelete="SET NULL",
        ),
        ForeignKeyConstraint(
            ["school_id", "approved_by_teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_answer_keys_approved_by",
            ondelete="SET NULL",
        ),
        ForeignKeyConstraint(
            ["school_id", "created_by_teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_answer_keys_created_by",
            ondelete="RESTRICT",
        ),
        UniqueConstraint("question_version_id", "key_version", name="uq_answer_keys_ver"),
    )

    question_version_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    key_version: Mapped[int] = mapped_column(Integer, nullable=False)
    source: Mapped[AnswerKeySource] = mapped_column(
        _enum(AnswerKeySource), nullable=False, default=AnswerKeySource.TEACHER_TYPED
    )
    reference_text: Mapped[str] = mapped_column(Text, nullable=False)
    supporting_media_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    criteria_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONType, nullable=False)
    is_approved: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    approved_by_teacher_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_by_teacher_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class Exam(SchoolOwnedMixin, Base):
    __tablename__ = "exams"
    __table_args__ = school_table_args(
        "exams",
        ForeignKeyConstraint(
            ["school_id", "class_id"],
            ["classes.school_id", "classes.id"],
            name="fk_exams_class",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["school_id", "subject_id"],
            ["subjects.school_id", "subjects.id"],
            name="fk_exams_subject",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["school_id", "created_by_teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_exams_created_by",
            ondelete="RESTRICT",
        ),
    )

    class_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    subject_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    created_by_teacher_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    exam_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    capture_mode: Mapped[CaptureMode] = mapped_column(
        _enum(CaptureMode), nullable=False, default=CaptureMode.TEMPLATE_FIRST
    )
    total_marks: Mapped[Decimal] = mapped_column(Numeric(7, 2), nullable=False)
    state: Mapped[ExamState] = mapped_column(
        _enum(ExamState), nullable=False, default=ExamState.DRAFT
    )
    # Circular back-pointers: indexed UUIDs without DB-level FKs
    current_version_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), nullable=True, index=True
    )
    latest_release_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), nullable=True, index=True
    )
    etag: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )


class ExamVersion(SchoolOwnedMixin, Base):
    __tablename__ = "exam_versions"
    __table_args__ = school_table_args(
        "exam_versions",
        ForeignKeyConstraint(
            ["school_id", "exam_id"],
            ["exams.school_id", "exams.id"],
            name="fk_exam_versions_exam",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "student_pdf_media_id"],
            ["media_objects.school_id", "media_objects.id"],
            name="fk_exam_versions_student_pdf",
            ondelete="SET NULL",
        ),
        ForeignKeyConstraint(
            ["school_id", "teacher_key_pdf_media_id"],
            ["media_objects.school_id", "media_objects.id"],
            name="fk_exam_versions_teacher_pdf",
            ondelete="SET NULL",
        ),
        ForeignKeyConstraint(
            ["school_id", "published_by_teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_exam_versions_published_by",
            ondelete="SET NULL",
        ),
        UniqueConstraint("exam_id", "paper_revision", name="uq_exam_versions_rev"),
    )

    exam_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    paper_revision: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    template_version: Mapped[str] = mapped_column(String(64), nullable=False, default="v1")
    capture_mode: Mapped[CaptureMode] = mapped_column(_enum(CaptureMode), nullable=False)
    total_marks: Mapped[Decimal] = mapped_column(Numeric(7, 2), nullable=False)
    student_pdf_media_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    teacher_key_pdf_media_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    template_layout_json: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    published_by_teacher_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class ChoiceGroup(SchoolOwnedMixin, Base):
    __tablename__ = "choice_groups"
    __table_args__ = school_table_args(
        "choice_groups",
        ForeignKeyConstraint(
            ["school_id", "exam_version_id"],
            ["exam_versions.school_id", "exam_versions.id"],
            name="fk_choice_groups_exam_ver",
            ondelete="CASCADE",
        ),
        UniqueConstraint("exam_version_id", "group_code", name="uq_choice_groups_code"),
    )

    exam_version_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    group_code: Mapped[str] = mapped_column(String(64), nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    required_count: Mapped[int] = mapped_column(Integer, nullable=False)
    total_options: Mapped[int] = mapped_column(Integer, nullable=False)
    selection_policy: Mapped[str] = mapped_column(String(32), nullable=False, default="BEST_K")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class ExamQuestion(SchoolOwnedMixin, Base):
    __tablename__ = "exam_questions"
    __table_args__ = school_table_args(
        "exam_questions",
        ForeignKeyConstraint(
            ["school_id", "exam_version_id"],
            ["exam_versions.school_id", "exam_versions.id"],
            name="fk_exam_questions_exam_ver",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "source_question_id"],
            ["questions.school_id", "questions.id"],
            name="fk_exam_questions_src_q",
            ondelete="SET NULL",
        ),
        ForeignKeyConstraint(
            ["school_id", "source_question_version_id"],
            ["question_versions.school_id", "question_versions.id"],
            name="fk_exam_questions_src_qv",
            ondelete="SET NULL",
        ),
        ForeignKeyConstraint(
            ["school_id", "pinned_answer_key_id"],
            ["answer_keys.school_id", "answer_keys.id"],
            name="fk_exam_questions_pinned_key",
            ondelete="SET NULL",
        ),
        ForeignKeyConstraint(
            ["school_id", "choice_group_id"],
            ["choice_groups.school_id", "choice_groups.id"],
            name="fk_exam_questions_choice_group",
            ondelete="SET NULL",
        ),
        ForeignKeyConstraint(
            ["school_id", "diagram_media_id"],
            ["media_objects.school_id", "media_objects.id"],
            name="fk_exam_questions_diagram",
            ondelete="SET NULL",
        ),
        UniqueConstraint("exam_version_id", "label", name="uq_exam_questions_label"),
    )

    exam_version_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    source_question_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    source_question_version_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    pinned_answer_key_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    choice_group_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    display_order: Mapped[int] = mapped_column(Integer, nullable=False)
    label: Mapped[str] = mapped_column(String(64), nullable=False)
    subpart: Mapped[str | None] = mapped_column(String(64), nullable=True)
    prompt_text: Mapped[str] = mapped_column(Text, nullable=False)
    diagram_media_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    max_marks: Mapped[Decimal] = mapped_column(Numeric(7, 2), nullable=False)
    mark_step: Mapped[Decimal] = mapped_column(
        Numeric(7, 2), nullable=False, default=Decimal("0.50")
    )
    criteria_json: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONType, nullable=True)
    is_required: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class ExamRoster(SchoolOwnedMixin, Base):
    __tablename__ = "exam_roster"
    __table_args__ = school_table_args(
        "exam_roster",
        ForeignKeyConstraint(
            ["school_id", "exam_version_id"],
            ["exam_versions.school_id", "exam_versions.id"],
            name="fk_exam_roster_exam_ver",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "enrolment_id"],
            ["enrolments.school_id", "enrolments.id"],
            name="fk_exam_roster_enrolment",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["school_id", "student_id"],
            ["students.school_id", "students.id"],
            name="fk_exam_roster_student",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["school_id", "updated_by_teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_exam_roster_updated_by",
            ondelete="SET NULL",
        ),
        ForeignKeyConstraint(
            ["school_id", "predecessor_roster_id"],
            ["exam_roster.school_id", "exam_roster.id"],
            name="fk_exam_roster_predecessor",
            ondelete="SET NULL",
        ),
        UniqueConstraint("exam_version_id", "enrolment_id", name="uq_exam_roster_enrol"),
    )

    exam_version_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    enrolment_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    student_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    roll_number: Mapped[str] = mapped_column(String(64), nullable=False)
    attendance_status: Mapped[AttendanceStatus] = mapped_column(
        _enum(AttendanceStatus), nullable=False, default=AttendanceStatus.PRESENT
    )
    exclusion_reason: Mapped[str | None] = mapped_column(String(512), nullable=True)
    updated_by_teacher_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    predecessor_roster_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )


# ---------------------------------------------------------------------------
# 4. Submissions, Spans, Revisions, Grading & Releases (10 tables)
# ---------------------------------------------------------------------------


class Submission(SchoolOwnedMixin, Base):
    __tablename__ = "submissions"
    __table_args__ = school_table_args(
        "submissions",
        ForeignKeyConstraint(
            ["school_id", "exam_id"],
            ["exams.school_id", "exams.id"],
            name="fk_submissions_exam",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "exam_version_id"],
            ["exam_versions.school_id", "exam_versions.id"],
            name="fk_submissions_exam_ver",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "exam_roster_id"],
            ["exam_roster.school_id", "exam_roster.id"],
            name="fk_submissions_roster",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["school_id", "uploaded_by_teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_submissions_uploaded_by",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["school_id", "approved_by_teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_submissions_approved_by",
            ondelete="SET NULL",
        ),
        ForeignKeyConstraint(
            ["school_id", "reopened_by_teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_submissions_reopened_by",
            ondelete="SET NULL",
        ),
        UniqueConstraint(
            "exam_version_id",
            "exam_roster_id",
            "attempt_number",
            "revision",
            name="uq_submissions_attempt_rev",
        ),
        Index("ix_submissions_exam_state", "exam_id", "state"),
    )

    exam_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    exam_version_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    exam_roster_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    attempt_number: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    revision: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    state: Mapped[SubmissionState] = mapped_column(
        _enum(SubmissionState), nullable=False, default=SubmissionState.UPLOADED
    )
    capture_mode: Mapped[CaptureMode] = mapped_column(_enum(CaptureMode), nullable=False)
    uploaded_by_teacher_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    total_awarded_marks: Mapped[Decimal | None] = mapped_column(Numeric(7, 2), nullable=True)
    approved_by_teacher_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    reopen_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    reopened_by_teacher_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    etag: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )


class SubmissionPage(SchoolOwnedMixin, Base):
    __tablename__ = "submission_pages"
    __table_args__ = school_table_args(
        "submission_pages",
        ForeignKeyConstraint(
            ["school_id", "submission_id"],
            ["submissions.school_id", "submissions.id"],
            name="fk_sub_pages_submission",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "raw_media_id"],
            ["media_objects.school_id", "media_objects.id"],
            name="fk_sub_pages_raw_media",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["school_id", "clean_media_id"],
            ["media_objects.school_id", "media_objects.id"],
            name="fk_sub_pages_clean_media",
            ondelete="SET NULL",
        ),
        Index(
            "ix_sub_pages_active_page",
            "submission_id",
            "page_number",
            unique=True,
            postgresql_where=text("is_active IS TRUE"),
            sqlite_where=text("is_active = 1"),
        ),
    )

    submission_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    page_revision: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    raw_media_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    clean_media_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    template_alignment_json: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    capture_quality_json: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class Answer(SchoolOwnedMixin, Base):
    __tablename__ = "answers"
    __table_args__ = school_table_args(
        "answers",
        ForeignKeyConstraint(
            ["school_id", "submission_id"],
            ["submissions.school_id", "submissions.id"],
            name="fk_answers_submission",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "exam_question_id"],
            ["exam_questions.school_id", "exam_questions.id"],
            name="fk_answers_exam_question",
            ondelete="RESTRICT",
        ),
        UniqueConstraint("submission_id", "exam_question_id", name="uq_answers_sub_eq"),
    )

    submission_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    exam_question_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    current_revision_num: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    mapping_status: Mapped[MappingStatus] = mapped_column(
        _enum(MappingStatus), nullable=False, default=MappingStatus.POTENTIALLY_BLANK
    )
    # Circular back-pointers: indexed UUIDs without DB-level FKs
    current_draft_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), nullable=True, index=True
    )
    current_decision_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), nullable=True, index=True
    )
    etag: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )


class OcrRun(SchoolOwnedMixin, Base):
    __tablename__ = "ocr_runs"
    __table_args__ = school_table_args(
        "ocr_runs",
        ForeignKeyConstraint(
            ["school_id", "submission_page_id"],
            ["submission_pages.school_id", "submission_pages.id"],
            name="fk_ocr_runs_page",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "answer_id"],
            ["answers.school_id", "answers.id"],
            name="fk_ocr_runs_answer",
            ondelete="SET NULL",
        ),
    )

    submission_page_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    answer_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    crop_digest: Mapped[str] = mapped_column(String(128), nullable=False)
    engine: Mapped[str] = mapped_column(String(64), nullable=False)
    model_revision: Mapped[str] = mapped_column(String(128), nullable=False)
    adapter_revision: Mapped[str | None] = mapped_column(String(128), nullable=True)
    preprocessing_version: Mapped[str] = mapped_column(String(64), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(64), nullable=False)
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    warnings_json: Mapped[list[Any] | None] = mapped_column(JSONType, nullable=True)
    duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class AnswerSpan(SchoolOwnedMixin, Base):
    __tablename__ = "answer_spans"
    __table_args__ = school_table_args(
        "answer_spans",
        ForeignKeyConstraint(
            ["school_id", "answer_id"],
            ["answers.school_id", "answers.id"],
            name="fk_answer_spans_answer",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "submission_id"],
            ["submissions.school_id", "submissions.id"],
            name="fk_answer_spans_submission",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "page_id"],
            ["submission_pages.school_id", "submission_pages.id"],
            name="fk_answer_spans_page",
            ondelete="CASCADE",
        ),
    )

    answer_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    submission_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    page_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    page_revision: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    span_order: Mapped[int] = mapped_column(Integer, nullable=False)
    norm_bbox_json: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False)
    source: Mapped[SpanSource] = mapped_column(_enum(SpanSource), nullable=False)
    is_confirmed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class AnswerRevision(SchoolOwnedMixin, Base):
    __tablename__ = "answer_revisions"
    __table_args__ = school_table_args(
        "answer_revisions",
        ForeignKeyConstraint(
            ["school_id", "answer_id"],
            ["answers.school_id", "answers.id"],
            name="fk_answer_revs_answer",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "linked_ocr_run_id"],
            ["ocr_runs.school_id", "ocr_runs.id"],
            name="fk_answer_revs_ocr_run",
            ondelete="SET NULL",
        ),
        ForeignKeyConstraint(
            ["school_id", "editor_teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_answer_revs_editor",
            ondelete="SET NULL",
        ),
        UniqueConstraint("answer_id", "revision_num", name="uq_answer_revisions_num"),
    )

    answer_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    revision_num: Mapped[int] = mapped_column(Integer, nullable=False)
    linked_ocr_run_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    transcript_text: Mapped[str] = mapped_column(Text, nullable=False)
    editor_teacher_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    edit_reason: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class GradeDraft(SchoolOwnedMixin, Base):
    __tablename__ = "grade_drafts"
    __table_args__ = school_table_args(
        "grade_drafts",
        ForeignKeyConstraint(
            ["school_id", "answer_id"],
            ["answers.school_id", "answers.id"],
            name="fk_grade_drafts_answer",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "answer_revision_id"],
            ["answer_revisions.school_id", "answer_revisions.id"],
            name="fk_grade_drafts_answer_rev",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "answer_key_id"],
            ["answer_keys.school_id", "answer_keys.id"],
            name="fk_grade_drafts_key",
            ondelete="RESTRICT",
        ),
    )

    answer_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    answer_revision_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    answer_key_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    model_id: Mapped[str] = mapped_column(String(128), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(64), nullable=False)
    criteria_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONType, nullable=False)
    raw_total: Mapped[Decimal] = mapped_column(Numeric(7, 2), nullable=False)
    ai_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    warnings_json: Mapped[list[Any] | None] = mapped_column(JSONType, nullable=True)
    validation_status: Mapped[ValidationStatus] = mapped_column(
        _enum(ValidationStatus), nullable=False
    )
    rejection_reasons_json: Mapped[list[Any] | None] = mapped_column(JSONType, nullable=True)
    is_stale: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class GradeDecision(SchoolOwnedMixin, Base):
    __tablename__ = "grade_decisions"
    __table_args__ = school_table_args(
        "grade_decisions",
        ForeignKeyConstraint(
            ["school_id", "answer_id"],
            ["answers.school_id", "answers.id"],
            name="fk_grade_decisions_answer",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "answer_revision_id"],
            ["answer_revisions.school_id", "answer_revisions.id"],
            name="fk_grade_decisions_answer_rev",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "optional_draft_id"],
            ["grade_drafts.school_id", "grade_drafts.id"],
            name="fk_grade_decisions_draft",
            ondelete="SET NULL",
        ),
        ForeignKeyConstraint(
            ["school_id", "reviewer_teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_grade_decisions_reviewer",
            ondelete="RESTRICT",
        ),
        Index(
            "ix_grade_decisions_current",
            "answer_id",
            unique=True,
            postgresql_where=text("is_current IS TRUE"),
            sqlite_where=text("is_current = 1"),
        ),
    )

    answer_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    answer_revision_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    optional_draft_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    is_counted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    criterion_marks_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONType, nullable=False)
    total_marks: Mapped[Decimal] = mapped_column(Numeric(7, 2), nullable=False)
    override_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewer_teacher_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    decided_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    is_current: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class ResultRelease(SchoolOwnedMixin, Base):
    __tablename__ = "result_releases"
    __table_args__ = school_table_args(
        "result_releases",
        ForeignKeyConstraint(
            ["school_id", "exam_id"],
            ["exams.school_id", "exams.id"],
            name="fk_result_releases_exam",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "exam_version_id"],
            ["exam_versions.school_id", "exam_versions.id"],
            name="fk_result_releases_exam_ver",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["school_id", "superseded_release_id"],
            ["result_releases.school_id", "result_releases.id"],
            name="fk_result_releases_superseded",
            ondelete="SET NULL",
        ),
        ForeignKeyConstraint(
            ["school_id", "released_by_teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_result_releases_released_by",
            ondelete="RESTRICT",
        ),
        UniqueConstraint("exam_id", "release_revision", name="uq_result_releases_rev"),
    )

    exam_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    exam_version_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    release_revision: Mapped[int] = mapped_column(Integer, nullable=False)
    superseded_release_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    released_by_teacher_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    reopen_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    released_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class ReleaseItem(SchoolOwnedMixin, Base):
    __tablename__ = "release_items"
    __table_args__ = school_table_args(
        "release_items",
        ForeignKeyConstraint(
            ["school_id", "result_release_id"],
            ["result_releases.school_id", "result_releases.id"],
            name="fk_release_items_release",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "exam_roster_id"],
            ["exam_roster.school_id", "exam_roster.id"],
            name="fk_release_items_roster",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["school_id", "submission_id"],
            ["submissions.school_id", "submissions.id"],
            name="fk_release_items_submission",
            ondelete="SET NULL",
        ),
    )

    result_release_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    exam_roster_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    submission_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    roll_number: Mapped[str] = mapped_column(String(64), nullable=False)
    attendance_status: Mapped[AttendanceStatus] = mapped_column(
        _enum(AttendanceStatus), nullable=False
    )
    per_question_marks_json: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False)
    total_marks: Mapped[Decimal | None] = mapped_column(Numeric(7, 2), nullable=True)
    max_marks: Mapped[Decimal] = mapped_column(Numeric(7, 2), nullable=False)
    decision_ids_json: Mapped[list[str]] = mapped_column(JSONType, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


# ---------------------------------------------------------------------------
# 5. Async Jobs, Workers, Audit & Idempotency (4 tables)
# ---------------------------------------------------------------------------


class Worker(SchoolOwnedMixin, Base):
    __tablename__ = "workers"
    __table_args__ = school_table_args("workers")

    name: Mapped[str] = mapped_column(String(128), nullable=False)
    token_hash: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    allowed_skills_json: Mapped[list[str]] = mapped_column(JSONType, nullable=False, default=list)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    last_heartbeat_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    run_exam_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    run_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    run_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    run_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    run_digest: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True, unique=True)
    last_model_revision: Mapped[str | None] = mapped_column(String(128), nullable=True)
    last_adapter_revision: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class AIJob(SchoolOwnedMixin, Base):
    __tablename__ = "ai_jobs"
    __table_args__ = school_table_args(
        "ai_jobs",
        ForeignKeyConstraint(
            ["school_id", "worker_id"],
            ["workers.school_id", "workers.id"],
            name="fk_ai_jobs_worker",
            ondelete="SET NULL",
        ),
        Index(
            "ix_ai_jobs_claim_scan",
            "status",
            "priority",
            "available_at",
            "created_at",
        ),
        Index("ix_ai_jobs_lease_expiry", "status", "lease_until"),
    )

    kind: Mapped[TaskKind] = mapped_column(_enum(TaskKind), nullable=False)
    target_queue: Mapped[TargetQueue] = mapped_column(_enum(TargetQueue), nullable=False)
    priority: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[JobStatus] = mapped_column(
        _enum(JobStatus), nullable=False, default=JobStatus.QUEUED
    )
    available_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    worker_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    lease_token: Mapped[str | None] = mapped_column(String(128), nullable=True)
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    idempotency_key: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    target_entity_type: Mapped[str] = mapped_column(String(64), nullable=False)
    target_entity_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    target_revision: Mapped[int | None] = mapped_column(Integer, nullable=True)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    receipt_json: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(128), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AuditLog(SchoolOwnedMixin, Base):
    __tablename__ = "audit_log"
    __table_args__ = school_table_args(
        "audit_log",
        Index("ix_audit_log_school_created", "school_id", "created_at"),
    )

    actor_type: Mapped[str] = mapped_column(String(32), nullable=False)
    actor_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    action: Mapped[str] = mapped_column(String(128), nullable=False)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    revision: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    request_id: Mapped[str] = mapped_column(String(128), nullable=False)
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class RequestKey(SchoolOwnedMixin, Base):
    __tablename__ = "request_keys"
    __table_args__ = school_table_args(
        "request_keys",
        UniqueConstraint(
            "school_id",
            "caller_id",
            "route",
            "idempotency_key",
            name="uq_request_keys_lookup",
        ),
    )

    caller_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    route: Mapped[str] = mapped_column(String(255), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(255), nullable=False)
    request_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    status_code: Mapped[int] = mapped_column(Integer, nullable=False)
    response_json: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


# ---------------------------------------------------------------------------
# 6. Handwriting Profiles & Research Exports (5 tables)
# ---------------------------------------------------------------------------


class CaptureSheet(SchoolOwnedMixin, Base):
    __tablename__ = "capture_sheets"
    __table_args__ = school_table_args(
        "capture_sheets",
        ForeignKeyConstraint(
            ["school_id", "student_id"],
            ["students.school_id", "students.id"],
            name="fk_capture_sheets_student",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "source_media_id"],
            ["media_objects.school_id", "media_objects.id"],
            name="fk_capture_sheets_media",
            ondelete="SET NULL",
        ),
        ForeignKeyConstraint(
            ["school_id", "created_by_teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_capture_sheets_created_by",
            ondelete="RESTRICT",
        ),
    )

    student_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    template_version: Mapped[str] = mapped_column(String(64), nullable=False, default="grid-v1")
    sheet_code: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    source_media_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="GENERATED")
    alignment_json: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    created_by_teacher_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class CharacterSample(SchoolOwnedMixin, Base):
    __tablename__ = "character_samples"
    __table_args__ = school_table_args(
        "character_samples",
        ForeignKeyConstraint(
            ["school_id", "capture_sheet_id"],
            ["capture_sheets.school_id", "capture_sheets.id"],
            name="fk_char_samples_sheet",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "student_id"],
            ["students.school_id", "students.id"],
            name="fk_char_samples_student",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "crop_media_id"],
            ["media_objects.school_id", "media_objects.id"],
            name="fk_char_samples_media",
            ondelete="SET NULL",
        ),
        ForeignKeyConstraint(
            ["school_id", "reviewer_teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_char_samples_reviewer",
            ondelete="SET NULL",
        ),
        UniqueConstraint(
            "capture_sheet_id",
            "char_label",
            "sample_index",
            name="uq_char_samples_sheet_label_idx",
        ),
    )

    capture_sheet_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    student_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    char_label: Mapped[str] = mapped_column(String(16), nullable=False)
    char_category: Mapped[str] = mapped_column(String(16), nullable=False)
    sample_index: Mapped[int] = mapped_column(Integer, nullable=False)
    crop_media_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    bbox_json: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    quality_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    ink_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)
    sharpness: Mapped[float | None] = mapped_column(Float, nullable=True)
    flags_json: Mapped[list[str] | None] = mapped_column(JSONType, nullable=True)
    is_accepted: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    reviewer_teacher_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    rejection_reason: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class WritingSample(SchoolOwnedMixin, Base):
    __tablename__ = "writing_samples"
    __table_args__ = school_table_args(
        "writing_samples",
        ForeignKeyConstraint(
            ["school_id", "student_id"],
            ["students.school_id", "students.id"],
            name="fk_writing_samples_student",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["school_id", "source_media_id"],
            ["media_objects.school_id", "media_objects.id"],
            name="fk_writing_samples_media",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["school_id", "verified_by_teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_writing_samples_verified_by",
            ondelete="SET NULL",
        ),
    )

    student_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    prompt_text: Mapped[str] = mapped_column(Text, nullable=False)
    source_media_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    ocr_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    verified_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    word_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    line_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cer: Mapped[float | None] = mapped_column(Float, nullable=True)
    confusion_pairs_json: Mapped[list[Any] | None] = mapped_column(JSONType, nullable=True)
    is_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    verified_by_teacher_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class HandwritingProfile(SchoolOwnedMixin, Base):
    __tablename__ = "handwriting_profiles"
    __table_args__ = school_table_args(
        "handwriting_profiles",
        ForeignKeyConstraint(
            ["school_id", "student_id"],
            ["students.school_id", "students.id"],
            name="fk_hw_profiles_student",
            ondelete="CASCADE",
        ),
        UniqueConstraint("school_id", "student_id", name="uq_hw_profiles_school_student"),
    )

    student_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    label_coverage_json: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    common_confusions_json: Mapped[list[Any] | None] = mapped_column(JSONType, nullable=True)
    writing_style_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    mean_ocr_cer: Mapped[float | None] = mapped_column(Float, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )


class ResearchExport(SchoolOwnedMixin, Base):
    __tablename__ = "research_exports"
    __table_args__ = school_table_args(
        "research_exports",
        ForeignKeyConstraint(
            ["school_id", "requested_by_teacher_id"],
            ["teachers.school_id", "teachers.id"],
            name="fk_research_exports_teacher",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["school_id", "export_media_id"],
            ["media_objects.school_id", "media_objects.id"],
            name="fk_research_exports_media",
            ondelete="SET NULL",
        ),
    )

    requested_by_teacher_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    dataset_version: Mapped[str] = mapped_column(String(64), nullable=False)
    purpose: Mapped[str] = mapped_column(String(64), nullable=False)
    filter_json: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    export_media_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    record_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    writer_splits_json: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    consent_lineage_json: Mapped[list[Any] | None] = mapped_column(JSONType, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
