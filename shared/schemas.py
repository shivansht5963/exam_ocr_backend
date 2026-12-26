"""Versioned Pydantic v2 contracts shared across backend, worker, and evaluation tools."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from enum import Enum
from typing import Annotated, Any
from uuid import UUID

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    model_validator,
)

SCHEMA_CONTRACT_VERSION = "1.0.0"

FORBIDDEN_LIVE_GRADING_FIELDS: frozenset[str] = frozenset(
    {
        "ground_truth",
        "human_awarded_marks",
        "true_transcript",
        "student_name",
    }
)


def assert_no_forbidden_grading_fields(
    obj: Any,
    _visited: set[int] | None = None,
) -> None:
    """Recursively reject forbidden evaluation ground-truth or PII keys in live payloads."""
    if obj is None or isinstance(obj, (str, bytes, int, float, bool, Decimal, UUID, datetime)):
        return
    if _visited is None:
        _visited = set()
    obj_id = id(obj)
    if obj_id in _visited:
        return
    _visited.add(obj_id)

    if isinstance(obj, BaseModel):
        for field_name in type(obj).model_fields:
            if str(field_name).strip().lower() in FORBIDDEN_LIVE_GRADING_FIELDS:
                raise ValueError(
                    f"Forbidden evaluation/PII field in live grading payload: {field_name}"
                )
            assert_no_forbidden_grading_fields(getattr(obj, field_name), _visited)
        extras = getattr(obj, "model_extra", None)
        if isinstance(extras, dict):
            assert_no_forbidden_grading_fields(extras, _visited)
        return

    if isinstance(obj, Mapping):
        for key, value in obj.items():
            key_norm = str(key).strip().lower()
            if key_norm in FORBIDDEN_LIVE_GRADING_FIELDS:
                raise ValueError(
                    f"Forbidden evaluation/PII field in live grading payload: {key}"
                )
            assert_no_forbidden_grading_fields(value, _visited)
        return

    if isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            assert_no_forbidden_grading_fields(item, _visited)


def parse_decimal_mark(value: Any) -> Decimal:
    """Parse a mark value into a quantized Decimal(0.01), rejecting bool/NaN/Inf."""
    if isinstance(value, bool):
        raise ValueError("Boolean values are not allowed for DecimalMark.")
    if isinstance(value, Decimal):
        d = value
    elif isinstance(value, int):
        d = Decimal(value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite float is not allowed for DecimalMark.")
        d = Decimal(str(value))
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError("Empty string is not allowed for DecimalMark.")
        try:
            d = Decimal(stripped)
        except InvalidOperation as exc:
            raise ValueError(f"Invalid DecimalMark string: {value!r}") from exc
    else:
        raise ValueError(f"Unsupported type for DecimalMark: {type(value).__name__}")

    if not d.is_finite():
        raise ValueError("NaN or Infinity is not allowed for DecimalMark.")
    return d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def format_mark(value: Decimal) -> str:
    """Serialize Decimal mark canonically ('2.0', '0.5', or '1.25')."""
    q2 = value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    q1 = q2.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    if q2 == q1:
        return str(q1)
    return str(q2)


DecimalMark = Annotated[
    Decimal,
    BeforeValidator(parse_decimal_mark),
    PlainSerializer(format_mark, return_type=str, when_used="json"),
]


# ---------------------------------------------------------------------------
# Canonical Enums
# ---------------------------------------------------------------------------


class UserRole(str, Enum):
    SCHOOL_ADMIN = "SCHOOL_ADMIN"
    TEACHER = "TEACHER"


class ConsentPurpose(str, Enum):
    EXAM_MARKING = "EXAM_MARKING"
    HANDWRITING_PROFILE = "HANDWRITING_PROFILE"
    RESEARCH_EXPORT = "RESEARCH_EXPORT"


class MediaPurpose(str, Enum):
    SUBMISSION_PAGE = "SUBMISSION_PAGE"
    CLEANED_PAGE = "CLEANED_PAGE"
    QUESTION_MEDIA = "QUESTION_MEDIA"
    ANSWER_KEY_MEDIA = "ANSWER_KEY_MEDIA"
    QUESTION_BANK_FILE = "QUESTION_BANK_FILE"
    CAPTURE_SHEET = "CAPTURE_SHEET"
    CHARACTER_SAMPLE = "CHARACTER_SAMPLE"
    WRITING_SAMPLE = "WRITING_SAMPLE"
    EXPORT_BUNDLE = "EXPORT_BUNDLE"
    PDF_TEMPLATE = "PDF_TEMPLATE"


class MediaLifecycleState(str, Enum):
    PENDING_PUT = "PENDING_PUT"
    VERIFYING = "VERIFYING"
    READY = "READY"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"
    PURGED = "PURGED"


class ExamState(str, Enum):
    DRAFT = "DRAFT"
    PUBLISHED = "PUBLISHED"
    MARKING = "MARKING"
    CLOSED = "CLOSED"


class CaptureMode(str, Enum):
    TEMPLATE_FIRST = "TEMPLATE_FIRST"
    ORDINARY_PAPER = "ORDINARY_PAPER"


class AnswerKeySource(str, Enum):
    TEACHER_TYPED = "TEACHER_TYPED"
    TEACHER_UPLOAD = "TEACHER_UPLOAD"
    AI_DRAFT = "AI_DRAFT"


class AttendanceStatus(str, Enum):
    PRESENT = "PRESENT"
    ABSENT = "ABSENT"
    EXCLUDED = "EXCLUDED"


class SubmissionState(str, Enum):
    UPLOADED = "UPLOADED"
    PROCESSING = "PROCESSING"
    NEEDS_INPUT = "NEEDS_INPUT"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    APPROVED = "APPROVED"


class MappingStatus(str, Enum):
    MAPPED = "MAPPED"
    AMBIGUOUS = "AMBIGUOUS"
    POTENTIALLY_BLANK = "POTENTIALLY_BLANK"
    CONFIRMED_BLANK = "CONFIRMED_BLANK"


class SpanSource(str, Enum):
    TEMPLATE_BOX = "TEMPLATE_BOX"
    OCR_SUGGESTED = "OCR_SUGGESTED"
    TEACHER_MANUAL = "TEACHER_MANUAL"


class ValidationStatus(str, Enum):
    VALID = "VALID"
    REJECTED_FALLBACK = "REJECTED_FALLBACK"


class TaskKind(str, Enum):
    VERIFY_MEDIA = "VERIFY_MEDIA"
    EXTRACT_PDF_TEXT = "EXTRACT_PDF_TEXT"
    OCR_HANDWRITING = "OCR_HANDWRITING"
    OCR_PRINTED_SCAN = "OCR_PRINTED_SCAN"
    MAP_SUBMISSION_PAGES = "MAP_SUBMISSION_PAGES"
    ANALYZE_QUESTION_BANK = "ANALYZE_QUESTION_BANK"
    GENERATE_ANSWER_KEY = "GENERATE_ANSWER_KEY"
    GRADE_ANSWER = "GRADE_ANSWER"
    SLICE_CAPTURE_GRID = "SLICE_CAPTURE_GRID"
    OCR_WRITING_SAMPLE = "OCR_WRITING_SAMPLE"
    GENERATE_WRITING_PROFILE = "GENERATE_WRITING_PROFILE"


class TargetQueue(str, Enum):
    CPU_LOCAL = "CPU_LOCAL"
    KAGGLE_GPU = "KAGGLE_GPU"
    CLOUD_TEXT = "CLOUD_TEXT"


class JobStatus(str, Enum):
    QUEUED = "QUEUED"
    CLAIMED = "CLAIMED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


# ---------------------------------------------------------------------------
# Core Contracts
# ---------------------------------------------------------------------------


class ErrorEnvelope(BaseModel):
    error_code: str
    message: str
    request_id: str
    retryable: bool = False
    retry_after_seconds: int | None = None
    details: dict[str, Any] | None = None


class NormBBox(BaseModel):
    x: float
    y: float
    w: float
    h: float

    @model_validator(mode="after")
    def _validate_bounds(self) -> NormBBox:
        for name, val in (("x", self.x), ("y", self.y), ("w", self.w), ("h", self.h)):
            if not math.isfinite(val):
                raise ValueError(f"NormBBox.{name} must be finite")
        if not (0.0 <= self.x <= 1.0 and 0.0 <= self.y <= 1.0):
            raise ValueError("NormBBox.x and NormBBox.y must be in [0.0, 1.0]")
        if not (0.0 < self.w <= 1.0 and 0.0 < self.h <= 1.0):
            raise ValueError("NormBBox.w and NormBBox.h must be in (0.0, 1.0]")
        if self.x + self.w > 1.0001 or self.y + self.h > 1.0001:
            raise ValueError("NormBBox exceeds normalized page bounds [0.0, 1.0]")
        return self


class RubricCriterionDef(BaseModel):
    id: str = Field(min_length=1)
    description: str
    max_marks: DecimalMark
    allowed_scores: list[DecimalMark] | None = None
    alternatives: list[str] = Field(default_factory=list)


class LiveGradingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer_id: str
    text_revision: int
    key_version: int
    question_label: str
    question_text: str
    reference_answer: str
    max_marks: DecimalMark
    mark_step: DecimalMark = Decimal("0.50")
    transcript_text: str
    criteria: list[RubricCriterionDef]

    @model_validator(mode="before")
    @classmethod
    def _reject_forbidden_fields(cls, data: Any) -> Any:
        assert_no_forbidden_grading_fields(data)
        return data


class CriterionScoreItem(BaseModel):
    id: str
    marks: DecimalMark
    evidence: str = ""


class GradingSuggestionContract(BaseModel):
    answer_id: str
    text_revision: int
    key_version: int
    criteria: list[CriterionScoreItem]
    warnings: list[str] = Field(default_factory=list)
    ai_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    reasoning: str = ""

    @model_validator(mode="before")
    @classmethod
    def _reject_forbidden_fields(cls, data: Any) -> Any:
        assert_no_forbidden_grading_fields(data)
        return data


# ---------------------------------------------------------------------------
# Worker & Job Result Contracts
# ---------------------------------------------------------------------------


class WorkerClaimRequest(BaseModel):
    release_if_empty: bool = False
    worker_id: str
    skills: list[TaskKind]
    max_jobs: int = Field(default=1, ge=1, le=10)


class JobClaimPayload(BaseModel):
    job_id: UUID
    school_id: UUID
    kind: TaskKind
    target_queue: TargetQueue
    attempt: int
    lease_token: str
    lease_until: datetime
    input_revisions: dict[str, Any] = Field(default_factory=dict)
    payload: dict[str, Any] = Field(default_factory=dict)
    download_urls: dict[str, str] = Field(default_factory=dict)
    upload_urls: dict[str, str] = Field(default_factory=dict)


class WorkerHeartbeatRequest(BaseModel):
    worker_id: str
    lease_token: str


class WorkerHeartbeatResponse(BaseModel):
    job_id: UUID
    status: JobStatus
    lease_until: datetime


class WorkerUrlsRequest(BaseModel):
    worker_id: str
    lease_token: str
    media_ids: list[UUID] = Field(default_factory=list)
    upload_purposes: list[str] = Field(default_factory=list)


class WorkerUrlsResponse(BaseModel):
    download_urls: dict[str, str] = Field(default_factory=dict)
    upload_urls: dict[str, str] = Field(default_factory=dict)
    expires_at: datetime


class MediaVerifyResultPayload(BaseModel):
    media_id: UUID
    verified_size_bytes: int
    verified_sha256: str
    mime_type: str
    width_px: int | None = None
    height_px: int | None = None
    page_count: int | None = None
    final_key: str


class OcrResultPayload(BaseModel):
    page_id: UUID | None = None
    answer_id: UUID | None = None
    text_revision: int | None = None
    crop_digest: str
    engine: str
    model_revision: str
    adapter_revision: str | None = None
    preprocessing_version: str
    prompt_version: str
    raw_text: str
    warnings: list[str] = Field(default_factory=list)
    duration_ms: int
    cleaned_media_key: str | None = None
    retry_used: bool = False
    alternate_text: str | None = None


class PdfPageTextItem(BaseModel):
    page_num: int
    text: str
    char_count: int
    needs_ocr_fallback: bool


class PdfExtractResultPayload(BaseModel):
    source_media_id: UUID
    page_count: int
    pages: list[PdfPageTextItem]
    extracted_questions: list[dict[str, Any]] = Field(default_factory=list)


class PageAlignmentItem(BaseModel):
    page_id: UUID
    page_revision: int
    aligned: bool
    homography: list[list[float]] | None = None
    quality_warnings: list[str] = Field(default_factory=list)
    is_continuation_page: bool = False
    continuation_boxes: list[dict[str, Any]] = Field(default_factory=list)


class SuggestedSpanItem(BaseModel):
    page_id: UUID
    page_revision: int
    span_order: int
    norm_bbox: NormBBox
    source: SpanSource
    is_confirmed: bool


class SuggestedAnswerItem(BaseModel):
    question_label: str
    mapping_status: MappingStatus
    spans: list[SuggestedSpanItem] = Field(default_factory=list)


class MapPagesResultPayload(BaseModel):
    submission_id: UUID
    submission_revision: int
    capture_mode: CaptureMode
    alignments: list[PageAlignmentItem]
    suggested_answers: list[SuggestedAnswerItem]


class GridCellItem(BaseModel):
    char_label: str
    char_category: str
    sample_index: int
    norm_bbox: NormBBox
    quality_score: float = Field(ge=0.0, le=1.0)
    ink_ratio: float = Field(ge=0.0, le=1.0)
    sharpness: float = Field(ge=0.0)
    flags: list[str] = Field(default_factory=list)
    object_key: str | None = None


class GridSliceResultPayload(BaseModel):
    capture_sheet_id: UUID
    aligned: bool
    cells: list[GridCellItem]


class BankAnalyzeResultPayload(BaseModel):
    bank_id: UUID
    summary: dict[str, Any]
    questions: list[dict[str, Any]]
    duplicate_warnings: list[str] = Field(default_factory=list)


class KeyDraftResultPayload(BaseModel):
    question_id: UUID
    question_version_id: UUID
    reference_text: str
    criteria: list[RubricCriterionDef]
    warnings: list[str] = Field(default_factory=list)


class JobResultSubmitRequest(BaseModel):
    worker_id: str
    lease_token: str
    result_digest: str
    output: dict[str, Any]


class JobFailRequest(BaseModel):
    worker_id: str
    lease_token: str
    error_code: str
    error_message: str
    retryable: bool = True


def compute_paper_identity_code(paper_version: str) -> int:
    """Deterministic non-zero 6-bit paper identifier (1..63) from paper_version."""
    digest = hashlib.sha256(str(paper_version).strip().encode("utf-8")).digest()
    return (int.from_bytes(digest[:4], "big") % 63) + 1


def encode_page_identity_bits(paper_version: str, page_number: int) -> list[int]:
    """Encode a 16-bit page-identity marker [magic=10, paper_code(6b), page(6b), checksum(2b)]."""
    paper_code = compute_paper_identity_code(paper_version)
    page_code = max(1, min(63, int(page_number)))
    payload_val = (paper_code << 6) | page_code
    chunks = [2] + [((payload_val >> shift) & 0b11) for shift in (10, 8, 6, 4, 2, 0)]
    chk = 0
    for idx, ch in enumerate(chunks):
        chk ^= (ch + idx + 1) & 0b11
    word = (0b10 << 14) | (payload_val << 2) | (chk & 0b11)
    return [(word >> shift) & 1 for shift in range(15, -1, -1)]


def decode_page_identity_bits(bits: Sequence[int]) -> tuple[int, int] | None:
    """Decode a 16-bit page-identity marker into (paper_code, page_number) or None."""
    if len(bits) != 16:
        return None
    word = 0
    for b in bits:
        word = (word << 1) | (1 if b else 0)
    if ((word >> 14) & 0b11) != 0b10:
        return None
    payload_val = (word >> 2) & 0xFFF
    chk_got = word & 0b11
    chunks = [2] + [((payload_val >> shift) & 0b11) for shift in (10, 8, 6, 4, 2, 0)]
    chk_exp = 0
    for idx, ch in enumerate(chunks):
        chk_exp ^= (ch + idx + 1) & 0b11
    if chk_got != (chk_exp & 0b11):
        return None
    paper_code = (payload_val >> 6) & 0x3F
    page_number = payload_val & 0x3F
    if paper_code == 0 or page_number == 0:
        return None
    return paper_code, page_number
