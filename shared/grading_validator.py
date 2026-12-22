"""Deterministic Decimal rubric validator, evidence matcher, and anti-leak guard."""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

from pydantic import BaseModel, Field

from shared.schemas import (
    FORBIDDEN_LIVE_GRADING_FIELDS,
    CriterionScoreItem,
    DecimalMark,
    GradingSuggestionContract,
    LiveGradingRequest,
    RubricCriterionDef,
    ValidationStatus,
    assert_no_forbidden_grading_fields,
    parse_decimal_mark,
)

_EVIDENCE_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)
_WHITESPACE_RE = re.compile(r"\s+")


class ValidatedGradingResult(BaseModel):
    validation_status: ValidationStatus
    raw_total: DecimalMark
    criteria: list[CriterionScoreItem]
    warnings: list[str] = Field(default_factory=list)
    rejection_reasons: list[str] = Field(default_factory=list)
    requires_teacher_review: bool = True


def normalize_for_evidence(text: str) -> str:
    """Normalize OCR/quote text for deterministic verbatim substring verification."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.translate(_EVIDENCE_TRANSLATION)
    normalized = normalized.lower()
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


def validate_rubric_definition(
    criteria: list[RubricCriterionDef],
    max_marks: Decimal | int | float | str,
    mark_step: Decimal | int | float | str = Decimal("0.5"),
) -> None:
    """Validate rubric criteria structure, uniqueness, mark_step divisibility, and sum."""
    if not criteria:
        raise ValueError("Rubric criteria must not be empty.")

    parsed_max = parse_decimal_mark(max_marks)
    parsed_step = parse_decimal_mark(mark_step)

    if parsed_max <= Decimal("0"):
        raise ValueError(f"max_marks must be > 0, got {parsed_max}")
    if parsed_step <= Decimal("0"):
        raise ValueError(f"mark_step must be > 0, got {parsed_step}")

    seen_ids: set[str] = set()
    criteria_total = Decimal("0.00")

    for criterion in criteria:
        cid = criterion.id.strip()
        if not cid:
            raise ValueError("Criterion id must be non-empty.")
        if cid in seen_ids:
            raise ValueError(f"Duplicate criterion id in rubric: {cid!r}")
        seen_ids.add(cid)

        c_max = parse_decimal_mark(criterion.max_marks)
        if c_max < Decimal("0"):
            raise ValueError(
                f"Criterion {cid!r} max_marks must be >= 0, got {c_max}"
            )
        if (c_max % parsed_step) != Decimal("0"):
            raise ValueError(
                f"Criterion {cid!r} max_marks ({c_max}) must be divisible by mark_step ({parsed_step})"
            )

        if criterion.allowed_scores is not None:
            for score in criterion.allowed_scores:
                s_val = parse_decimal_mark(score)
                if s_val < Decimal("0") or s_val > c_max:
                    raise ValueError(
                        f"Criterion {cid!r} allowed_score {s_val} out of bounds [0, {c_max}]"
                    )
                if (s_val % parsed_step) != Decimal("0"):
                    raise ValueError(
                        f"Criterion {cid!r} allowed_score {s_val} not divisible by mark_step ({parsed_step})"
                    )

        criteria_total += c_max

    criteria_total = criteria_total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if criteria_total != parsed_max:
        raise ValueError(
            f"Sum of criterion max_marks ({criteria_total}) does not equal question max_marks ({parsed_max})"
        )


def validate_grading_suggestion(
    request: LiveGradingRequest | dict[str, Any],
    suggestion: GradingSuggestionContract | dict[str, Any],
) -> ValidatedGradingResult:
    """Validate an AI grading suggestion against strict Decimal rubric & quote evidence rules."""
    assert_no_forbidden_grading_fields(request)
    assert_no_forbidden_grading_fields(suggestion)

    req = (
        request
        if isinstance(request, LiveGradingRequest)
        else LiveGradingRequest.model_validate(request)
    )
    validate_rubric_definition(req.criteria, req.max_marks, req.mark_step)

    sug = (
        suggestion
        if isinstance(suggestion, GradingSuggestionContract)
        else GradingSuggestionContract.model_validate(suggestion)
    )

    warnings: list[str] = list(sug.warnings)
    rejection_reasons: list[str] = []

    if sug.answer_id != req.answer_id:
        rejection_reasons.append(
            f"answer_id mismatch: expected {req.answer_id!r}, got {sug.answer_id!r}"
        )
    if sug.text_revision != req.text_revision:
        rejection_reasons.append(
            f"text_revision mismatch: expected {req.text_revision}, got {sug.text_revision}"
        )
    if sug.key_version != req.key_version:
        rejection_reasons.append(
            f"key_version mismatch: expected {req.key_version}, got {sug.key_version}"
        )

    expected_criteria = {c.id: c for c in req.criteria}
    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    unknown_ids: list[str] = []

    for item in sug.criteria:
        if item.id in seen_ids:
            duplicate_ids.append(item.id)
        else:
            seen_ids.add(item.id)
        if item.id not in expected_criteria:
            unknown_ids.append(item.id)

    missing_ids = [c.id for c in req.criteria if c.id not in seen_ids]

    if duplicate_ids:
        rejection_reasons.append(f"Duplicate criterion id(s): {duplicate_ids}")
    if unknown_ids:
        rejection_reasons.append(f"Unknown criterion id(s): {unknown_ids}")
    if missing_ids:
        rejection_reasons.append(f"Missing criterion id(s): {missing_ids}")

    norm_transcript = normalize_for_evidence(req.transcript_text)
    validated_criteria: list[CriterionScoreItem] = []
    raw_total = Decimal("0.00")

    for item in sug.criteria:
        item_decimal = Decimal(str(item.marks)).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
        raw_total += item_decimal

        if (item_decimal % req.mark_step) != Decimal("0"):
            rejection_reasons.append(
                f"Criterion {item.id!r} marks {item_decimal} violates mark_step {req.mark_step}"
            )

        criterion_def = expected_criteria.get(item.id)
        if criterion_def is not None:
            if item_decimal < Decimal("0") or item_decimal > criterion_def.max_marks:
                rejection_reasons.append(
                    f"Criterion {item.id!r} marks {item_decimal} out of bounds [0, {criterion_def.max_marks}]"
                )
            if criterion_def.allowed_scores:
                if item_decimal not in criterion_def.allowed_scores:
                    rejection_reasons.append(
                        f"Criterion {item.id!r} marks {item_decimal} not in allowed_scores"
                    )

        if item_decimal > Decimal("0"):
            evidence_stripped = item.evidence.strip()
            norm_evidence = normalize_for_evidence(item.evidence)
            if not evidence_stripped or not norm_evidence:
                rejection_reasons.append(
                    f"Criterion {item.id!r} awarded {item_decimal} > 0 without quote evidence"
                )
            elif norm_evidence not in norm_transcript:
                rejection_reasons.append(
                    f"Criterion {item.id!r} evidence quote is not verbatim in transcript: {item.evidence!r}"
                )

        validated_criteria.append(
            CriterionScoreItem(
                id=item.id,
                marks=item_decimal,
                evidence=item.evidence,
            )
        )

    raw_total = raw_total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if raw_total < Decimal("0") or raw_total > req.max_marks:
        rejection_reasons.append(
            f"Total marks {raw_total} out of bounds [0, {req.max_marks}]"
        )

    status = (
        ValidationStatus.REJECTED_FALLBACK
        if rejection_reasons
        else ValidationStatus.VALID
    )
    if rejection_reasons:
        warnings.extend(rejection_reasons)

    return ValidatedGradingResult(
        validation_status=status,
        raw_total=raw_total,
        criteria=validated_criteria,
        warnings=warnings,
        rejection_reasons=rejection_reasons,
        requires_teacher_review=True,
    )


__all__ = [
    "FORBIDDEN_LIVE_GRADING_FIELDS",
    "ValidatedGradingResult",
    "assert_no_forbidden_grading_fields",
    "normalize_for_evidence",
    "validate_grading_suggestion",
    "validate_rubric_definition",
]
