"""Comprehensive tests for shared Decimal contracts, grading validator, and anti-leak guard."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from decimal import Decimal
from uuid import uuid4

import pytest
from pydantic import BaseModel, ValidationError

from shared.grading_validator import (
    FORBIDDEN_LIVE_GRADING_FIELDS,
    assert_no_forbidden_grading_fields,
    normalize_for_evidence,
    validate_grading_suggestion,
    validate_rubric_definition,
)
from shared.schemas import (
    CaptureMode,
    CriterionScoreItem,
    GradingSuggestionContract,
    GridCellItem,
    GridSliceResultPayload,
    JobClaimPayload,
    LiveGradingRequest,
    MapPagesResultPayload,
    MappingStatus,
    NormBBox,
    PageAlignmentItem,
    RubricCriterionDef,
    SpanSource,
    SuggestedAnswerItem,
    SuggestedSpanItem,
    TargetQueue,
    TaskKind,
    ValidationStatus,
)


def _base_request(**overrides) -> dict:
    payload = {
        "answer_id": "ans-1",
        "text_revision": 2,
        "key_version": 1,
        "question_label": "Q1",
        "question_text": "Explain photosynthesis.",
        "reference_answer": "Plants convert light energy into chemical energy using chlorophyll.",
        "max_marks": "5.0",
        "mark_step": "0.5",
        "transcript_text": "Plants convert   light\u00a0energy into \u201cchemical energy\u201d\u2014stored as glucose.",
        "criteria": [
            {
                "id": "c1",
                "description": "Mentions light energy conversion",
                "max_marks": "2.5",
            },
            {
                "id": "c2",
                "description": "Mentions chemical energy / glucose",
                "max_marks": "2.5",
            },
        ],
    }
    payload.update(overrides)
    return payload


def _base_suggestion(**overrides) -> dict:
    payload = {
        "answer_id": "ans-1",
        "text_revision": 2,
        "key_version": 1,
        "criteria": [
            {
                "id": "c1",
                "marks": "2.0",
                "evidence": "Plants convert light energy",
            },
            {
                "id": "c2",
                "marks": "2.5",
                "evidence": 'into "chemical energy"-stored as glucose.',
            },
        ],
        "ai_confidence": 0.91,
        "reasoning": "Covers both core points accurately.",
    }
    payload.update(overrides)
    return payload


class TestDecimalMarkAndContracts:
    def test_decimal_precision_and_canonical_json_serialization(self):
        req = LiveGradingRequest.model_validate(
            _base_request(
                max_marks=0.1 + 0.2 + 4.7,  # 5.0 with float drift
                mark_step="0.25",
                criteria=[
                    {"id": "c1", "description": "p1", "max_marks": "1.25"},
                    {"id": "c2", "description": "p2", "max_marks": "3.75"},
                ],
            )
        )
        assert req.max_marks == Decimal("5.00")
        assert req.criteria[0].max_marks == Decimal("1.25")
        assert req.criteria[1].max_marks == Decimal("3.75")

        dumped = json.loads(req.model_dump_json())
        assert dumped["max_marks"] == "5.0"
        assert dumped["mark_step"] == "0.25"
        assert dumped["criteria"][0]["max_marks"] == "1.25"

    @pytest.mark.parametrize("bad_val", [True, False, float("nan"), float("inf"), float("-inf"), "", "   ", "abc"])
    def test_decimal_mark_rejects_bool_nan_inf_and_invalid(self, bad_val):
        with pytest.raises((ValidationError, ValueError)):
            CriterionScoreItem(id="c1", marks=bad_val, evidence="text")

    def test_bool_rejected_in_live_request_and_rubric(self):
        with pytest.raises((ValidationError, ValueError)):
            LiveGradingRequest.model_validate(_base_request(max_marks=True))
        with pytest.raises(ValueError):
            validate_rubric_definition(
                [RubricCriterionDef(id="c1", description="d", max_marks=Decimal("2.0"))],
                max_marks=True,
            )

    def test_live_grading_request_forbids_extra_fields(self):
        with pytest.raises(ValidationError):
            LiveGradingRequest.model_validate(_base_request(unexpected_field="nope"))

    def test_norm_bbox_and_worker_contracts(self):
        bbox = NormBBox(x=0.1, y=0.2, w=0.5, h=0.3)
        assert bbox.x == 0.1
        with pytest.raises(ValidationError):
            NormBBox(x=0.8, y=0.2, w=0.5, h=0.3)
        with pytest.raises(ValidationError):
            NormBBox(x=0.1, y=0.2, w=0.0, h=0.3)

        claim = JobClaimPayload(
            job_id=uuid4(),
            school_id=uuid4(),
            kind=TaskKind.MAP_SUBMISSION_PAGES,
            target_queue=TargetQueue.KAGGLE_GPU,
            attempt=1,
            lease_token="tok-123",
            lease_until=datetime.now(timezone.utc),
        )
        assert claim.kind == TaskKind.MAP_SUBMISSION_PAGES

        mapped = MapPagesResultPayload(
            submission_id=uuid4(),
            submission_revision=1,
            capture_mode=CaptureMode.ORDINARY_PAPER,
            alignments=[PageAlignmentItem(page_id=uuid4(), page_revision=1, aligned=True)],
            suggested_answers=[
                SuggestedAnswerItem(
                    question_label="Q3",
                    mapping_status=MappingStatus.MAPPED,
                    spans=[
                        SuggestedSpanItem(
                            page_id=uuid4(),
                            page_revision=1,
                            span_order=1,
                            norm_bbox=bbox,
                            source=SpanSource.OCR_SUGGESTED,
                            is_confirmed=False,
                        )
                    ],
                )
            ],
        )
        assert mapped.suggested_answers[0].spans[0].span_order == 1

        grid = GridSliceResultPayload(
            capture_sheet_id=uuid4(),
            aligned=True,
            cells=[
                GridCellItem(
                    char_label="A",
                    char_category="UPPER",
                    sample_index=1,
                    norm_bbox=bbox,
                    quality_score=0.92,
                    ink_ratio=0.18,
                    sharpness=120.5,
                    flags=[],
                )
            ],
        )
        assert grid.cells[0].char_label == "A"


class TestGradingValidator:
    def test_valid_suggestion_with_normalized_whitespace_curly_quotes_and_dashes(self):
        result = validate_grading_suggestion(_base_request(), _base_suggestion())
        assert result.validation_status == ValidationStatus.VALID
        assert result.raw_total == Decimal("4.50")
        assert result.rejection_reasons == []
        assert result.requires_teacher_review is True

    def test_normalize_for_evidence_handles_nfkc_nbsp_curly_quotes_and_dashes(self):
        raw = "\u2018Hello\u2019\u00a0\u201cWorld\u201d\u2013\u2014\tﬁne  "
        assert normalize_for_evidence(raw) == "'hello' \"world\"-- fine"

    def test_rejects_half_step_violation(self):
        sug = _base_suggestion(
            criteria=[
                {"id": "c1", "marks": "1.3", "evidence": "Plants convert light energy"},
                {"id": "c2", "marks": "2.5", "evidence": "chemical energy"},
            ]
        )
        result = validate_grading_suggestion(_base_request(), sug)
        assert result.validation_status == ValidationStatus.REJECTED_FALLBACK
        assert any("mark_step" in r for r in result.rejection_reasons)

    def test_rejects_duplicate_missing_and_unknown_criterion_ids(self):
        # Duplicate + missing c2
        dup_sug = _base_suggestion(
            criteria=[
                {"id": "c1", "marks": "1.0", "evidence": "Plants convert"},
                {"id": "c1", "marks": "1.0", "evidence": "light energy"},
            ]
        )
        dup_res = validate_grading_suggestion(_base_request(), dup_sug)
        assert dup_res.validation_status == ValidationStatus.REJECTED_FALLBACK
        assert any("Duplicate" in r for r in dup_res.rejection_reasons)
        assert any("Missing" in r for r in dup_res.rejection_reasons)

        # Unknown id
        unk_sug = _base_suggestion(
            criteria=[
                {"id": "c1", "marks": "1.0", "evidence": "Plants convert"},
                {"id": "c2", "marks": "1.0", "evidence": "chemical energy"},
                {"id": "c99", "marks": "0.5", "evidence": "Plants"},
            ]
        )
        unk_res = validate_grading_suggestion(_base_request(), unk_sug)
        assert unk_res.validation_status == ValidationStatus.REJECTED_FALLBACK
        assert any("Unknown" in r for r in unk_res.rejection_reasons)

    def test_rejects_non_verbatim_and_empty_evidence_when_marks_positive(self):
        bad_quote = _base_suggestion(
            criteria=[
                {"id": "c1", "marks": "2.0", "evidence": "chlorophyll absorbs sunlight"},
                {"id": "c2", "marks": "0.0", "evidence": ""},
            ]
        )
        res = validate_grading_suggestion(_base_request(), bad_quote)
        assert res.validation_status == ValidationStatus.REJECTED_FALLBACK
        assert any("not verbatim" in r for r in res.rejection_reasons)

        empty_quote = _base_suggestion(
            criteria=[
                {"id": "c1", "marks": "1.0", "evidence": "   "},
                {"id": "c2", "marks": "0.0", "evidence": ""},
            ]
        )
        res2 = validate_grading_suggestion(_base_request(), empty_quote)
        assert res2.validation_status == ValidationStatus.REJECTED_FALLBACK
        assert any("without quote evidence" in r for r in res2.rejection_reasons)

    def test_zero_marks_does_not_require_verbatim_evidence(self):
        sug = _base_suggestion(
            criteria=[
                {"id": "c1", "marks": "0.0", "evidence": ""},
                {"id": "c2", "marks": "2.5", "evidence": "chemical energy"},
            ]
        )
        res = validate_grading_suggestion(_base_request(), sug)
        assert res.validation_status == ValidationStatus.VALID
        assert res.raw_total == Decimal("2.50")

    def test_rejects_over_cap_and_negative_scores(self):
        over_crit = _base_suggestion(
            criteria=[
                {"id": "c1", "marks": "3.0", "evidence": "Plants convert light energy"},
                {"id": "c2", "marks": "2.5", "evidence": "chemical energy"},
            ]
        )
        res = validate_grading_suggestion(_base_request(), over_crit)
        assert res.validation_status == ValidationStatus.REJECTED_FALLBACK
        assert any("out of bounds" in r for r in res.rejection_reasons)

        neg_crit = _base_suggestion(
            criteria=[
                {"id": "c1", "marks": "-0.5", "evidence": ""},
                {"id": "c2", "marks": "2.5", "evidence": "chemical energy"},
            ]
        )
        res2 = validate_grading_suggestion(_base_request(), neg_crit)
        assert res2.validation_status == ValidationStatus.REJECTED_FALLBACK
        assert any("out of bounds" in r for r in res2.rejection_reasons)

    def test_allowed_scores_validation(self):
        req = _base_request(
            max_marks="2.0",
            criteria=[
                {
                    "id": "c1",
                    "description": "Binary criterion",
                    "max_marks": "2.0",
                    "allowed_scores": ["0.0", "2.0"],
                }
            ],
        )
        bad_sug = _base_suggestion(
            criteria=[{"id": "c1", "marks": "1.0", "evidence": "Plants convert"}]
        )
        res = validate_grading_suggestion(req, bad_sug)
        assert res.validation_status == ValidationStatus.REJECTED_FALLBACK
        assert any("allowed_scores" in r for r in res.rejection_reasons)

        good_sug = _base_suggestion(
            criteria=[{"id": "c1", "marks": "2.0", "evidence": "Plants convert"}]
        )
        res_ok = validate_grading_suggestion(req, good_sug)
        assert res_ok.validation_status == ValidationStatus.VALID

    def test_rejects_revision_and_key_version_mismatch(self):
        res = validate_grading_suggestion(
            _base_request(text_revision=3, key_version=2),
            _base_suggestion(text_revision=2, key_version=1),
        )
        assert res.validation_status == ValidationStatus.REJECTED_FALLBACK
        assert any("text_revision mismatch" in r for r in res.rejection_reasons)
        assert any("key_version mismatch" in r for r in res.rejection_reasons)

    def test_rubric_definition_validation_rejects_bad_sum_and_duplicates(self):
        with pytest.raises(ValueError):
            validate_rubric_definition([], max_marks=Decimal("5.0"))
        with pytest.raises(ValueError):
            validate_rubric_definition(
                [
                    RubricCriterionDef(id="c1", description="a", max_marks=Decimal("2.0")),
                    RubricCriterionDef(id="c1", description="b", max_marks=Decimal("3.0")),
                ],
                max_marks=Decimal("5.0"),
            )
        with pytest.raises(ValueError):
            validate_rubric_definition(
                [RubricCriterionDef(id="c1", description="a", max_marks=Decimal("2.0"))],
                max_marks=Decimal("5.0"),
            )


class TestAntiLeakGuard:
    @pytest.mark.parametrize("forbidden_key", sorted(FORBIDDEN_LIVE_GRADING_FIELDS))
    def test_rejects_forbidden_keys_top_level_and_nested(self, forbidden_key):
        # Top-level in LiveGradingRequest
        with pytest.raises(ValueError, match="Forbidden evaluation/PII field"):
            LiveGradingRequest.model_validate(_base_request(**{forbidden_key: "secret"}))

        # Deeply nested inside criteria list/dict
        nested_req = _base_request()
        nested_req["criteria"][0]["nested_meta"] = [{"inner": {forbidden_key.upper(): "leak"}}]
        with pytest.raises(ValueError, match="Forbidden evaluation/PII field"):
            validate_grading_suggestion(nested_req, _base_suggestion())

        # Nested in suggestion payload
        nested_sug = _base_suggestion()
        nested_sug["criteria"][0][forbidden_key] = "leak"
        with pytest.raises(ValueError, match="Forbidden evaluation/PII field"):
            validate_grading_suggestion(_base_request(), nested_sug)

    def test_assert_no_forbidden_grading_fields_handles_basemodel_and_cycles(self):
        class _LeakyModel(BaseModel):
            student_name: str = "Alice"

        with pytest.raises(ValueError, match="student_name"):
            assert_no_forbidden_grading_fields({"nested": [_LeakyModel()]})

        # Circular dict reference without forbidden keys must not infinite-loop
        cyclic: dict = {"ok": []}
        cyclic["ok"].append(cyclic)
        assert_no_forbidden_grading_fields(cyclic)
