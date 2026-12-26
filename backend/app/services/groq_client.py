"""Anonymized Groq and xAI chat client with strict anti-leak guard and graceful fallback."""

from __future__ import annotations

import json
import logging
from decimal import Decimal
from typing import Any

import httpx

from backend.app.config import Settings, get_settings
from shared.grading_validator import (
    assert_no_forbidden_grading_fields,
    validate_rubric_definition,
)
from shared.schemas import (
    GradingSuggestionContract,
    LiveGradingRequest,
    RubricCriterionDef,
    format_mark,
)

logger = logging.getLogger(__name__)

XAI_CHAT_COMPLETIONS_URL = "https://api.x.ai/v1/chat/completions"
GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"


def _grade_format() -> dict[str, Any]:
    """Groq GPT-OSS strict mode requires all fields and closed objects at every level."""
    def obj(**fields):
        return {"type": "object", "properties": fields,
                "required": list(fields), "additionalProperties": False}

    string = {"type": "string"}
    number = {"type": "number"}
    integer = {"type": "integer"}
    schema = obj(
        answer_id=string, text_revision=integer, key_version=integer,
        criteria={"type": "array", "items": obj(id=string, marks=number, evidence=string)},
        warnings={"type": "array", "items": string}, ai_confidence=number, reasoning=string,
    )
    return {"type": "json_schema", "json_schema": {
        "name": "folio_grade", "strict": True, "schema": schema,
    }}


def _scrub_and_assert_outbound(
    payload: dict[str, Any],
    *,
    forbidden_values: list[str] | None = None,
) -> None:
    """Enforce zero forbidden keys on full payload and zero forbidden PII/truth values in prompt."""
    assert_no_forbidden_grading_fields(payload)

    if not forbidden_values:
        return

    messages = payload.get("messages") or []
    serialized_prompts = json.dumps(messages, ensure_ascii=False, sort_keys=True)
    serialized_lower = serialized_prompts.lower()

    for raw_val in forbidden_values:
        if raw_val is None:
            continue
        cleaned = str(raw_val).strip()
        if len(cleaned) < 2:
            continue
        if cleaned.lower() in serialized_lower:
            raise ValueError(
                "Forbidden PII or ground-truth value leaked into outbound cloud prompt."
            )


class GroqClient:
    """Async OpenAI-compatible JSON client with strict privacy and fallback guarantees."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._http_client = http_client

    def is_available(self) -> bool:
        return self.settings.cloud_configured

    def _build_chat_payload(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
        forbidden_values: list[str] | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        assert_no_forbidden_grading_fields(user_payload)
        outbound = {
            "model": self.settings.cloud_model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(user_payload, ensure_ascii=False, sort_keys=True),
                },
            ],
        }
        _scrub_and_assert_outbound(outbound, forbidden_values=forbidden_values)
        return outbound

    async def _post_json(
        self,
        outbound: dict[str, Any],
        *,
        forbidden_values: list[str] | None = None,
    ) -> dict[str, Any] | None:
        """Execute outbound cloud chat completion call; return parsed JSON object or None."""
        # Re-run anti-leak guard right before EVERY outbound HTTP call
        _scrub_and_assert_outbound(outbound, forbidden_values=forbidden_values)

        if not self.is_available():
            return None

        api_key = self.settings.cloud_key
        endpoint = (XAI_CHAT_COMPLETIONS_URL if self.settings.CLOUD_AI_PROVIDER == "xai"
                    else GROQ_CHAT_COMPLETIONS_URL)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        try:
            if self._http_client is not None:
                resp = await self._http_client.post(
                    endpoint,
                    headers=headers,
                    json=outbound,
                    timeout=30.0,
                )
            else:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.post(
                        endpoint,
                        headers=headers,
                        json=outbound,
                    )
        except (httpx.HTTPError, TimeoutError) as exc:
            logger.warning("Cloud AI request failed (%s); falling back.", type(exc).__name__)
            return None

        if resp.status_code == 429 or resp.status_code >= 500 or resp.status_code != 200:
            logger.warning("Cloud AI returned HTTP %s; falling back.", resp.status_code)
            return None

        try:
            body = resp.json()
            choices = body.get("choices") or []
            if not choices:
                return None
            content = choices[0]["message"]["content"]
            if isinstance(content, dict):
                parsed = content
            elif isinstance(content, str):
                parsed = json.loads(content)
            else:
                return None
            if not isinstance(parsed, dict):
                return None
            assert_no_forbidden_grading_fields(parsed)
            return parsed
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            logger.warning("Cloud AI response JSON parse failed (%s); falling back.", type(exc).__name__)
            return None

    async def grade_answer(
        self,
        request: LiveGradingRequest,
        *,
        forbidden_values: list[str] | None = None,
    ) -> GradingSuggestionContract | None:
        """Grade an anonymized answer transcript against a rubric; returns None on unavailability/failure."""
        req_dict = request.model_dump(mode="json")
        assert_no_forbidden_grading_fields(req_dict)

        system_prompt = (
            "You are an impartial exam rubric grader. Score strictly using the provided "
            "rubric criteria and mark_step. For every criterion receiving marks > 0, you MUST "
            "quote an exact verbatim substring from transcript_text in `evidence`. "
            "Use ONE continuous quote per criterion, as a single string, keeping original "
            "line breaks. Use an empty string for zero marks. Award partial credit for each "
            "independent part of a criterion. Copy answer_id, text_revision, key_version and "
            "criterion IDs exactly. ai_confidence must be a number from 0 to 1. "
            "Return ONLY a JSON object matching: "
            "{answer_id, text_revision, key_version, criteria: [{id, marks, evidence}], "
            "warnings: [str], ai_confidence: float, reasoning: str}."
        )
        outbound = self._build_chat_payload(
            system_prompt=system_prompt,
            user_payload=req_dict,
            forbidden_values=forbidden_values,
        )
        if self.settings.CLOUD_AI_PROVIDER == "groq" and self.settings.cloud_model in {
            "openai/gpt-oss-20b", "openai/gpt-oss-120b",
        }:
            outbound["response_format"] = _grade_format()
        parsed = await self._post_json(outbound, forbidden_values=forbidden_values)
        if parsed is None:
            return None

        # Fill metadata fields if omitted by model, while preserving explicit mismatches if returned
        parsed.setdefault("answer_id", request.answer_id)
        parsed.setdefault("text_revision", request.text_revision)
        parsed.setdefault("key_version", request.key_version)
        try:
            return GradingSuggestionContract.model_validate(parsed)
        except Exception as exc:
            logger.warning("Cloud AI grading contract invalid (%s); falling back.", type(exc).__name__)
            return None

    async def analyze_question_bank(
        self,
        *,
        title: str,
        extracted_pages: list[dict[str, Any]],
        forbidden_values: list[str] | None = None,
    ) -> dict[str, Any] | None:
        """Analyze extracted question bank pages via the selected provider; returns normalized dict or None."""
        user_payload = {
            "title": title,
            "pages": extracted_pages,
        }
        system_prompt = (
            "Extract structured exam questions from the provided pages. Return ONLY JSON: "
            "{summary: {question_count: int, topics: [str]}, "
            "questions: [{label, prompt_text, question_type, topic, difficulty, bloom_level, "
            "max_marks, mark_step, source_page_ref}], duplicate_warnings: [str]}."
        )
        outbound = self._build_chat_payload(
            system_prompt=system_prompt,
            user_payload=user_payload,
            forbidden_values=forbidden_values,
        )
        parsed = await self._post_json(outbound, forbidden_values=forbidden_values)
        if parsed is None:
            return None

        questions = parsed.get("questions")
        if not isinstance(questions, list):
            return None
        summary = parsed.get("summary")
        if not isinstance(summary, dict):
            summary = {"question_count": len(questions), "source": self.settings.CLOUD_AI_PROVIDER}
        dup_warnings = parsed.get("duplicate_warnings")
        if not isinstance(dup_warnings, list):
            dup_warnings = []

        return {
            "summary": summary,
            "questions": questions,
            "duplicate_warnings": [str(w) for w in dup_warnings],
        }

    async def generate_answer_key(
        self,
        *,
        question_label: str,
        prompt_text: str,
        max_marks: Decimal,
        mark_step: Decimal,
        forbidden_values: list[str] | None = None,
    ) -> dict[str, Any] | None:
        """Generate an AI_DRAFT answer key + rubric via the selected provider; returns dict or None."""
        user_payload = {
            "question_label": question_label,
            "prompt_text": prompt_text,
            "max_marks": format_mark(Decimal(str(max_marks))),
            "mark_step": format_mark(Decimal(str(mark_step))),
        }
        system_prompt = (
            "Generate a concise reference answer and marking rubric whose criterion max_marks "
            "sum exactly to max_marks and are divisible by mark_step. Return ONLY JSON: "
            "{reference_text: str, criteria: [{id, description, max_marks, alternatives}], warnings: [str]}."
        )
        outbound = self._build_chat_payload(
            system_prompt=system_prompt,
            user_payload=user_payload,
            forbidden_values=forbidden_values,
        )
        parsed = await self._post_json(outbound, forbidden_values=forbidden_values)
        if parsed is None:
            return None

        ref_text = str(parsed.get("reference_text") or "").strip()
        raw_criteria = parsed.get("criteria")
        if not ref_text or not isinstance(raw_criteria, list) or not raw_criteria:
            return None
        try:
            criteria = [RubricCriterionDef.model_validate(c) for c in raw_criteria]
            validate_rubric_definition(criteria, max_marks, mark_step)
        except Exception as exc:
            logger.warning("Cloud AI generated invalid rubric (%s); falling back.", type(exc).__name__)
            return None

        warnings = parsed.get("warnings")
        return {
            "reference_text": ref_text,
            "criteria": [c.model_dump(mode="json") for c in criteria],
            "warnings": [str(w) for w in warnings] if isinstance(warnings, list) else [],
        }

    async def summarize_writing_profile(
        self,
        *,
        verified_samples: list[dict[str, Any]],
        confusion_pairs: list[dict[str, Any]],
        forbidden_values: list[str] | None = None,
    ) -> str | None:
        """Summarize anonymized handwriting profile metrics via the selected provider; returns summary str or None."""
        user_payload = {
            "verified_samples": verified_samples,
            "confusion_pairs": confusion_pairs,
        }
        system_prompt = (
            "Summarize the handwriting characteristics and common OCR confusion patterns "
            "concisely in 1-3 sentences without any personal identifiers. Return ONLY JSON: "
            "{summary: str}."
        )
        outbound = self._build_chat_payload(
            system_prompt=system_prompt,
            user_payload=user_payload,
            forbidden_values=forbidden_values,
        )
        parsed = await self._post_json(outbound, forbidden_values=forbidden_values)
        if parsed is None:
            return None

        summary = parsed.get("summary") or parsed.get("writing_style_summary")
        if not isinstance(summary, str) or not summary.strip():
            return None
        return summary.strip()
