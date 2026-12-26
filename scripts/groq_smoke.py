"""Opt-in: python -m scripts.groq_smoke uses four Groq requests and no database."""

import asyncio
from decimal import Decimal

from backend.app.config import get_settings
from backend.app.services.groq_client import GroqClient
from shared.grading_validator import validate_grading_suggestion
from shared.schemas import LiveGradingRequest, RubricCriterionDef, ValidationStatus

QUESTION = "What is the capital of France?"


async def check_bank(client: GroqClient) -> bool:
    result = await client.analyze_question_bank(
        title="Geography",
        extracted_pages=[{"file_order": 1, "text":
            f"Q1. {QUESTION} [2 marks]\nQ2. What is the capital of Germany? [3 marks]"}],
    )
    questions = (result or {}).get("questions", [])
    return len(questions) == 2 and all(
        country in q["prompt_text"].lower() and Decimal(str(q["max_marks"])) == score
        for q, country, score in zip(questions, ("france", "germany"), (2, 3), strict=True)
    )


async def check_key(client: GroqClient) -> bool:
    result = await client.generate_answer_key(
        question_label="Q1", prompt_text=QUESTION, max_marks=Decimal(2), mark_step=Decimal(1)
    )
    return bool(result and "paris" in result["reference_text"].lower() and result["criteria"])


async def check_grade(client: GroqClient, answer: str, expected: int) -> bool:
    request = LiveGradingRequest(
        answer_id="00000000-0000-4000-8000-000000000001",
        text_revision=1, key_version=1, question_label="Q1", question_text=QUESTION,
        reference_answer="Paris", max_marks=Decimal(2), mark_step=Decimal(1),
        transcript_text=answer,
        criteria=[RubricCriterionDef(
            id="c1", description="2 for the correct capital, 0 otherwise", max_marks=Decimal(2)
        )],
    )
    suggestion = await client.grade_answer(request)
    if suggestion is None:
        return False
    result = validate_grading_suggestion(request, suggestion)
    return (result.validation_status == ValidationStatus.VALID
            and result.raw_total == expected and result.requires_teacher_review)


async def run(client: GroqClient) -> bool:
    if client.settings.CLOUD_AI_PROVIDER != "groq" or not client.is_available():
        print("FolioGroq disabled", flush=True)
        return False
    passed = True
    for name, check, args in (
        ("bank", check_bank, ()), ("key", check_key, ()),
        ("correct", check_grade, ("Paris", 2)), ("incorrect", check_grade, ("Madrid", 0)),
    ):
        try:
            ok = await check(client, *args)
        except Exception:
            # Never print credentials, prompts, provider responses or exception bodies.
            ok = False
        print("FolioGroq", name, "PASS" if ok else "FAIL", flush=True)
        passed = passed and ok
    return passed


if __name__ == "__main__":
    raise SystemExit(0 if asyncio.run(run(GroqClient(get_settings()))) else 1)
