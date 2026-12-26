"""Opt-in Groq check on the two synthetic transcripts from the handwriting pilot.

Run python -m scripts.science_smoke only with an approved Groq account.
No database access, no personal information and no expected marks in the request.
"""
import asyncio
from decimal import Decimal
from uuid import uuid4

from backend.app.services.groq_client import GroqClient
from shared.grading_validator import validate_grading_suggestion
from shared.schemas import LiveGradingRequest, RubricCriterionDef, ValidationStatus

PAPER = (
    ("How do plants make glucose? Name the gas released.",
     "Plants use sunlight, water and carbon dioxide to make glucose, releasing oxygen.",
     "One mark for sunlight, water and carbon dioxide, one for oxygen released.",
     "Q1. Plants use sunlight, water\nand carbon dioxide to make\nglucose. Oxygen is released\nduring photosynthesis."),
    ("Give the boiling and freezing temperatures of water at sea level.",
     "Water boils at 100 degrees Celsius and freezes at 0 degrees Celsius.",
     "One mark for boiling at 100 degrees Celsius and one for freezing at 0 degrees Celsius.",
     "Q2. At sea level, water boils\nat 90 degrees Celsius and\nfreezes at 0 degrees Celsius."),
)


async def main():
    client = GroqClient()
    if client.settings.CLOUD_AI_PROVIDER != "groq" or not client.is_available():
        return False
    passed = True
    for i, (prompt, key, rubric, text) in enumerate(PAPER, 1):
        request = LiveGradingRequest(
            answer_id=str(uuid4()), text_revision=1, key_version=1, question_label=f"Q{i}",
            question_text=prompt, reference_answer=key, transcript_text=text,
            max_marks=Decimal(2), mark_step=Decimal("0.50"),
            criteria=[RubricCriterionDef(id="C1", description=rubric, max_marks=Decimal(2))],
        )
        suggestion = await client.grade_answer(request)
        if suggestion is None:
            print("ScienceCheck", i, "unavailable", flush=True)
            passed = False
            continue
        grade = validate_grading_suggestion(request, suggestion)
        print("ScienceCheck", i, grade.validation_status.value, grade.raw_total,
              grade.requires_teacher_review, flush=True)
        passed = passed and grade.validation_status == ValidationStatus.VALID
        passed = passed and grade.requires_teacher_review and grade.raw_total == (2 if i == 1 else 1)
    return passed


if __name__ == "__main__":
    raise SystemExit(0 if asyncio.run(main()) else 1)
