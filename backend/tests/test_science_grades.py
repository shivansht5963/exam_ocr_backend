import pytest

from backend.app.config import Settings
from backend.app.services.groq_client import GroqClient
from shared.schemas import LiveGradingRequest
from shared.grading_validator import validate_grading_suggestion


@pytest.mark.anyio
@pytest.mark.parametrize("model,strict", [("openai/gpt-oss-20b", True), ("other-model", False)])
async def test_partial_credit_contract(model, strict, monkeypatch):
    client = GroqClient(Settings(GROQ_MODEL=model, CLOUD_AI_PROVIDER="groq"))
    req = LiveGradingRequest(answer_id="trial", text_revision=1, key_version=1,
        question_label="Q2", question_text="Boiling and freezing points of water at sea level?",
        reference_answer="100 and 0 degrees Celsius", max_marks=2, mark_step="0.5",
        transcript_text="Boils at 90 degrees and\nfreezes at 0 degrees.",
        criteria=[dict(id="C1", description="One per correct temperature.", max_marks=2)])

    async def check(outbound, **kwargs):
        fmt = outbound["response_format"]
        assert fmt["type"] == ("json_schema" if strict else "json_object")
        if strict:
            root = fmt["json_schema"]["schema"]
            item = root["properties"]["criteria"]["items"]
            for schema in [root, item]:
                assert not schema["additionalProperties"]
                assert set(schema["required"]) == set(schema["properties"])
            assert item["properties"]["evidence"]["type"] == "string"
        return dict(answer_id="trial", text_revision=1, key_version=1,
                    criteria=[dict(id="C1", marks=1, evidence="freezes at 0 degrees")],
                    warnings=[], ai_confidence=0.9, reasoning="Only the freezing point is correct.")
    monkeypatch.setattr(client, "_post_json", check)
    suggestion = await client.grade_answer(req)
    grade = validate_grading_suggestion(req, suggestion)
    assert grade.raw_total == 1 and grade.requires_teacher_review
    suggestion.criteria[0].evidence = "boils at 100 degrees"
    assert validate_grading_suggestion(req, suggestion).rejection_reasons
