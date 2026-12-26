"""No external AI requests or live credentials in the test suite."""
import json

import httpx
import pytest

from backend.app.config import Settings
from backend.app.services.groq_client import GroqClient

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize("provider,host", [("groq", "api.groq.com"), ("xai", "api.x.ai")])
async def test_provider_isolation_and_bank_response(provider, host):
    settings = Settings(CLOUD_AI_PROVIDER=provider, CLOUD_AI_ENABLED=True,
                        XAI_MODEL="xai-model", XAI_API_KEY="xai-fixture",
                        GROQ_MODEL="groq-model", GROQ_API_KEY="groq-fixture")
    calls = []

    def handler(request):
        calls.append(request.url.host)
        assert request.url.scheme == "https" and request.url.host == host
        assert request.headers["Authorization"] == f"Bearer {provider}-fixture"
        body = json.loads(request.content)
        assert body["model"] == f"{provider}-model"
        assert "fixture" not in str(body)
        content = json.dumps({"questions": [{"prompt_text": "Define a queue."}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        ai = GroqClient(settings, http_client=client)
        result = await ai.analyze_question_bank(title="Unit test", extracted_pages=[{"text": "Define a queue."}])
        assert result["questions"][0]["prompt_text"] == "Define a queue."
        assert result["summary"]["source"] == provider
        with pytest.raises(ValueError, match="Forbidden PII"):
            await ai.analyze_question_bank(title="Private Name", extracted_pages=[],
                                           forbidden_values=["Private Name"])
        setattr(settings, provider.upper() + "_API_KEY", "")
        assert not ai.is_available()
        assert await ai.analyze_question_bank(title="Test", extracted_pages=[]) is None
        assert calls == [host]


async def test_xai_requires_explicit_model_and_switch():
    cfg = Settings(CLOUD_AI_ENABLED=True, CLOUD_AI_PROVIDER="xai",
                   XAI_API_KEY="test", XAI_MODEL="", GROQ_MODEL="other")
    assert not cfg.cloud_configured
    cfg.XAI_MODEL = "specific-account-model"
    cfg.CLOUD_AI_ENABLED = False
    assert not cfg.cloud_configured
