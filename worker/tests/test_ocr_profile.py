import hashlib
import json

import pytest
from pydantic import ValidationError

from shared.ocr_profile import OCRProfile
from worker.model_manager import ModelManager


def weights(folder, base):
    folder.mkdir(parents=True)
    (folder / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": base}))
    (folder / "adapter_model.safetensors").write_bytes(b"weights")


def test_switch_and_pin(monkeypatch, tmp_path):
    base = "org/v2"
    for name, value in dict(OCR_BASE_MODEL=base, OCR_ADAPTER_DATASET="teacher/new",
                            OCR_MAX_NEW_TOKENS="420", OCR_LOAD_4BIT="false",
                            OCR_BASE_REVISION="a" * 40).items():
        monkeypatch.setenv(name, value)
    weights(tmp_path / "exam-ocr-8b-model", base)
    manager = ModelManager.from_env()
    assert manager.max_new_tokens == 420 and not manager.profile.OCR_LOAD_4BIT
    assert manager.model_revision == base + "@" + "a" * 40
    with pytest.raises(ValueError, match="exactly one"):
        manager._resolve_adapter_source(tmp_path)
    root = tmp_path / "datasets/teacher/new"
    weights(root / "one", base)
    weights(root / "two", "org/other")
    with pytest.raises(ValueError, match="exactly one"):
        manager._resolve_adapter_source(tmp_path)
    monkeypatch.setenv("OCR_ADAPTER_SUBDIR", "two")
    with pytest.raises(ValueError, match="base"):
        ModelManager.from_env()._resolve_adapter_source(tmp_path)
    monkeypatch.setenv("OCR_ADAPTER_SUBDIR", "one")
    monkeypatch.setenv("OCR_ADAPTER_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="checksum"):
        ModelManager.from_env()._resolve_adapter_source(tmp_path)
    digest = hashlib.sha256(b"weights").hexdigest()
    monkeypatch.setenv("OCR_ADAPTER_SHA256", digest)
    m = ModelManager.from_env()
    assert m._resolve_adapter_source(tmp_path) == str(root / "one")
    assert m.adapter_revision == "teacher/new@" + digest[:24]


@pytest.mark.parametrize("options", [
    {"OCR_ADAPTER_SUBDIR": "../wrong"}, {"OCR_ADAPTER_DATASET": "/bad"},
    {"OCR_ADAPTER_DATASET": "off", "OCR_ADAPTER_SHA256": "a"*64},
    {"OCR_BASE_MODEL": "https://invalid"}, {"OCR_MAX_PIXELS": 0},
    {"OCR_IDLE_SECONDS": 800, "OCR_RUN_SECONDS": 600},
])
def test_invalid_profile(options):
    with pytest.raises(ValidationError):
        OCRProfile(**options)


def test_base_only(monkeypatch):
    monkeypatch.setenv("OCR_ADAPTER_DATASET", "off")
    assert ModelManager.from_env()._resolve_adapter_source() is None
