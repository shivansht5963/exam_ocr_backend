import json
import pytest

from backend.app.config import Settings
from worker.kaggle_sync import validate_kaggle_metadata
from backend.app.services.kaggle_launch import render_worker


@pytest.mark.parametrize("adapter", ["off", "org/replacement"])
def test_rendered_worker(tmp_path, adapter):
    settings = Settings(OCR_ADAPTER_DATASET=adapter, WORKER_TOKEN="secret-test-only",
                        GROQ_API_KEY="secret-test-only", OCR_BASE_MODEL="org/m2")
    render_worker(tmp_path, "a" * 40, settings)
    assert validate_kaggle_metadata(tmp_path, adapter=adapter).valid
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["is_private"] and meta["enable_gpu"]
    assert meta["dataset_sources"] == ([] if adapter == "off" else [adapter])
    source = "".join(json.loads((tmp_path / meta["code_file"]).read_text())["cells"][0]["source"])
    compile(source, "worker", "exec")
    assert "secret-test-only" not in source and "GROQ_API_KEY" not in source
    assert "a" * 40 in source and "org/m2" in source and "exam-ocr-8b-model" not in source
