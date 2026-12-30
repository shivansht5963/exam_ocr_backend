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


def test_manual_notebook_has_configured_origin_and_no_credentials(tmp_path):
    origin = "https://school.example"
    settings = Settings(OCR_IDLE_SECONDS=900, WORKER_TOKEN="secret-test-only")
    render_worker(tmp_path, "a" * 40, settings, manual_origin=origin)
    notebook = json.loads((tmp_path / "run_worker_kaggle.ipynb").read_text())
    source = "".join(notebook["cells"][0]["source"])
    compile(source, "worker", "exec")
    assert f"manual_origin = {origin!r}" in source
    assert "connection = None" in source
    assert 'args.append("--prewarm")' in source
    assert "'OCR_IDLE_SECONDS': '900'" in source
    assert settings.WORKER_TOKEN not in source


def test_prepared_runtime_pins_code_and_weights(tmp_path):
    import hashlib
    import sys
    import tarfile
    from worker.runtime_cache import activate

    folder = tmp_path / "folio-cache"
    weights = folder / "weights"
    weights.mkdir(parents=True)
    (weights / "model.safetensors").write_bytes(b"test")
    runtime = folder / "runtime.tar"
    with tarfile.open(runtime, "w") as tar:
        tar.add(weights / "model.safetensors", arcname="example")
    settings = Settings(OCR_RUNTIME_KERNEL="org/private-runtime", OCR_BASE_REVISION="a"*40,
                        OCR_RUNTIME_SHA256=hashlib.sha256(runtime.read_bytes()).hexdigest())
    manifest = {"files": {"model.safetensors": 4}, "python": list(sys.version_info[:2]),
                "base": settings.OCR_BASE_MODEL, "revision": settings.OCR_BASE_REVISION}
    (folder / "folio-runtime.json").write_text(json.dumps(manifest))
    render_worker(tmp_path / "worker", "c"*40, settings)
    meta = json.loads((tmp_path / "worker/kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == ["org/private-runtime"]
    env = settings.worker_env()
    dest = tmp_path / "runtime"
    assert activate(env, dest, tmp_path)["HF_HUB_OFFLINE"] == "1"
    assert (dest / "example").read_bytes() == b"test"
    with pytest.raises(ValueError, match="revision mismatch"):
        activate(dict(env, OCR_BASE_REVISION="c"*40), dest, tmp_path)
    with pytest.raises(ValueError, match="checksum mismatch"):
        activate(dict(env, OCR_RUNTIME_SHA256="b"*64), dest, tmp_path)
    with pytest.raises(ValueError):
        Settings(OCR_RUNTIME_KERNEL="org/runtime", OCR_RUNTIME_SHA256="")


@pytest.mark.anyio
async def test_connection_check_only_reads_and_redacts(monkeypatch, caplog):
    from unittest.mock import AsyncMock, MagicMock
    from backend.app.services import kaggle_launch

    session = AsyncMock()
    session.__aenter__.return_value = session
    remote = MagicMock(return_value="COMPLETE")
    monkeypatch.setattr(kaggle_launch, "_remote_state", remote)
    session.scalar.return_value = None
    assert not await kaggle_launch.check_connection(lambda: session, Settings())
    remote.assert_not_called()
    session.scalar.return_value = "worker"
    assert await kaggle_launch.check_connection(lambda: session, Settings())
    remote.side_effect = SystemExit("sensitive-sdk-message")
    assert not await kaggle_launch.check_connection(lambda: session, Settings())
    assert "sensitive-sdk-message" not in caplog.text
    session.commit.assert_not_called()


@pytest.mark.anyio
async def test_production_validates_before_enabling(monkeypatch):
    from unittest.mock import AsyncMock
    from backend.app.services import kaggle_launch

    cfg = Settings(ENVIRONMENT="production", KAGGLE_LAUNCH_ENABLED=True)
    probe = AsyncMock(return_value=True)
    monkeypatch.setattr(kaggle_launch, "check_connection", probe)
    token = "KGAT_" + "a1" * 16
    for bad in ["", "a1" * 16, token[:-1], token + " extra", token + "\n" + token, "OTHER=" + token]:
        monkeypatch.setenv("KAGGLE_API_TOKEN", bad)
        await kaggle_launch.verify_and_run(None, cfg)
        assert not cfg.kaggle_launch_configured
    probe.assert_not_awaited()
    for value in [token, f'  "{token}"\n', f"export KAGGLE_API_TOKEN='{token}'"]:
        monkeypatch.setenv("KAGGLE_API_TOKEN", value)
        assert cfg.prepare_kaggle()
        assert not cfg.kaggle_launch_configured
        await kaggle_launch.verify_and_run(None, cfg)
        assert cfg.kaggle_launch_configured
        assert token not in cfg.model_dump_json()
    assert probe.await_count == 3
