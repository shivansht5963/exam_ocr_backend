"""Folio V1 on one on-demand T4. Only the model adapter files are staged locally."""
from pathlib import Path
import hashlib
import os

import modal

ROOT = Path(__file__).resolve().parents[1]
BASE = "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit"
REV = "b5b904c3fcdc7541adf2a2bb219b0ed95288c794"
LORA = "shivanshtiwari907/exam-ocr-8b-model"
CHECKSUM = "0314d6f5288d1de925b05ef982170252b2f9d66e74cd3ba1c096ddaf16b7a9e6"
CONFIG = "3c6edc20cb005270c7cb7314f0e300b81935eebc5fcb8e921d77af38f9048c6b"
FIXTURE = "8de94e947965b51673711b7c7844c395ec5548488b2bddc743c81685b92f463c"
ORIGIN = "https://folio-api-production-7aed2c0c.up.railway.app"
app = modal.App("folio-ocr-pilot")


def weights():
    import torch
    import bitsandbytes
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import PeftModel
    snapshot_download(BASE, revision=REV, local_dir="/opt/folio-weights", max_workers=3,
                      allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"])
    AutoProcessor.from_pretrained("/opt/folio-weights", local_files_only=True)


def verify(path, required):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != required:
            raise ValueError(f"Checksum mismatch for {path.name}")


def stage():
    # No Kaggle login, worker credentials, raw scripts or .env files in the build context.
    adapter = Path(os.environ["FOLIO_ADAPTER_DIR"]).resolve()
    ml = Path(os.environ["ML_LITE_PATH"]).resolve()
    verify(adapter / "adapter_config.json", CONFIG)
    verify(adapter / "adapter_model.safetensors", CHECKSUM)
    img = (modal.Image.debian_slim(python_version="3.12")
           .apt_install("libgomp1", "libglib2.0-0")
           .pip_install("torch==2.8.0", "torchvision==0.23.0",
                        index_url="https://download.pytorch.org/whl/cu126")
           .pip_install("transformers==4.57.6", "peft==0.18.1", "accelerate==1.12.0",
                        "bitsandbytes==0.49.2", "huggingface-hub==0.36.0", "tokenizers==0.22.2",
                        "opencv-python-headless==4.12.0.88", "numpy==2.2.6", "pydantic>=2,<3",
                        "httpx==0.28.1", "pypdf==6.6.0", "pypdfium2==5.3.0")
           .env({"USE_TF":"0", "USE_FLAX":"0", "HF_HUB_DISABLE_XET":"1"})
           .run_function(weights, cpu=1, memory=4096, timeout=480)
           .env({"HF_HUB_OFFLINE":"1", "ML_LITE_PATH":"/opt/folio-ml",
                 "FOLIO_LOCAL_WEIGHTS":"/opt/folio-weights", "OCR_BASE_MODEL":BASE,
                 "OCR_BASE_REVISION":REV, "OCR_ADAPTER_DATASET":LORA, "OCR_ADAPTER_SHA256":CHECKSUM}))
    for directory in ("worker", "shared"):
        for file in sorted((ROOT/directory).glob("*.py")):
            img = img.add_local_file(file, f"/root/{directory}/{file.name}")
    for name in ("ocr_utils.py", "preprocess.py"):
        img = img.add_local_file(ml / name, "/opt/folio-ml/" + name)
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        img = img.add_local_file(adapter / name, f"/kaggle/input/{LORA}/{name}")
    return img


image = stage() if modal.is_local() else modal.Image.debian_slim(python_version="3.12")


@app.function(image=image, gpu="T4", cpu=1, memory=8192, timeout=420, startup_timeout=240,
              retries=0, min_containers=0, max_containers=1, scaledown_window=10)
def process(sample: bytes = b"", session: str = ""):
    import io
    import time
    from PIL import Image
    import torch
    from worker.model_manager import ModelManager
    from worker.worker_kaggle import KaggleWorkerRunner
    from shared.schemas import TaskKind

    started = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    if sample:
        if session or hashlib.sha256(sample).hexdigest() != FIXTURE:
            raise ValueError("Pilot accepts only the synthetic sample")
    elif not session.startswith("folio_run_"):
        raise ValueError("A temporary run credential is required")
    model = ModelManager.from_env()
    model.ensure_loaded()
    load_s = time.monotonic() - started
    if sample:
        with Image.open(io.BytesIO(sample)) as img:
            result = model.transcribe_handwriting(img)
        return dict(gpu=torch.cuda.get_device_name(), model_load_s=round(load_s,2),
                    text=result.raw_text, inference_ms=result.duration_ms, warnings=result.warnings,
                    adapter=model.adapter_revision)
    runner = KaggleWorkerRunner(backend_url=ORIGIN, worker_token=session, use_gpu=True,
                                model_manager=model, skills=[TaskKind.MAP_SUBMISSION_PAGES,
                                                            TaskKind.OCR_HANDWRITING])
    claims = 0
    try:
        # Leave time to finish the final answer. Idle queues release the GPU.
        while claims < 20 and time.monotonic() - started < 285:
            if not runner.run_once(release_if_empty=True):
                break
            claims += 1
    finally:
        runner.close()
    return {"claimed":claims}


@app.local_entrypoint()
def check(fixture: str):
    import json
    path = Path(fixture)
    verify(path, FIXTURE)
    print(json.dumps(process.remote(sample=path.read_bytes()), indent=2))
