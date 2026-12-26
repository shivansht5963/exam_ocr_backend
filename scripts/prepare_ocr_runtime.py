"""Run once on a private Kaggle CPU notebook. No school data or credentials."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as source:
        for block in iter(lambda: source.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def prepare(base, revision, output):
    from huggingface_hub import snapshot_download
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    runtime = output / "runtime.tar"
    with tempfile.TemporaryDirectory() as tmp:
        packages = Path(tmp) / "packages"
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--target", str(packages),
                        "--only-binary=:all:", "--no-compile", "--no-deps",
                        "transformers==4.57.6", "huggingface-hub==0.36.0", "tokenizers==0.22.2",
                        "accelerate==1.12.0", "peft==0.18.1", "bitsandbytes==0.49.2",
                        "pypdf==6.6.0", "pypdfium2==5.3.0"], check=True)
        subprocess.run([sys.executable, "-c",
            "import cv2,httpx,pydantic,pypdf,pypdfium2,bitsandbytes,torch;"
            "from transformers import AutoModelForImageTextToText,AutoProcessor;"
            "from peft import PeftModel;print('Folio dependencies OK',torch.__version__)"],
            env={**os.environ,"PYTHONPATH":str(packages),"PYTHONDONTWRITEBYTECODE":"1",
                 "USE_TF":"0","USE_FLAX":"0"}, check=True)
        with tarfile.open(runtime, "w") as tar:
            for file in packages.rglob("*"):
                if file.is_file() and not file.is_symlink() and file.suffix != ".pyc":
                    tar.add(file, arcname=str(file.relative_to(packages)), recursive=False)
    weights = output / "weights"
    snapshot_download(repo_id=base, revision=revision, local_dir=weights, max_workers=3,
                      allow_patterns=["*.json","*.safetensors","*.jinja","*.txt"])
    if not any(weights.glob("*.safetensors")):
        raise RuntimeError("No model weights downloaded")
    files = {f.name: f.stat().st_size for f in weights.iterdir() if f.is_file()}
    meta = dict(base=base, revision=revision, python=list(sys.version_info[:2]),
                runtime_sha256=digest(runtime), files=files, elapsed=round(time.monotonic()-started))
    (output / "folio-runtime.json").write_text(json.dumps(meta))
    print("Folio runtime ready", meta["runtime_sha256"], sum(files.values()), meta["elapsed"])


if __name__ == "__main__":
    prepare(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
