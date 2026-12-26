"""Mount a prepared private Kaggle output. No network or package resolver required."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tarfile


def activate(profile, destination: Path, inputs=Path("/kaggle/input")):
    manifests = list(inputs.glob("**/folio-cache/folio-runtime.json"))
    if len(manifests) != 1:
        raise ValueError("Expected one prepared OCR runtime. Check OCR_RUNTIME_KERNEL.")
    manifest = manifests[0]
    data = json.loads(manifest.read_text())
    if (data["base"], data["revision"]) != (profile["OCR_BASE_MODEL"], profile["OCR_BASE_REVISION"]):
        raise ValueError("Cached model revision mismatch. Rebuild the OCR runtime.")
    if data["python"] != list(sys.version_info[:2]):
        raise ValueError("Kaggle Python changed. Rebuild the OCR runtime.")
    weights = manifest.parent / "weights"
    if not any(weights.glob("*.safetensors")) or any(
        Path(name).name != name or (weights / name).stat().st_size != size
        for name, size in data["files"].items()
    ):
        raise ValueError("Incomplete cached model")
    with (manifest.parent / "runtime.tar").open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != profile["OCR_RUNTIME_SHA256"]:
            raise ValueError("Runtime checksum mismatch")
        source.seek(0)
        with tarfile.open(fileobj=source, mode="r:") as archive:
            archive.extractall(destination, filter="data")
    return {"PYTHONPATH": str(destination), "FOLIO_LOCAL_WEIGHTS": str(weights),
            "HF_HUB_OFFLINE": "1", "USE_TF": "0", "USE_FLAX": "0"}
