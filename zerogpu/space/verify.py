"""Only allow the selected matching base, LoRA files and synthetic page."""
import hashlib
import json
from pathlib import Path


def verify(root: Path):
    cfg = json.loads((root / "model.json").read_text())
    for file, key in [
        ("adapter/adapter_config.json", "adapter_config_sha256"),
        ("adapter/adapter_model.safetensors", "adapter_sha256"),
        ("science.jpg", "sample_sha256"),
    ]:
        with (root / file).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != cfg[key]:
                raise ValueError(f"Unexpected contents of {file}")
    adapter = json.loads((root / "adapter/adapter_config.json").read_text())
    if adapter["base_model_name_or_path"] != cfg["base"] or adapter["peft_type"] != "LORA":
        raise ValueError("The LoRA adapter does not match the selected base")
    return cfg
