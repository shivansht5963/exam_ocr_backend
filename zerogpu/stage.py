"""Assemble a new upload folder outside the checkout. Never upload an entire worktree."""
import argparse
from pathlib import Path
from shutil import copyfile
from space.verify import verify

ROOT = Path(__file__).resolve().parents[1]


def stage(destination, ml, adapter, sample):
    if destination.resolve().is_relative_to(ROOT):
        raise ValueError("Choose an empty path outside the Git checkout")
    destination.mkdir(mode=0o700)
    code = ROOT / "zerogpu/space"
    for name in ("app.py", "verify.py", "model.json", "requirements.txt", "README.md"):
        copyfile(code / name, destination / name)
    for name in ("worker", "shared", "ml", "adapter"):
        (destination / name).mkdir()
    for name in ("worker", "shared"):
        (destination / name / "__init__.py").touch()
    for name in ("worker/ml_bridge.py", "worker/model_manager.py", "shared/ocr_profile.py"):
        copyfile(ROOT / name, destination / name)
    for name in ("preprocess.py", "ocr_utils.py"):
        copyfile(ml / name, destination / "ml" / name)
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        copyfile(adapter / name, destination / "adapter" / name)
    copyfile(sample, destination / "science.jpg")
    verify(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("destination", "ml", "adapter", "sample"):
        parser.add_argument(field, type=Path)
    stage(**vars(parser.parse_args()))
