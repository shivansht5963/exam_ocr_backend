"""Kaggle CLI helper for verifying/syncing datasets and validating worker/kaggle metadata."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_DATALAKE_SLUG = "shivanshtiwari907/exam-ocr-datalake"
DEFAULT_MODEL_SLUG = "shivanshtiwari907/exam-ocr-8b-model"
DEFAULT_WORKER_KERNEL_SLUG = "shivanshtiwari907/ml-lite-exam-worker"
DEFAULT_KAGGLE_DIR = Path(__file__).resolve().parent / "kaggle"


@dataclass
class KaggleMetadataReport:
    valid: bool
    kernel_id: str
    code_file: str
    dataset_sources: list[str]
    errors: list[str]


def validate_kaggle_metadata(kaggle_dir: Path | str = DEFAULT_KAGGLE_DIR, *, adapter: str = DEFAULT_MODEL_SLUG) -> KaggleMetadataReport:
    """Validate worker/kaggle/kernel-metadata.json and co-located notebook."""
    root = Path(kaggle_dir)
    meta_path = root / "kernel-metadata.json"
    errors: list[str] = []

    if not meta_path.is_file():
        return KaggleMetadataReport(
            valid=False,
            kernel_id="",
            code_file="",
            dataset_sources=[],
            errors=[f"Missing metadata file: {meta_path}"],
        )

    try:
        meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return KaggleMetadataReport(
            valid=False,
            kernel_id="",
            code_file="",
            dataset_sources=[],
            errors=[f"Invalid kernel-metadata.json: {exc}"],
        )

    kernel_id = str(meta.get("id", ""))
    code_file = str(meta.get("code_file", ""))
    dataset_sources = [str(x) for x in meta.get("dataset_sources", [])]

    if kernel_id != DEFAULT_WORKER_KERNEL_SLUG:
        errors.append(
            f"Expected kernel id {DEFAULT_WORKER_KERNEL_SLUG!r}, got {kernel_id!r}"
        )
    if code_file != "run_worker_kaggle.ipynb":
        errors.append(f"Expected code_file 'run_worker_kaggle.ipynb', got {code_file!r}")

    notebook_path = root / code_file if code_file else root / "run_worker_kaggle.ipynb"
    if not notebook_path.is_file():
        errors.append(f"Co-located notebook not found: {notebook_path}")
    else:
        try:
            nb = json.loads(notebook_path.read_text(encoding="utf-8"))
            if not isinstance(nb.get("cells"), list) or not nb["cells"]:
                errors.append("Notebook has no cells.")
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid notebook JSON: {exc}")

    if meta.get("enable_gpu") is not True:
        errors.append("enable_gpu must be true")
    if meta.get("enable_internet") is not True:
        errors.append("enable_internet must be true")
    if meta.get("is_private") is not True:
        errors.append("Worker notebook must be private")
    if dataset_sources != ([] if adapter == "off" else [adapter]):
        errors.append("Worker must attach only the configured adapter dataset")

    return KaggleMetadataReport(
        valid=(len(errors) == 0),
        kernel_id=kernel_id,
        code_file=code_file,
        dataset_sources=dataset_sources,
        errors=errors,
    )


def _find_kaggle_cli() -> str:
    exe = shutil.which("kaggle")
    if not exe:
        raise FileNotFoundError("kaggle CLI executable not found on PATH.")
    return exe


def check_dataset_files(dataset_slug: str, *, timeout: int = 30) -> list[str]:
    """Query Kaggle CLI for files in a dataset."""
    exe = _find_kaggle_cli()
    proc = subprocess.run(
        [exe, "datasets", "files", dataset_slug],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"kaggle datasets files {dataset_slug} failed ({proc.returncode}): {proc.stderr.strip()}"
        )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return lines


def download_dataset(
    dataset_slug: str,
    dest_dir: Path | str,
    *,
    unzip: bool = True,
    timeout: int = 300,
) -> Path:
    """Download a Kaggle dataset into dest_dir via Kaggle CLI."""
    exe = _find_kaggle_cli()
    target = Path(dest_dir)
    target.mkdir(parents=True, exist_ok=True)
    cmd = [exe, "datasets", "download", "-d", dataset_slug, "-p", str(target)]
    if unzip:
        cmd.append("--unzip")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"kaggle datasets download {dataset_slug} failed ({proc.returncode}): {proc.stderr.strip()}"
        )
    return target


def sync_required_datasets(base_dir: Path | str) -> dict[str, Path]:
    """Download/sync both exam-ocr-datalake and exam-ocr-8b-model into base_dir."""
    root = Path(base_dir)
    return {
        DEFAULT_DATALAKE_SLUG: download_dataset(
            DEFAULT_DATALAKE_SLUG, root / "exam-ocr-datalake"
        ),
        DEFAULT_MODEL_SLUG: download_dataset(
            DEFAULT_MODEL_SLUG, root / "exam-ocr-8b-model"
        ),
    }


def push_worker_kernel(kaggle_dir: Path | str = DEFAULT_KAGGLE_DIR) -> str:
    """Validate metadata and push worker kernel via `kaggle kernels push`."""
    report = validate_kaggle_metadata(kaggle_dir)
    if not report.valid:
        raise ValueError(f"Invalid Kaggle worker metadata: {report.errors}")
    exe = _find_kaggle_cli()
    proc = subprocess.run(
        [exe, "kernels", "push", "-p", str(Path(kaggle_dir))],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"kaggle kernels push failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaggle dataset & worker kernel sync utility.")
    parser.add_argument("--validate", action="store_true", help="Validate worker/kaggle metadata.")
    parser.add_argument("--check-datasets", action="store_true", help="Verify Kaggle datasets via CLI.")
    parser.add_argument("--sync-dir", type=Path, help="Download datasets to directory.")
    args = parser.parse_args()

    if args.validate or (not args.check_datasets and not args.sync_dir):
        report = validate_kaggle_metadata()
        print(json.dumps(report.__dict__, indent=2))
        if not report.valid:
            raise SystemExit(1)

    if args.check_datasets:
        for slug in (DEFAULT_DATALAKE_SLUG, DEFAULT_MODEL_SLUG):
            lines = check_dataset_files(slug)
            print(f"[{slug}] {len(lines)} output lines")

    if args.sync_dir:
        synced = sync_required_datasets(args.sync_dir)
        print({k: str(v) for k, v in synced.items()})


if __name__ == "__main__":
    main()


__all__ = [
    "DEFAULT_DATALAKE_SLUG",
    "DEFAULT_KAGGLE_DIR",
    "DEFAULT_MODEL_SLUG",
    "DEFAULT_WORKER_KERNEL_SLUG",
    "KaggleMetadataReport",
    "check_dataset_files",
    "download_dataset",
    "push_worker_kernel",
    "sync_required_datasets",
    "validate_kaggle_metadata",
]
