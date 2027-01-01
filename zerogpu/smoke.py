"""Spend at most one manual call on the pinned synthetic page. Never submit student files."""
import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

from gradio_client import Client, handle_file
from huggingface_hub import HfApi, get_token


def check(repo_id, page, reference):
    cfg = json.loads((Path(__file__).parent / "space/model.json").read_text())
    if hashlib.sha256(page.read_bytes()).hexdigest() != cfg["sample_sha256"]:
        raise ValueError("Only the synthetic science sample is authorized")
    token = get_token()
    if not token:
        raise RuntimeError("Run hf auth login first")
    info = HfApi(token=token).space_info(repo_id)
    if not info.private or info.runtime.stage != "RUNNING" or info.runtime.hardware != "zero-a10g":
        raise RuntimeError("Expected a running, private ZeroGPU Space")
    if info.runtime.raw.get("sha") != info.sha:
        raise RuntimeError("The latest Space commit has not started yet")
    client = Client(repo_id, token=token, verbose=False, analytics_enabled=False)
    started = monotonic()
    text, summary, stats = client.predict(handle_file(str(page)), api_name="/transcribe")
    exact = " ".join(text.split()) == " ".join(reference.split())
    adapter = cfg["adapter"] + "@" + cfg["adapter_sha256"][:24]
    print(json.dumps({"elapsed": round(monotonic() - started, 2), "transcript": text,
                      "matches_after_whitespace_normalization": exact, "stats": stats}, indent=2))
    if not exact or stats["adapter"] != adapter or stats["base"] != cfg["base"] + "@" + cfg["revision"]:
        raise SystemExit("Review the transcript and model identity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_id")
    parser.add_argument("page", type=Path)
    args = parser.parse_args()
    check(args.repo_id, args.page,
          "Q1. Plants use sunlight, water and carbon dioxide to make glucose. Oxygen is released "
          "during photosynthesis. Q2. At sea level, water boils at 90 degrees Celsius and freezes at 0 degrees Celsius.")
