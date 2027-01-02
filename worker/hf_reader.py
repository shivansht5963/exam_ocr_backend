"""Folio private Space adapter. One client and a bounded crop cache per exam run."""
import hashlib
import time
from pathlib import Path

from gradio_client import Client, handle_file
from huggingface_hub import HfApi
from PIL import Image, ImageOps

from worker.cpu_verifier import WorkerTaskError
from worker.ink_review import review_ink
from worker.model_manager import OcrInferenceResult


class SpaceReader:
    review_ink = staticmethod(review_ink)

    def __init__(self, cfg):
        self.cfg = cfg
        self.api = HfApi(token=cfg.HF_TOKEN)
        self.client = None
        self.paused = None
        self.calls = 0
        self.cache = {}
        self.base_model_id = self.model_revision = cfg.OCR_BASE_MODEL
        self.adapter_id = self.adapter_revision = cfg.OCR_ADAPTER_DATASET
        self.until = time.monotonic() + 900

    def pause(self, code):
        self.paused = code
        raise WorkerTaskError(code, "Private OCR paused. The page is saved.", retryable=True)

    def _connect(self):
        info = self.api.space_info(self.cfg.HF_SPACE_ID)
        runtime = info.runtime
        if (not info.private or runtime is None or info.sdk != "gradio"
                or (runtime.hardware or runtime.requested_hardware) != "zero-a10g"
                or runtime.requested_hardware not in ("zero-a10g", None)):
            self.pause("HF_PAUSED")
        if self.client is None:
            self.client = Client(self.cfg.HF_SPACE_ID, token=self.cfg.HF_TOKEN,
                                 verbose=False, analytics_enabled=False, download_files=False,
                                 httpx_kwargs={"timeout": self.cfg.HF_OCR_TIMEOUT})

    def transcribe_handwriting(self, path):
        path = Path(path)
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest in self.cache:
            return self.cache[digest]
        if self.calls >= self.cfg.HF_MAX_CALLS or time.monotonic() > self.until:
            self.pause("HF_LIMIT")
        try:
            if self.api.get_zero_gpu_quota().remaining < self.cfg.HF_MIN_SECONDS:
                self.pause("HF_QUOTA")
            self._connect()
            # Re-encode only the pixels under a generic filename. No EXIF, school
            # identifiers, object URLs or teacher keys go to the Space.
            clean = path.parent / "page.png"
            with Image.open(path) as image:
                rgb = ImageOps.exif_transpose(image).convert("RGB")
                rgb.thumbnail((2400, 2400))
                rgb.info.clear()
                rgb.save(clean, "PNG")
            self.calls += 1
            job = self.client.submit(handle_file(str(clean)), api_name="/transcribe")
            text, _, meta = job.result(timeout=self.cfg.HF_OCR_TIMEOUT)
            base, adapter = meta["base"], meta["adapter"]
            if (base.split("@")[0] != self.base_model_id or not meta.get("gpu")
                    or not isinstance(text, str) or not isinstance(meta["warnings"], list)
                    or not base.endswith("@" + (self.cfg.OCR_BASE_REVISION or self.cfg.HF_BASE_REVISION))
                    or not adapter.endswith("@" + (self.cfg.OCR_ADAPTER_SHA256 or self.cfg.HF_ADAPTER_SHA256)[:24])):
                self.pause("HF_PAUSED")
            self.model_revision, self.adapter_revision = base, adapter
            warnings = [str(w)[:128] for w in meta["warnings"][:8]]
            if not text.strip() or warnings:
                warnings.append("review:1:verify handwriting against scan")
            result = OcrInferenceResult(raw_text=text, duration_ms=int(float(meta["seconds"])*1000),
                retry_used=bool(meta["retry"]), warnings=warnings, model_revision=base, adapter_revision=adapter)
            self.cache[digest] = result
            return result
        except WorkerTaskError:
            raise
        except Exception as exc:
            # Never persist raw provider messages, URLs, input or headers in job errors.
            self.pause("HF_QUOTA" if "quota" in str(exc).lower() else "HF_PAUSED")

    def close(self):
        self.cache.clear()
        if self.client is not None and hasattr(self.client, "close"):
            self.client.close()
