"""Thread-safe VLM ModelManager with scoped adapter_disabled() and repetition retry.

Manages ``unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit`` +
``shivanshtiwari907/exam-ocr-8b-model`` LoRA adapter behind a single-task
``threading.Lock``.

- ``transcribe_handwriting``: uses OpenCV cleanup (``header_mask_ratio=0.0``)
  with LoRA enabled, checks empty / repetition > 1.08, and performs a single
  retry with raw resized crop if suspect.
- ``transcribe_printed_scan``: runs with ``adapter_disabled(model)`` so base
  Qwen3-VL handles printed question papers/scans cleanly without handwritten
  LoRA bias, and restores LoRA in ``finally`` even if inference raises.
- ``run_text_json``: runs base model with ``adapter_disabled(model)`` in
  text-only JSON mode for offline Groq fallback.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Union

from PIL import Image

from worker.ml_bridge import (
    DEFAULT_HEADER_MASK_RATIO,
    PREPROCESSING_VERSION,
    PROMPT_VERSION,
    get_handwriting_ocr_prompt,
    preprocess_image,
    resize_image_for_vlm,
)

from shared.ocr_profile import BASE_MODEL_ID, DEFAULT_ADAPTER_ID, OCRProfile

ANSWER_PROMPT = 'Read this handwritten answer crop. Return only JSON with keys "text" (exact retained handwriting with line breaks, including question and continuation labels), "crossed" (boolean, any clear cancellation), "diagram" (visible objects and directed edges, e.g. "cloud -> tree", or "" if none), "uncertain" (boolean). Exclude clearly cancelled writing. Keep underlines, minus signs and fraction content. If ambiguous retain readable text and set uncertain. Never complete, correct or grade the answer.'

REPETITION_RATIO_THRESHOLD = 1.08

PRINTED_SCAN_OCR_PROMPT = (
    "Transcribe ALL printed text, question numbers, subparts, marks, and instructions "
    "in this exam or question-bank page accurately. Preserve layout hierarchy and labels."
)


@dataclass
class OcrInferenceResult:
    raw_text: str
    warnings: list[str] = field(default_factory=list)
    duration_ms: int = 0
    retry_used: bool = False
    alternate_text: str | None = None
    model_revision: str = BASE_MODEL_ID
    adapter_revision: str | None = DEFAULT_ADAPTER_ID
    preprocessing_version: str = PREPROCESSING_VERSION
    prompt_version: str = PROMPT_VERSION


def compute_repetition_ratio(text: str) -> float:
    """Compute max n-gram repetition ratio (total / unique) for 8-word & 24-char windows."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return 0.0

    ratios: list[float] = [1.0]
    words = cleaned.split()
    if len(words) >= 8:
        word_8grams = [tuple(words[i : i + 8]) for i in range(len(words) - 7)]
        unique_8 = len(set(word_8grams))
        if unique_8 > 0:
            ratios.append(len(word_8grams) / float(unique_8))

    compact = re.sub(r"\s+", " ", cleaned)
    if len(compact) >= 48:
        char_24grams = [compact[i : i + 24] for i in range(len(compact) - 23)]
        unique_24 = len(set(char_24grams))
        if unique_24 > 0:
            ratios.append(len(char_24grams) / float(unique_24))

    return max(ratios)


def is_suspect_ocr_output(
    text: str,
    *,
    threshold: float = REPETITION_RATIO_THRESHOLD,
) -> tuple[bool, str | None]:
    """Return (is_suspect, reason) when output is empty or repetitive (> threshold)."""
    stripped = str(text or "").strip()
    if not stripped:
        return True, "empty_ocr_output"
    ratio = compute_repetition_ratio(stripped)
    if ratio > threshold:
        return True, f"repetition_ratio_{ratio:.3f}_gt_{threshold:.2f}"
    return False, None


@contextmanager
def adapter_disabled(model: Any) -> Iterator[None]:
    """Temporarily disable PEFT/Unsloth LoRA adapter and guarantee restoration in finally.

    Supports:
    - PEFT ``model.disable_adapter()`` returning a context manager
    - Imperative ``model.disable_adapter()`` paired with ``model.enable_adapter()``
    - PEFT ``model.disable_adapter_layers()`` / ``model.enable_adapter_layers()``
    """
    if model is None:
        yield
        return

    cm: Any = None
    used_disable_layers = False
    used_disable_method = False

    disable_fn = getattr(model, "disable_adapter", None)
    if callable(disable_fn):
        maybe_cm = disable_fn()
        if hasattr(maybe_cm, "__enter__") and hasattr(maybe_cm, "__exit__"):
            cm = maybe_cm
            cm.__enter__()
        else:
            used_disable_method = True
    elif callable(getattr(model, "disable_adapter_layers", None)):
        model.disable_adapter_layers()
        used_disable_layers = True

    try:
        yield
    finally:
        if cm is not None:
            cm.__exit__(*sys.exc_info())
        elif used_disable_method and callable(getattr(model, "enable_adapter", None)):
            model.enable_adapter()
        elif used_disable_layers and callable(getattr(model, "enable_adapter_layers", None)):
            model.enable_adapter_layers()


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating fenced markdown blocks."""
    cleaned = str(raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
        return {"result": parsed}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
            return {"result": parsed}
        raise


def _load_pil_image(image_input: Union[str, Path, Image.Image]) -> Image.Image:
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")
    with Image.open(Path(image_input)) as img:
        return img.convert("RGB")


class ModelManager:
    """Single-task locked VLM manager for Qwen3-VL-8B + exam-ocr-8b-model LoRA."""

    def __init__(
        self,
        *,
        base_model_id: str = BASE_MODEL_ID,
        adapter_id: str | None = DEFAULT_ADAPTER_ID,
        max_pixels: int = 896 * 896,
        max_new_tokens: int = 1024,
        model: Any = None,
        processor: Any = None,
        infer_fn: Callable[[Any, Any, Image.Image | None, str, int], str] | None = None,
    ) -> None:
        self.profile = None
        self.model_revision = base_model_id
        self.adapter_revision = adapter_id
        self.base_model_id = base_model_id
        self.adapter_id = adapter_id
        self.max_pixels = max_pixels
        self.max_new_tokens = max_new_tokens
        self._model = model
        self._processor = processor
        self._infer_fn = infer_fn
        self._lock = threading.Lock()

    @property
    def lock(self) -> threading.Lock:
        return self._lock

    @property
    def model(self) -> Any:
        return self._model

    @property
    def processor(self) -> Any:
        return self._processor

    @classmethod
    def from_env(cls):
        profile = OCRProfile.from_env()
        manager = cls(
            base_model_id=profile.OCR_BASE_MODEL,
            adapter_id=None if profile.OCR_ADAPTER_DATASET == "off" else profile.OCR_ADAPTER_DATASET,
            max_pixels=profile.OCR_MAX_PIXELS, max_new_tokens=profile.OCR_MAX_NEW_TOKENS,
        )
        manager.profile = profile
        if profile.OCR_BASE_REVISION:
            manager.model_revision += "@" + profile.OCR_BASE_REVISION
        return manager

    def _resolve_adapter_source(self, root=Path("/kaggle/input")) -> str | None:
        if not self.adapter_id:
            return None
        profile = self.profile
        if not profile and Path(self.adapter_id).is_dir():
            return self.adapter_id
        owner, slug = self.adapter_id.split("/")
        # Kaggle currently uses datasets/owner/slug or the legacy flat mount.
        mounts = [root / "datasets" / owner / slug, root / owner / slug, root / slug]
        dirs = [m for m in mounts if m.is_dir()]
        if not dirs and not profile and not root.exists():
            return self.adapter_id
        subdir = profile.OCR_ADAPTER_SUBDIR if profile else ""
        candidates = [m / subdir for m in dirs] if subdir else [
            p.parent for m in dirs for p in m.rglob("adapter_model.safetensors")]
        dirs = [d for d in candidates if (d / "adapter_config.json").is_file()
                and (d / "adapter_model.safetensors").is_file()]
        if len(dirs) != 1:
            raise ValueError("Expected exactly one mounted adapter. Check OCR_ADAPTER_DATASET and OCR_ADAPTER_SUBDIR.")
        folder = dirs[0]
        config = json.loads((folder / "adapter_config.json").read_text())
        if config.get("base_model_name_or_path") != self.base_model_id:
            raise ValueError("LoRA base does not match OCR_BASE_MODEL.")
        digest = hashlib.sha256()
        with (folder / "adapter_model.safetensors").open("rb") as f:
            for chunk in iter(lambda: f.read(1048576), b""):
                digest.update(chunk)
        if profile and profile.OCR_ADAPTER_SHA256 and digest.hexdigest() != profile.OCR_ADAPTER_SHA256:
            raise ValueError("Adapter checksum mismatch.")
        self.adapter_revision = self.adapter_id + "@" + digest.hexdigest()[:24]
        return str(folder)

    def ensure_loaded(self) -> tuple[Any, Any]:
        """Lazy-load base Qwen3-VL-8B model and optional LoRA adapter on first GPU call."""
        if self._model is not None:
            return self._model, self._processor

        cached = os.environ.get("FOLIO_LOCAL_WEIGHTS")
        adapter_src = self._resolve_adapter_source()
        if cached:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
            config = json.loads((Path(cached) / "config.json").read_text())
            quant = config.get("quantization_config", {})
            if self.profile and bool(quant.get("load_in_4bit")) != self.profile.OCR_LOAD_4BIT:
                raise ValueError("Cached quantization does not match OCR_LOAD_4BIT")
            kwargs = {}
            if quant.get("load_in_4bit"):
                kwargs["quantization_config"] = BitsAndBytesConfig.from_dict(
                    {**quant, "bnb_4bit_compute_dtype": "float16"})
            processor = AutoProcessor.from_pretrained(cached, local_files_only=True, trust_remote_code=False)
            model = AutoModelForImageTextToText.from_pretrained(
                cached, local_files_only=True, trust_remote_code=False,
                device_map={"": 0}, dtype=torch.float16, **kwargs)
        else:
            from unsloth import FastVisionModel
            model, processor = FastVisionModel.from_pretrained(
                self.base_model_id,
                load_in_4bit=self.profile.OCR_LOAD_4BIT if self.profile else True,
                **({"revision": self.profile.OCR_BASE_REVISION}
                   if self.profile and self.profile.OCR_BASE_REVISION else {}),
                use_gradient_checkpointing=False,
            )
        if adapter_src:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_src)
        if cached:
            model.eval()
        else:
            FastVisionModel.for_inference(model)
        self._model = model
        self._processor = processor
        return self._model, self._processor

    def _generate(
        self,
        *,
        image: Image.Image | None,
        prompt: str,
        max_new_tokens: int | None = None,
    ) -> str:
        tokens = max_new_tokens or self.max_new_tokens
        if self._infer_fn is not None:
            return str(self._infer_fn(self._model, self._processor, image, prompt, tokens))

        model, processor = self.ensure_loaded()
        if hasattr(model, "generate_text") and callable(model.generate_text):
            return str(model.generate_text(image=image, prompt=prompt, max_new_tokens=tokens))

        import torch  # type: ignore[import-not-found]

        content: list[dict[str, Any]] = []
        if image is not None:
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]

        input_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(
            text=[input_text],
            images=[image] if image is not None else None,
            return_tensors="pt",
        )
        device = getattr(model, "device", "cuda" if torch.cuda.is_available() else "cpu")
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=tokens,
                do_sample=False,
            )
        input_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[:, input_len:]
        decoded = processor.batch_decode(generated_ids, skip_special_tokens=True)
        return str(decoded[0] if decoded else "").strip()

    def read_answer(self, path: Path) -> OcrInferenceResult:
        """Read original ink. Never treat invalid JSON or model commentary as an answer."""
        start = time.perf_counter()
        raw = _load_pil_image(path)
        image = resize_image_for_vlm(raw, max_pixels=self.max_pixels)
        with self._lock:
            output = self._generate(image=image, prompt=ANSWER_PROMPT)
        try:
            def unique_fields(pairs):
                result = dict(pairs)
                if len(result) != len(pairs):
                    raise ValueError("Duplicate fields")
                return result

            obj = json.loads(output, object_pairs_hook=unique_fields)
            schema = {"text": str, "crossed": bool, "diagram": str, "uncertain": bool}
            if (not isinstance(obj, dict) or obj.keys() != schema.keys()
                    or any(type(obj[k]) is not t for k, t in schema.items())
                    or len(obj["diagram"]) > 512):
                raise ValueError("Invalid answer structure")
        except (ValueError, RecursionError):
            return OcrInferenceResult(raw_text="", warnings=["invalid_read"],
                                      duration_ms=int(1000 * (time.perf_counter()-start)))
        warnings = []
        if obj["crossed"]:
            warnings.append("crossed")
        if obj["diagram"].strip():
            warnings.append("diagram=" + " ".join(obj["diagram"].split()))
        if obj["uncertain"] or not obj["text"].strip() or is_suspect_ocr_output(obj["text"])[0]:
            warnings.append("uncertain")
        return OcrInferenceResult(raw_text=obj["text"], warnings=warnings,
                                  duration_ms=int(1000 * (time.perf_counter()-start)))

    def transcribe_handwriting(
        self,
        image_input: Union[str, Path, Image.Image],
        *,
        prompt: str | None = None,
        header_mask_ratio: float = DEFAULT_HEADER_MASK_RATIO,
        preprocess_enabled: bool = True,
    ) -> OcrInferenceResult:
        """Transcribe handwritten student answer with LoRA enabled and single repetition retry."""
        start = time.perf_counter()
        effective_prompt = prompt or get_handwriting_ocr_prompt()
        raw_pil = _load_pil_image(image_input)
        warnings: list[str] = []

        # Force header_mask_ratio=0.0 default per spec unless caller explicitly verified
        safe_mask = 0.0 if header_mask_ratio == 0.0 else float(header_mask_ratio)
        if preprocess_enabled:
            try:
                cleaned_pil = preprocess_image(
                    raw_pil,
                    header_mask_ratio=safe_mask,
                    verified_header_mask=(safe_mask != 0.0),
                )
            except FileNotFoundError:
                cleaned_pil = raw_pil
                warnings.append("ml_lite_unavailable_used_raw_crop")
        else:
            cleaned_pil = raw_pil

        try:
            vlm_img = resize_image_for_vlm(cleaned_pil, max_pixels=self.max_pixels)
        except FileNotFoundError:
            vlm_img = cleaned_pil

        with self._lock:
            primary_text = self._generate(image=vlm_img, prompt=effective_prompt)
            suspect, reason = is_suspect_ocr_output(primary_text)
            retry_used = False
            alternate_text: str | None = None

            if suspect:
                retry_used = True
                if reason:
                    warnings.append(f"primary_retry_triggered:{reason}")
                # Retry once with raw crop (no shadow/warp alteration)
                try:
                    raw_vlm = resize_image_for_vlm(raw_pil, max_pixels=self.max_pixels)
                except FileNotFoundError:
                    raw_vlm = raw_pil
                retry_text = self._generate(image=raw_vlm, prompt=effective_prompt)
                retry_suspect, retry_reason = is_suspect_ocr_output(retry_text)
                if not retry_suspect:
                    alternate_text = primary_text
                    primary_text = retry_text
                else:
                    alternate_text = retry_text
                    if retry_reason:
                        warnings.append(f"retry_still_suspect:{retry_reason}")

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        return OcrInferenceResult(
            raw_text=primary_text.strip(),
            warnings=warnings,
            duration_ms=elapsed_ms,
            retry_used=retry_used,
            alternate_text=alternate_text.strip() if alternate_text is not None else None,
            model_revision=self.model_revision,
            adapter_revision=self.adapter_revision,
            preprocessing_version=PREPROCESSING_VERSION,
            prompt_version=PROMPT_VERSION,
        )

    def transcribe_printed_scan(
        self,
        image_input: Union[str, Path, Image.Image],
        *,
        prompt: str | None = None,
    ) -> OcrInferenceResult:
        """Transcribe printed exam/question-bank scan with LoRA adapter disabled."""
        start = time.perf_counter()
        raw_pil = _load_pil_image(image_input)
        try:
            vlm_img = resize_image_for_vlm(raw_pil, max_pixels=self.max_pixels)
        except FileNotFoundError:
            vlm_img = raw_pil

        effective_prompt = prompt or PRINTED_SCAN_OCR_PROMPT
        with self._lock:
            if self._infer_fn is None:
                self.ensure_loaded()
            with adapter_disabled(self._model):
                text = self._generate(image=vlm_img, prompt=effective_prompt)

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        return OcrInferenceResult(
            raw_text=text.strip(),
            warnings=[],
            duration_ms=elapsed_ms,
            retry_used=False,
            alternate_text=None,
            model_revision=self.model_revision,
            adapter_revision=None,
            preprocessing_version="raw_resized_v1",
            prompt_version="printed_scan_v1",
        )

    def run_text_json(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
        validator: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run base model with adapter disabled in text-only JSON mode, retrying malformed output once."""
        last_error: Exception | None = None
        current_prompt = prompt
        for attempt in range(2):
            with self._lock:
                if self._infer_fn is None:
                    self.ensure_loaded()
                with adapter_disabled(self._model):
                    raw_text = self._generate(
                        image=None,
                        prompt=current_prompt,
                        max_new_tokens=max_new_tokens,
                    )
            try:
                parsed = _extract_json_object(raw_text)
                if validator is not None:
                    return validator(parsed)
                return parsed
            except Exception as exc:
                last_error = exc
                if attempt == 0:
                    current_prompt = (
                        f"{prompt}\n\n"
                        f"Your previous output could not be parsed/validated ({type(exc).__name__}: {exc}). "
                        "Reply ONLY with a single raw JSON object strictly conforming to the required schema, "
                        "with zero markdown fences or commentary."
                    )
                    continue
                raise ValueError(f"Malformed model JSON output after retry: {last_error}") from last_error
        raise ValueError(f"Malformed model JSON output: {last_error}")


__all__ = [
    "BASE_MODEL_ID",
    "DEFAULT_ADAPTER_ID",
    "ModelManager",
    "OcrInferenceResult",
    "PRINTED_SCAN_OCR_PROMPT",
    "REPETITION_RATIO_THRESHOLD",
    "adapter_disabled",
    "compute_repetition_ratio",
    "is_suspect_ocr_output",
]
