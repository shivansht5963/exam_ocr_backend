"""Single-page handwriting pilot. No school API, no grading and no CPU fallback."""
import spaces  # must precede every CUDA-aware library

import os
from pathlib import Path

import gradio as gr
import torch
from PIL import Image, ImageOps
from peft import PeftModel
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

from verify import verify
from worker.model_manager import ModelManager

ROOT = Path(__file__).resolve().parent
os.environ["ML_LITE_PATH"] = str(ROOT / "ml")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
cfg = verify(ROOT)
sample = str(ROOT / "science.jpg")
source = dict(revision=cfg["revision"], trust_remote_code=False)
processor = AutoProcessor.from_pretrained(cfg["base"], **source)
config = AutoConfig.from_pretrained(cfg["base"], **source)
quant = config.quantization_config
if hasattr(quant, "to_dict"):
    quant = quant.to_dict()
if not quant.get("load_in_4bit"):
    raise ValueError("Expected the pinned 4-bit Folio checkpoint")
# This checkpoint stores NF4 weights only in the language layers. Transformers
# 5 matches module paths, so the abbreviated "visual" exclusion misses deepstack.
quant["llm_int8_skip_modules"] = [*quant["llm_int8_skip_modules"], "model.visual"]
config.quantization_config = quant
base = AutoModelForImageTextToText.from_pretrained(
    cfg["base"], **source, dtype=torch.bfloat16, device_map="cuda",
    config=config, attn_implementation="sdpa",
)
# Deserialize on the host before the first GPU reservation. PEFT copies into the
# base layers on ZeroGPU's emulated device. Inference must still run on CUDA.
model = PeftModel.from_pretrained(
    base, str(ROOT / "adapter"), is_trainable=False, torch_device="cpu",
).eval()
reader = ModelManager(
    model=model, processor=processor, base_model_id=cfg["base"], adapter_id=cfg["adapter"],
    max_pixels=cfg["max_pixels"], max_new_tokens=cfg["max_new_tokens"],
)
reader.model_revision += "@" + cfg["revision"]
reader.adapter_revision += "@" + cfg["adapter_sha256"][:24]


@spaces.GPU(duration=90)
def transcribe(page: Image.Image):
    """Transcribe one anonymized handwritten page with Folio's trained LoRA."""
    if page is None:
        raise gr.Error("Choose a page or load the sample first.")
    if (not torch.cuda.is_available() or model.device.type != "cuda"
            or not any("lora_A" in name and param.is_cuda for name, param in model.named_parameters())):
        raise gr.Error("The GPU is unavailable. Try again when a slot opens.")
    image = ImageOps.exif_transpose(page).convert("RGB")
    image.thumbnail((3000, 3000))
    result = reader.transcribe_handwriting(image)
    stats = {
        "seconds": round(result.duration_ms / 1000, 2),
        "words": len(result.raw_text.split()),
        "retry": result.retry_used,
        "warnings": result.warnings,
        "adapter": result.adapter_revision,
        "base": result.model_revision,
        "gpu": torch.cuda.get_device_name(),
    }
    note = "Check the original carefully. The first reading was uncertain." if result.warnings else "Compare names, numbers and units with the page."
    return result.raw_text, f"{stats['words']} words · {stats['seconds']} s  —  {note}", stats


CSS = """
.gradio-container {max-width: 1100px !important; margin: 0 auto !important}
#banner {background: #102f35; color: #f6fcf9; border-radius: 20px; padding: 26px 30px; margin: 10px 0}
#banner .brand {font: 700 13px system-ui; letter-spacing: 2px; color: #9de7c4}
#banner h1 {font: 600 clamp(27px,4.2vw,42px)/1.15 system-ui; margin: 14px 0 9px; color: #ffffff}
#banner p {font-size: 15px; color: #dfefe8; margin: 0}
#read {background: #08745e; border: none; color: white; font-weight: 650; min-height: 48px}
#copy textarea {font: 19px/1.6 Georgia, serif !important}
#note {font-size: 14px; padding: 6px 0}
"""
with gr.Blocks(title="Folio · Handwriting Lab", delete_cache=(600, 600), analytics_enabled=False) as demo:
    gr.HTML("""<section id="banner"><div class="brand">FOLIO &nbsp; / &nbsp; HANDWRITING LAB</div>
        <h1>Read an answer sheet</h1>
        <p>Try the science sample or upload one anonymous page. Compare the transcript before grading.</p></section>""")
    with gr.Row(equal_height=False):
        with gr.Column(min_width=285):
            page = gr.Image(value=sample, type="pil", image_mode="RGB", format="png",
                            label="Answer sheet", height=420, sources=["upload", "clipboard"])
            run = gr.Button("Transcribe page", variant="primary", elem_id="read")
            gr.Examples([[sample]], inputs=[page], cache_examples=False, label="Load the science sample")
        with gr.Column(min_width=285):
            text = gr.Textbox(label="Transcript", interactive=False, lines=14, max_lines=23,
                              buttons=["copy"], elem_id="copy",
                              placeholder="Select Transcribe page to read the handwriting.")
            note = gr.Markdown("The model preserves spelling and factual errors. It does not assign marks.", elem_id="note")
            with gr.Accordion("Model and timing", open=False):
                stats = gr.JSON(label="Run details")
    page.change(lambda: ("", "Ready for a new reading.", None), outputs=[text, note, stats],
                queue=False, api_visibility="private")
    run.click(transcribe, inputs=[page], outputs=[text, note, stats], api_name="transcribe",
              concurrency_limit=1)
    gr.Markdown("**Qwen3-VL-8B · Folio LoRA** &nbsp; · &nbsp; Shared ZeroGPU capacity. Uploads are cached temporarily.")

if __name__ == "__main__":
    demo.queue(max_size=3).launch(css=CSS, theme=gr.themes.Soft(primary_hue="teal"),
                                  max_file_size="12mb", blocked_paths=[str(ROOT / "adapter")])
