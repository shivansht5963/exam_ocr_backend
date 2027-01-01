---
title: Folio Handwriting Lab
emoji: ✍️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
short_description: Check handwritten answers against a verbatim transcript
startup_duration_timeout: 45m
---

# Folio Handwriting Lab

Private ZeroGPU demo for one handwritten page at a time. Use the included synthetic sheet or upload an anonymized page. Keep this repository private because it contains the trained adapter. Gradio temporarily caches uploads.

The sample includes a factual error. Compare the numbers and wording with the original before using a transcript. This demo does not assign marks or send results to a school account. The authenticated Gradio endpoint is `/transcribe`.
