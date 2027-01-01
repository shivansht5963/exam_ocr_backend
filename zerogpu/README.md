# Folio on Hugging Face ZeroGPU

This is a standalone demo for the private Space. The browser and the authenticated Gradio API use the same handwriting model. The Space has no Railway access and never claims a school job. Keep both the Space and the adapter private.

## Reproduce the pilot

Use Python 3.12, the HF CLI, and gradio_client. Authenticate with `hf auth login`. Check the remaining GPU seconds with `hf spaces zero-gpu quota`. Create a new private Space only on free ZeroGPU hardware. For an existing Space check its privacy and hardware before uploading.

```sh
hf repos create "$SPACE" --type space --space-sdk gradio --private --flavor zero-a10g
hf spaces info "$SPACE" --expand private,runtime
```

From the backend checkout pass a new output directory outside the repository, the ML_exam_lite source directory, the V1 LoRA directory and the known synthetic page. The stage script copies only the approved files and checks the model and sample digests. Never upload after a verification failure.

```sh
python zerogpu/stage.py "$OUT" "$ML_LITE_PATH" "$ADAPTER_DIR" "$SAMPLE" &&
hf upload "$SPACE" "$OUT" . --repo-type space --exclude "**/__pycache__/**"
hf spaces wait "$SPACE" --timeout 15m
hf spaces logs "$SPACE" --tail 25
python zerogpu/smoke.py "$SPACE" "$SAMPLE"
```

The smoke check makes a real GPU request using only the allowlisted synthetic page. It checks the transcript after folding whitespace, including the deliberately incorrect 90 degrees, and verifies the returned model revisions. Each call uses the account's daily quota. Compare against the original sheet before drawing conclusions. This single sample cannot measure general handwriting accuracy.

To switch LoRA versions update the manifest in `space/model.json` and restage from the reviewed source files. A different model family or quantization may require loader changes. The deployed adapter and the sample are excluded from the Git checkout.
