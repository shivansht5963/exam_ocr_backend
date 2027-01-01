# Folio Modal pilot

This branch is opt-in. An empty `MODAL_PILOT_URL` preserves the existing Kaggle path. Deploying this branch alone does not enable Modal.

## Before a run

Use a workspace authorized for a T4. Check [Modal budgets](https://modal.com/docs/guide/budgets) and the current credit balance. Keep the workspace spend limit at zero for credit-only use if the dashboard allows it. The usage limit applies before credits. A timeout or a container limit alone cannot guarantee a billing cap. Image builds, downloads and cold starts also consume resources.

Use a private checkout of the ML repository and the two verified V1 adapter files. Set `ML_LITE_PATH` to the folder containing the preprocessing helpers and `FOLIO_ADAPTER_DIR` to the adapter folder. The Modal CLI uses its own authenticated profile. Do not copy Modal API credentials to Railway. The runner stages an explicit file list and pins the quantized base revision. A model change requires updating the model identifiers and digests in engine.py and rerunning the synthetic check.

## Synthetic validation

From the backend repository with Modal SDK 1.7.1 installed, run the following once with the original synthetic handwriting JPEG.

```sh
modal run -m modal_pilot.engine --fixture "$FOLIO_SYNTHETIC_JPEG"
```

The image digest must match. Confirm the T4 identity, adapter revision, two answers, the student's deliberately wrong boiling point of 90 degrees and the freezing point of 0 degrees. This path never claims a job. A successful build alone does not verify GPU eligibility or inference.

## Direct trigger after validation

1. Deploy the backend branch with the pilot disabled. Verify backend health and deploy the authenticated trigger with `modal deploy -m modal_pilot.gateway`.
2. Configure a dedicated Modal proxy key and secret as `MODAL_PROXY_KEY` and `MODAL_PROXY_SECRET` in Railway. Set `MODAL_PILOT_EXAM_ID` to one authorized synthetic exam UUID. Set `MODAL_PILOT_URL` to the HTTPS Modal trigger URL in the same change. Do not use a general API token. A partial configuration with an active URL blocks dispatch.
3. Queue an ordinary-paper synthetic submission and use Start Processing. This switch restricts even school-wide button presses to the selected exam and replaces the normal launcher while enabled. Some existing clients still use Kaggle labels. Verify the transcript and teacher review in the app.
4. After the run, confirm the GPU scaled down, disable the URL, remove pilot credentials and revoke the proxy token. Keep the audit entry. A second pilot requires a separate budget decision.

The API locks the worker, records one reservation before sending the request, then sends a 13-minute scoped credential. Modal validates it against Railway and reserves a single GPU launch. A timeout consumes the reservation. Inspect the run before taking further action. The T4 claims only mapping and handwriting jobs, stops after an idle poll or up to 20 claims, and has a 420-second execution timeout. No automatic retry is configured. Grading and release remain separate.
