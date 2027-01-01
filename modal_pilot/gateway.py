"""Small authenticated HTTPS trigger. The T4 has no public endpoint."""
import modal

from modal_pilot.engine import ORIGIN, app, process
from modal_pilot.dispatch import dispatch

guard = modal.Dict.from_name("folio-ocr-pilot-guard-v1", create_if_missing=True)
web = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]>=0.115,<1", "httpx==0.28.1")


@app.function(image=web, min_containers=0, max_containers=1, timeout=30)
@modal.fastapi_endpoint(method="POST", requires_proxy_auth=True)
def start(payload: dict):
    return dispatch(payload, ORIGIN, guard, process)
