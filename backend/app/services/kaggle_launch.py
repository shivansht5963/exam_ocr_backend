"""Launch the fixed private worker, never accepting notebook code or URLs from a client."""
from __future__ import annotations

import asyncio
import json
import re
import shutil
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import select

from backend.app.core.errors import AppError
from backend.app.core.security import hash_token
from backend.app.db.models import AuditLog, Worker
from backend.app.services.audit_service import write_audit_log
from backend.app.services.job_service import get_ai_status

KERNEL = "shivanshtiwari907/ml-lite-exam-worker"
FOLDER = Path(__file__).resolve().parents[3] / "worker/kaggle"
ACTIVE = {"QUEUED", "RUNNING", "CANCEL_REQUESTED"}
PENDING = "Kaggle is already starting or running. Watch the queue for updates."


def launch(revision: str) -> str:
    from kaggle import api

    state = api.kernels_status(KERNEL).status.name
    if state in ACTIVE:
        return PENDING
    if state not in {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "NEW_SCRIPT"}:
        raise ValueError("Unexpected notebook state")
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        shutil.copytree(FOLDER, folder, dirs_exist_ok=True)
        meta = json.loads((folder / "kernel-metadata.json").read_text())
        if meta["id"] != KERNEL or meta["is_private"] is not True or meta["enable_gpu"] is not True:
            raise ValueError("Invalid worker metadata")
        if revision:
            if not re.fullmatch("[0-9a-f]{40}", revision):
                raise ValueError("Invalid deployment revision")
            notebook = folder / meta["code_file"]
            nb = json.loads(notebook.read_text())
            for cell in nb["cells"]:
                cell["source"] = [line.replace('checkout("exam_ocr_backend", "main")',
                    f'checkout("exam_ocr_backend", "{revision}")') for line in cell["source"]]
            notebook.write_text(json.dumps(nb))
        result = api.kernels_push(work, timeout="7200", acc="NvidiaTeslaT4")
        if not result or result.error or result.invalidDatasetSources:
            raise RuntimeError("Notebook launch failed")
    return "Kaggle accepted the GPU run. The worker will connect after setup."


async def start(db, principal, settings, request_id):
    if not settings.KAGGLE_LAUNCH_ENABLED:
        raise AppError(503, "KAGGLE_DISABLED", "Kaggle launch is not configured on this server.")
    if settings.ENVIRONMENT.lower() in {"prod", "production"} and not settings.kaggle_token_configured:
        raise AppError(503, "KAGGLE_DISABLED", "Ask the administrator to configure Kaggle access on the API server.")
    school = principal.school_id
    worker = await db.scalar(select(Worker).where(
        Worker.school_id == school, Worker.is_active.is_(True),
        Worker.token_hash == (settings.WORKER_TOKEN_HASH or hash_token(settings.WORKER_TOKEN)),
    ).with_for_update())
    if not worker:
        raise AppError(403, "NO_WORKER", "No Kaggle worker is linked to this school.")
    status = await get_ai_status(db, school_id=school, settings=settings)
    if not status["queue_depth"]:
        raise AppError(409, "QUEUE_EMPTY", "There are no queued jobs.")
    if status["workers_online"]:
        return "A worker is already online."
    recent = await db.scalar(select(AuditLog.action).where(
        AuditLog.school_id == school, AuditLog.action.in_(("KAGGLE_START", "KAGGLE_START_FAILED")),
        AuditLog.created_at >= datetime.now(timezone.utc) - timedelta(minutes=3),
    ).order_by(AuditLog.created_at.desc()).limit(1))
    if recent == "KAGGLE_START":
        return PENDING
    worker_id = worker.id

    async def record(action):
        await write_audit_log(db, school_id=school, actor_id=principal.teacher_id,
            actor_type="TEACHER", action=action, resource_type="workers",
            resource_id=worker_id, request_id=request_id)

    await record("KAGGLE_START")
    # Release the worker row before network I/O. A concurrent request sees the reservation.
    await db.commit()
    try:
        return await asyncio.wait_for(asyncio.to_thread(launch, settings.RAILWAY_GIT_COMMIT_SHA), 50)
    except asyncio.TimeoutError:
        # The background thread can still succeed. Keep its reservation.
        raise AppError(503, "KAGGLE_UNAVAILABLE",
                       "Could not confirm the Kaggle run. Check its status and retry in three minutes.",
                       retryable=True, retry_after_seconds=180) from None
    except (Exception, SystemExit):
        await record("KAGGLE_START_FAILED")
        await db.commit()
        raise AppError(503, "KAGGLE_UNAVAILABLE",
                       "Kaggle launch failed. Check worker access and GPU quota before retrying.",
                       retryable=True) from None
