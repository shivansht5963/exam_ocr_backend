"""Bind an ephemeral bearer to a trusted Kaggle job. Never accept a digest from an HTTP caller."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
import re

from sqlalchemy import select, update

from backend.app.core.security import hash_token
from backend.app.db.models import Worker

logger = logging.getLogger(__name__)
KERNEL = "shivanshtiwari907/ml-lite-exam-worker"


@dataclass(frozen=True)
class SessionRun:
    version: int
    run_id: str


def fingerprint(events, run_id):
    """Use only a marker emitted by our bootstrap before any jobs or downloads."""
    prefix = "FOLIO_SESSION " + run_id + " "
    for index, event in enumerate(events):
        if index >= 120:
            break
        if event.get("stream_name") != "stdout":
            continue
        text = str(event.get("data", "")).strip()
        if text.startswith(prefix) and re.fullmatch(r"[a-f0-9]{64}", text[len(prefix):]):
            return text[len(prefix):]
    return None


def inspect_run(run, registered):
    from kaggle import api

    kernel = f"{KERNEL}/{run.version}"
    state = api.kernels_status(kernel).status.name
    if state != "RUNNING" or registered:
        return state, None
    events = api.kernels_logs_stream(kernel)
    try:
        digest = fingerprint(events, run.run_id)
    finally:
        events.close()
    # Reject logs fetched from a session that already ended.
    return api.kernels_status(kernel).status.name, digest


async def bind_or_retire(maker, cfg):
    """Release the DB connection during network requests. Guard against superseded launches."""
    identity = Worker.token_hash == (cfg.WORKER_TOKEN_HASH or hash_token(cfg.WORKER_TOKEN))
    live = Worker.run_until > datetime.now(timezone.utc)
    async with maker() as db:
        worker = await db.scalar(select(Worker).where(identity, live, Worker.is_active.is_(True)))
        if not worker or not worker.run_id or not worker.run_version or worker.run_version < 0:
            return 45
        run = SessionRun(worker.run_version, worker.run_id)
        worker_id = worker.id
        registered = bool(worker.run_digest)
    status, digest = await asyncio.to_thread(inspect_run, run, registered)
    if status == "QUEUED":
        return 18
    if status == "RUNNING":
        if registered or not digest:
            return 45 if registered else 4
        change = dict(run_digest=digest, run_until=datetime.now(timezone.utc) + timedelta(seconds=cfg.OCR_RUN_SECONDS))
    elif status in {"COMPLETE", "ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED"}:
        change = dict(run_exam_id=None, run_version=None, run_id=None, run_digest=None, run_until=None)
    else:
        return 10
    async with maker() as db:
        stmt = update(Worker).where(identity, Worker.id == worker_id, Worker.is_active.is_(True),
            Worker.run_version == run.version, Worker.run_id == run.run_id,
            Worker.run_until > datetime.now(timezone.utc))
        if status == "RUNNING":
            stmt = stmt.where(Worker.run_digest.is_(None))
        result = await db.execute(stmt.values(**change))
        await db.commit()
        if result.rowcount:
            logger.info("Folio session %s for version %d", "bound" if status == "RUNNING" else "retired", run.version)
    return 30


async def monitor(maker, cfg):
    while True:
        try:
            delay = await bind_or_retire(maker, cfg)
        except (Exception, SystemExit) as exc:
            logger.warning("Folio session check deferred (%s)", type(exc).__name__)
            delay = 10
        await asyncio.sleep(delay)
