"""Private Kaggle batches with a durable PostgreSQL write buffer.

Only opaque ciphertext goes to Kaggle. The database holds independent keys,
so purging a media row can revoke one object inside a shared immutable batch.
"""
import asyncio
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

import psycopg
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from backend.app.core.errors import AppError
from backend.app.services.storage_service import LocalObjectStorageBackend, STREAM_CHUNK_BYTES

logger = logging.getLogger(__name__)


class KaggleStorage(LocalObjectStorageBackend):
    def __init__(self, cfg):
        super().__init__(cfg.LOCAL_STORAGE_DIR, cfg.STORAGE_SIGNING_SECRET, cfg.PUBLIC_BASE_URL, "kaggle")
        self.dsn = cfg.DATABASE_URL.replace("postgresql+asyncpg://", "postgresql://", 1)

    def connect(self):
        return psycopg.connect(self.dsn, connect_timeout=5)

    def put_bytes(self, key, data, content_type="application/octet-stream"):
        self.resolve_safe(key)
        prefix, parent, *_ = key.split("/")
        secret = AESGCM.generate_key(bit_length=256)
        nonce = os.urandom(12)
        encrypted = nonce + AESGCM(secret).encrypt(nonce, data, key.encode())
        with self.connect() as db:
            if prefix == "staging":
                media = db.execute("SELECT school_id FROM media_objects WHERE id=%s AND staging_key=%s "
                                   "AND lifecycle_state='PENDING_PUT'", (UUID(parent), key)).fetchone()
                if not media:
                    raise AppError(409, "INVALID_UPLOAD", "The upload has already been sealed.")
                school = media[0]
            elif prefix in {"final", "cleaned"}:
                school = UUID(parent)
            else:
                raise AppError(403, "INVALID_STORAGE_PATH", "Unsupported object path.")
            db.execute("""INSERT INTO media_blobs
                (id,school_id,object_key,encryption_key,ciphertext,created_at)
                VALUES (%s,%s,%s,%s,%s,now()) ON CONFLICT (object_key) DO UPDATE SET
                id=excluded.id, encryption_key=excluded.encryption_key, ciphertext=excluded.ciphertext,
                dataset=NULL, created_at=now()""", (uuid4(), school, key, secret, encrypted))

    def get_bytes(self, key):
        with self.connect() as db:
            row = db.execute("SELECT id,encryption_key,ciphertext,dataset FROM media_blobs WHERE object_key=%s",
                             (key,)).fetchone()
        if not row:
            raise AppError(404, "STORAGE_OBJECT_NOT_FOUND", "Object unavailable.")
        blob_id, secret, body, dataset = row
        if body is None:
            try:
                from kaggle import api
                with TemporaryDirectory() as path:
                    name = f"{blob_id}.bin"
                    api.dataset_download_file(dataset, name, path=path, quiet=True, unzip=True)
                    body = (Path(path) / name).read_bytes()
            except (Exception, SystemExit):
                raise AppError(503, "ARCHIVE_UNAVAILABLE", "Kaggle storage unavailable.", retryable=True) from None
        return AESGCM(secret).decrypt(body[:12], body[12:], key.encode())

    def iter_chunks(self, key, chunk_size=STREAM_CHUNK_BYTES):
        data = self.get_bytes(key)
        for offset in range(0, len(data), chunk_size):
            yield data[offset:offset + chunk_size]

    def copy_object(self, src_key, dst_key, content_type="application/octet-stream"):
        self.put_bytes(dst_key, self.get_bytes(src_key), content_type)

    def delete_object(self, key):
        with self.connect() as db:
            db.execute("DELETE FROM media_blobs WHERE object_key=%s", (key,))

    def exists(self, key):
        with self.connect() as db:
            return db.execute("SELECT 1 FROM media_blobs WHERE object_key=%s", (key,)).fetchone() is not None

    def archive(self, api):
        with self.connect() as db:
            pending = db.execute("SELECT DISTINCT dataset FROM media_blobs "
                                 "WHERE dataset IS NOT NULL AND ciphertext IS NOT NULL").fetchall()
        for (dataset,) in pending:
            state = api.dataset_status(dataset)
            if state == "ready":
                # Never discard the buffer until the files are listed in the private dataset.
                files = [f.name for f in api.dataset_list_files(dataset, page_size=100).files]
                with self.connect() as db:
                    db.execute("UPDATE media_blobs SET ciphertext=NULL WHERE dataset=%s "
                               "AND (id::text || '.bin')=ANY(%s)", (dataset, files))
            elif state == "failed":
                with self.connect() as db:
                    db.execute("UPDATE media_blobs SET dataset=NULL WHERE dataset=%s", (dataset,))

        # Keep memory bounded and coalesce multiple uploads into one private dataset.
        with TemporaryDirectory() as path, self.connect() as db:
            if not db.execute("SELECT pg_try_advisory_xact_lock(72839105)").fetchone()[0]:
                return
            rows = db.execute("""SELECT id FROM media_blobs WHERE dataset IS NULL
                AND object_key NOT LIKE 'staging/%%' AND created_at < now()-interval '3 minutes'
                ORDER BY created_at LIMIT 80""").fetchall()
            ids = []
            size = 0
            for (blob_id,) in rows:
                row = db.execute("SELECT ciphertext FROM media_blobs WHERE id=%s", (blob_id,)).fetchone()
                if not row:
                    continue
                (Path(path) / f"{blob_id}.bin").write_bytes(row[0])
                ids.append(blob_id)
                size += len(row[0])
                if size >= 100_000_000:
                    break
            if not ids:
                return
            slug = "folio-media-" + uuid4().hex[:20]
            dataset = "shivanshtiwari907/" + slug
            (Path(path) / "dataset-metadata.json").write_text(json.dumps({
                "id": dataset, "title": slug, "licenses": [{"name": "other"}]
            }))
            result = api.dataset_create_new(path, public=False, quiet=True, convert_to_csv=False)
            if not result or result.error:
                raise RuntimeError("Kaggle did not accept the private batch")
            db.execute("UPDATE media_blobs SET dataset=%s WHERE id=ANY(%s)", (dataset, ids))


async def archive_loop(cfg):
    store = KaggleStorage(cfg)
    while True:
        await asyncio.sleep(120)
        try:
            from kaggle import api
            await asyncio.to_thread(store.archive, api)
        except (Exception, SystemExit) as exc:
            logger.warning("Kaggle archive deferred (%s). PostgreSQL retains uploads.", type(exc).__name__)
