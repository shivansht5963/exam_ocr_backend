"""Bind one short-lived private notebook session to an existing worker."""
import sqlalchemy as sa
from alembic import op

revision = "0003_worker_session"
down_revision = "0002_media_blobs"


def upgrade():
    op.add_column("workers", sa.Column("run_version", sa.Integer()))
    op.add_column("workers", sa.Column("run_id", sa.String(32)))
    op.add_column("workers", sa.Column("run_until", sa.DateTime(timezone=True)))
    op.add_column("workers", sa.Column("run_digest", sa.String(64)))
    op.create_index("ix_workers_run_digest", "workers", ["run_digest"], unique=True)


def downgrade():
    op.drop_index("ix_workers_run_digest", table_name="workers")
    for column in ("run_digest", "run_until", "run_id", "run_version"):
        op.drop_column("workers", column)
