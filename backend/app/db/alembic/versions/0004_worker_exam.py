"""Restrict an optional GPU session to one exam. Never lose scope on exam deletion."""
import sqlalchemy as sa
from alembic import op

revision = "0004_worker_exam"
down_revision = "0003_worker_session"


def upgrade():
    op.add_column("workers", sa.Column("run_exam_id", sa.Uuid(), nullable=True))


def downgrade():
    op.drop_column("workers", "run_exam_id")
