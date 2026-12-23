"""Encrypted object staging and lookup index."""
import sqlalchemy as sa
from alembic import op

revision = "0002_media_blobs"
down_revision = "0001_initial_schema"


def upgrade():
    op.create_table(
        "media_blobs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("school_id", sa.Uuid(), sa.ForeignKey("schools.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("object_key", sa.String(512), unique=True, nullable=False),
        sa.Column("encryption_key", sa.LargeBinary(), nullable=False),
        sa.Column("ciphertext", sa.LargeBinary()),
        sa.Column("dataset", sa.String(128)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("school_id", "id", name="uq_media_blobs_school_id_id"),
    )
    op.create_index("ix_media_blobs_school_id", "media_blobs", ["school_id"])


def downgrade():
    op.drop_table("media_blobs")
