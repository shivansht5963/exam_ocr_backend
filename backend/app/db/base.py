"""SQLAlchemy declarative base and SchoolOwnedMixin for tenant-isolated models."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import UUID, uuid4

from sqlalchemy import JSON, DateTime, ForeignKey, UniqueConstraint, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, declared_attr, mapped_column

JSONType = JSONB().with_variant(JSON(), "sqlite")


def utcnow() -> datetime:
    """Return timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class SchoolOwnedMixin:
    """Mixin enforcing school_id foreign key and composite (school_id, id) uniqueness."""

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid4,
    )

    @declared_attr
    def school_id(cls) -> Mapped[UUID]:
        return mapped_column(
            Uuid(as_uuid=True),
            ForeignKey("schools.id", ondelete="RESTRICT"),
            nullable=False,
            index=True,
        )

    @declared_attr.directive
    def __table_args__(cls) -> tuple:
        return (UniqueConstraint("school_id", "id", name=f"uq_{cls.__tablename__}_school_id_id"),)


def school_table_args(table_name: str, *args: object) -> tuple:
    """Helper to include (school_id, id) UniqueConstraint alongside extra table args."""
    return (
        UniqueConstraint("school_id", "id", name=f"uq_{table_name}_school_id_id"),
        *args,
    )
