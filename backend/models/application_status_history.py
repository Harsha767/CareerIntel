from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    Uuid,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.models.application import ApplicationStatus
from backend.postgres import Base

APPLICATION_STATUS_VALUES = ", ".join(
    f"'{status.value}'"
    for status in ApplicationStatus
)


class ApplicationStatusHistory(Base):
    """Historical record of an application status change."""

    __tablename__ = "application_status_history"

    __table_args__ = (
        CheckConstraint(
            "previous_status IS NULL OR "
            f"previous_status IN ({APPLICATION_STATUS_VALUES})",
            name="ck_application_history_previous_status",
        ),
        CheckConstraint(
            f"new_status IN ({APPLICATION_STATUS_VALUES})",
            name="ck_application_history_new_status",
        ),
        CheckConstraint(
            "(previous_status IS NULL "
            "AND new_status = 'submitted') "
            "OR "
            "(previous_status IS NOT NULL "
            "AND previous_status <> new_status "
            "AND new_status <> 'submitted')",
            name="ck_application_history_status_change",
        ),
        CheckConstraint(
            "length(note) <= 2000",
            name="ck_application_history_note_length",
        ),
        Index(
            "ix_application_history_application_created",
            "application_id",
            "created_at",
        ),
        Index(
            "ix_application_history_changed_by",
            "changed_by",
        ),
        Index(
            "uq_application_history_initial_event",
            "application_id",
            unique=True,
            postgresql_where=text(
                "previous_status IS NULL"
            ),
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid4,
    )

    application_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "applications.id",
            ondelete="RESTRICT",
            name="fk_application_history_application_id",
        ),
        nullable=False,
    )

    previous_status: Mapped[str | None] = mapped_column(
        String(30),
        nullable=True,
    )

    new_status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
    )

    changed_by: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "users.id",
            ondelete="RESTRICT",
            name="fk_application_history_changed_by",
        ),
        nullable=False,
    )

    note: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default="",
        server_default="",
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )