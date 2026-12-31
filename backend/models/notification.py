from datetime import datetime
from enum import Enum
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    Uuid,
    false,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.postgres import Base


class NotificationType(str, Enum):
    APPLICATION_SUBMITTED = "application_submitted"
    APPLICATION_STATUS_CHANGED = "application_status_changed"
    INTERVIEW_SCHEDULED = "interview_scheduled"
    JOB_ALERT = "job_alert"
    COMPANY_VERIFICATION = "company_verification"
    SYSTEM = "system"


NOTIFICATION_TYPE_VALUES = ", ".join(f"'{item.value}'" for item in NotificationType)


class Notification(Base):
    """In-app notification delivered to a platform user."""

    __tablename__ = "notifications"

    __table_args__ = (
        CheckConstraint(
            f"notification_type IN ({NOTIFICATION_TYPE_VALUES})",
            name="ck_notifications_type",
        ),
        CheckConstraint(
            "length(trim(title)) > 0",
            name="ck_notifications_title_not_empty",
        ),
        CheckConstraint(
            "length(trim(message)) > 0 AND length(message) <= 5000",
            name="ck_notifications_message_length",
        ),
        CheckConstraint(
            "(is_read = false AND read_at IS NULL) OR (is_read = true AND read_at IS NOT NULL)",
            name="ck_notifications_read_state",
        ),
        CheckConstraint(
            "read_at IS NULL OR read_at >= created_at",
            name="ck_notifications_read_timestamp",
        ),
        Index(
            "ix_notifications_user_created_at",
            "user_id",
            "created_at",
        ),
        Index(
            "ix_notifications_user_unread",
            "user_id",
            "created_at",
            postgresql_where=text("is_read = false"),
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid4,
    )

    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "users.id",
            ondelete="CASCADE",
            name="fk_notifications_user_id",
        ),
        nullable=False,
    )

    notification_type: Mapped[str] = mapped_column(
        String(40),
        nullable=False,
        default=NotificationType.SYSTEM.value,
        server_default=NotificationType.SYSTEM.value,
    )

    title: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
    )

    message: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    is_read: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=false(),
    )

    read_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
