from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import INET, JSONB
from sqlalchemy.orm import Mapped, mapped_column

from backend.postgres import Base


class AuditOutcome(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    DENIED = "denied"


AUDIT_OUTCOME_VALUES = ", ".join(f"'{item.value}'" for item in AuditOutcome)


class AuditLog(Base):
    """Accountability record for platform and security events."""

    __tablename__ = "audit_logs"

    __table_args__ = (
        CheckConstraint(
            "action ~ '^[a-z][a-z0-9_]*$'",
            name="ck_audit_logs_action",
        ),
        CheckConstraint(
            "entity_type ~ '^[a-z][a-z0-9_]*$'",
            name="ck_audit_logs_entity_type",
        ),
        CheckConstraint(
            f"outcome IN ({AUDIT_OUTCOME_VALUES})",
            name="ck_audit_logs_outcome",
        ),
        CheckConstraint(
            "jsonb_typeof(details) = 'object'",
            name="ck_audit_logs_details_object",
        ),
        CheckConstraint(
            "octet_length(details::text) <= 16384",
            name="ck_audit_logs_details_size",
        ),
        Index(
            "ix_audit_logs_actor_created_at",
            "actor_id",
            "created_at",
        ),
        Index(
            "ix_audit_logs_entity",
            "entity_type",
            "entity_id",
        ),
        Index(
            "ix_audit_logs_action_created_at",
            "action",
            "created_at",
        ),
        Index(
            "ix_audit_logs_outcome_created_at",
            "outcome",
            "created_at",
        ),
        Index(
            "ix_audit_logs_created_at",
            "created_at",
        ),
        Index(
            "ix_audit_logs_request_id",
            "request_id",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid4,
    )

    actor_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "users.id",
            ondelete="SET NULL",
            name="fk_audit_logs_actor_id",
        ),
        nullable=True,
    )

    action: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    entity_type: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    entity_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        nullable=True,
    )

    outcome: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default=AuditOutcome.SUCCESS.value,
        server_default=AuditOutcome.SUCCESS.value,
    )

    details: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )

    ip_address: Mapped[str | None] = mapped_column(
        INET,
        nullable=True,
    )

    user_agent: Mapped[str] = mapped_column(
        String(1000),
        nullable=False,
        default="",
        server_default="",
    )

    request_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
