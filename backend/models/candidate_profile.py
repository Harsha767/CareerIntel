from datetime import datetime
from decimal import Decimal
from enum import Enum
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Numeric,
    String,
    Text,
    Uuid,
    func,
    true,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.postgres import Base


class ExperienceLevel(str, Enum):
    FRESHER = "fresher"
    ENTRY = "entry"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"
    EXECUTIVE = "executive"


class CandidateProfile(Base):
    """Professional profile belonging to a candidate account."""

    __tablename__ = "candidate_profiles"

    __table_args__ = (
        CheckConstraint(
            "experience_years >= 0 AND experience_years <= 80",
            name="ck_candidate_profiles_experience_years",
        ),
        CheckConstraint(
            "experience_level IN "
            "('fresher', 'entry', 'mid', 'senior', 'lead', 'executive')",
            name="ck_candidate_profiles_experience_level",
        ),
        CheckConstraint(
            "length(summary) <= 5000",
            name="ck_candidate_profiles_summary_length",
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
            name="fk_candidate_profiles_user_id",
        ),
        unique=True,
        nullable=False,
    )

    headline: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
        default="",
        server_default="",
    )

    target_role: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
        default="",
        server_default="",
    )

    location: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
        default="",
        server_default="",
    )

    education: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
        default="",
        server_default="",
    )

    experience_level: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default=ExperienceLevel.FRESHER.value,
        server_default=ExperienceLevel.FRESHER.value,
    )

    experience_years: Mapped[Decimal] = mapped_column(
        Numeric(4, 1),
        nullable=False,
        default=Decimal("0.0"),
        server_default="0.0",
    )

    summary: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default="",
        server_default="",
    )

    is_open_to_work: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=true(),
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )