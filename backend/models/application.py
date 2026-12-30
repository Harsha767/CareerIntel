from datetime import datetime
from enum import Enum
from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.postgres import Base


class ApplicationStatus(str, Enum):
    SUBMITTED = "submitted"
    UNDER_REVIEW = "under_review"
    SHORTLISTED = "shortlisted"
    INTERVIEW = "interview"
    OFFERED = "offered"
    HIRED = "hired"
    REJECTED = "rejected"
    WITHDRAWN = "withdrawn"


class Application(Base):
    """Candidate application for an employer job posting."""

    __tablename__ = "applications"

    __table_args__ = (
        UniqueConstraint(
            "job_id",
            "candidate_id",
            name="uq_applications_job_candidate",
        ),
        ForeignKeyConstraint(
            ["resume_id", "candidate_id"],
            ["resumes.id", "resumes.candidate_id"],
            name="fk_applications_resume_owner",
            ondelete="RESTRICT",
        ),
        CheckConstraint(
            "length(cover_letter) <= 10000",
            name="ck_applications_cover_letter_length",
        ),
        CheckConstraint(
            "status IN "
            "('submitted', 'under_review', 'shortlisted', "
            "'interview', 'offered', 'hired', "
            "'rejected', 'withdrawn')",
            name="ck_applications_status",
        ),
        CheckConstraint(
            "status_updated_at >= submitted_at",
            name="ck_applications_status_timestamp",
        ),
        Index(
            "ix_applications_candidate_id",
            "candidate_id",
        ),
        Index(
            "ix_applications_resume_id",
            "resume_id",
        ),
        Index(
            "ix_applications_job_status",
            "job_id",
            "status",
        ),
        Index(
            "ix_applications_candidate_status",
            "candidate_id",
            "status",
        ),
        Index(
            "ix_applications_submitted_at",
            "submitted_at",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid4,
    )

    job_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "jobs.id",
            ondelete="RESTRICT",
            name="fk_applications_job_id",
        ),
        nullable=False,
    )

    candidate_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "candidate_profiles.id",
            ondelete="RESTRICT",
            name="fk_applications_candidate_id",
        ),
        nullable=False,
    )

    resume_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
    )

    cover_letter: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default="",
        server_default="",
    )

    status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default=ApplicationStatus.SUBMITTED.value,
        server_default=ApplicationStatus.SUBMITTED.value,
    )

    submitted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    status_updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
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