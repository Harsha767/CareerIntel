from datetime import datetime
from uuid import UUID

from sqlalchemy import DateTime, ForeignKey, Index, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column

from backend.postgres import Base


class SavedJob(Base):
    """Job bookmarked by a candidate for future reference."""

    __tablename__ = "saved_jobs"

    __table_args__ = (
        Index(
            "ix_saved_jobs_candidate_created_at",
            "candidate_id",
            "created_at",
        ),
        Index(
            "ix_saved_jobs_job_id",
            "job_id",
        ),
    )

    candidate_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "candidate_profiles.id",
            ondelete="CASCADE",
            name="fk_saved_jobs_candidate_id",
        ),
        primary_key=True,
        nullable=False,
    )

    job_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "jobs.id",
            ondelete="CASCADE",
            name="fk_saved_jobs_job_id",
        ),
        primary_key=True,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
