from datetime import datetime
from enum import Enum
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.models.candidate_skill import SkillProficiency
from backend.postgres import Base


class SkillRequirementType(str, Enum):
    REQUIRED = "required"
    PREFERRED = "preferred"


class JobSkill(Base):
    """Association between a job posting and a catalog skill."""

    __tablename__ = "job_skills"

    __table_args__ = (
        CheckConstraint(
            "requirement_type IN ('required', 'preferred')",
            name="ck_job_skills_requirement_type",
        ),
        CheckConstraint(
            "min_proficiency IN "
            "('unspecified', 'beginner', 'intermediate', "
            "'advanced', 'expert')",
            name="ck_job_skills_min_proficiency",
        ),
        Index(
            "ix_job_skills_skill_id",
            "skill_id",
        ),
        Index(
            "ix_job_skills_job_requirement_type",
            "job_id",
            "requirement_type",
        ),
    )

    job_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "jobs.id",
            ondelete="CASCADE",
            name="fk_job_skills_job_id",
        ),
        primary_key=True,
    )

    skill_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "skills.id",
            ondelete="RESTRICT",
            name="fk_job_skills_skill_id",
        ),
        primary_key=True,
    )

    requirement_type: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default=SkillRequirementType.REQUIRED.value,
        server_default=SkillRequirementType.REQUIRED.value,
    )

    min_proficiency: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default=SkillProficiency.UNSPECIFIED.value,
        server_default=SkillProficiency.UNSPECIFIED.value,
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