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

from backend.postgres import Base


class SkillProficiency(str, Enum):
    UNSPECIFIED = "unspecified"
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"
    EXPERT = "expert"


class SkillSource(str, Enum):
    SELF_REPORTED = "self_reported"
    RESUME_EXTRACTED = "resume_extracted"
    ASSESSMENT = "assessment"


class CandidateSkill(Base):
    """Association between a candidate profile and a catalog skill."""

    __tablename__ = "candidate_skills"

    __table_args__ = (
        CheckConstraint(
            "proficiency IN "
            "('unspecified', 'beginner', 'intermediate', "
            "'advanced', 'expert')",
            name="ck_candidate_skills_proficiency",
        ),
        CheckConstraint(
            "source IN "
            "('self_reported', 'resume_extracted', 'assessment')",
            name="ck_candidate_skills_source",
        ),
        Index(
            "ix_candidate_skills_skill_id",
            "skill_id",
        ),
    )

    candidate_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "candidate_profiles.id",
            ondelete="CASCADE",
            name="fk_candidate_skills_candidate_id",
        ),
        primary_key=True,
    )

    skill_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "skills.id",
            ondelete="RESTRICT",
            name="fk_candidate_skills_skill_id",
        ),
        primary_key=True,
    )

    proficiency: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default=SkillProficiency.UNSPECIFIED.value,
        server_default=SkillProficiency.UNSPECIFIED.value,
    )

    source: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default=SkillSource.SELF_REPORTED.value,
        server_default=SkillSource.SELF_REPORTED.value,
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