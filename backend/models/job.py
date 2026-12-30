from datetime import datetime
from decimal import Decimal
from enum import Enum
from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.postgres import Base


class EmploymentType(str, Enum):
    FULL_TIME = "full_time"
    PART_TIME = "part_time"
    CONTRACT = "contract"
    INTERNSHIP = "internship"
    FREELANCE = "freelance"
    TEMPORARY = "temporary"


class WorkModel(str, Enum):
    ONSITE = "onsite"
    HYBRID = "hybrid"
    REMOTE = "remote"


class JobExperienceLevel(str, Enum):
    ANY = "any"
    FRESHER = "fresher"
    ENTRY = "entry"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"
    EXECUTIVE = "executive"


class SalaryPeriod(str, Enum):
    HOURLY = "hourly"
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    YEARLY = "yearly"


class JobStatus(str, Enum):
    DRAFT = "draft"
    PUBLISHED = "published"
    CLOSED = "closed"
    ARCHIVED = "archived"


class Job(Base):
    """Recruitment opportunity published by an employer."""

    __tablename__ = "jobs"

    __table_args__ = (
        CheckConstraint(
            "length(trim(title)) > 0",
            name="ck_jobs_title_not_empty",
        ),
        CheckConstraint(
            "length(trim(description)) > 0 "
            "AND length(description) <= 30000",
            name="ck_jobs_description_length",
        ),
        CheckConstraint(
            "length(responsibilities) <= 15000",
            name="ck_jobs_responsibilities_length",
        ),
        CheckConstraint(
            "length(qualifications) <= 15000",
            name="ck_jobs_qualifications_length",
        ),
        CheckConstraint(
            "length(benefits) <= 10000",
            name="ck_jobs_benefits_length",
        ),
        CheckConstraint(
            "employment_type IN ("
            "'full_time', 'part_time', 'contract', "
            "'internship', 'freelance', 'temporary')",
            name="ck_jobs_employment_type",
        ),
        CheckConstraint(
            "work_model IN ('onsite', 'hybrid', 'remote')",
            name="ck_jobs_work_model",
        ),
        CheckConstraint(
            "work_model = 'remote' "
            "OR length(trim(location)) > 0",
            name="ck_jobs_location_required",
        ),
        CheckConstraint(
            "experience_level IN ("
            "'any', 'fresher', 'entry', 'mid', "
            "'senior', 'lead', 'executive')",
            name="ck_jobs_experience_level",
        ),
        CheckConstraint(
            "min_experience_years >= 0 "
            "AND min_experience_years <= 80",
            name="ck_jobs_min_experience",
        ),
        CheckConstraint(
            "max_experience_years IS NULL OR "
            "(max_experience_years >= min_experience_years "
            "AND max_experience_years <= 80)",
            name="ck_jobs_max_experience",
        ),
        CheckConstraint(
            "salary_min IS NULL OR "
            "(salary_min >= 0 AND salary_min <> 'NaN'::numeric)",
            name="ck_jobs_salary_min",
        ),
        CheckConstraint(
            "salary_max IS NULL OR "
            "(salary_max >= 0 AND salary_max <> 'NaN'::numeric)",
            name="ck_jobs_salary_max",
        ),
        CheckConstraint(
            "salary_min IS NULL OR salary_max IS NULL "
            "OR salary_max >= salary_min",
            name="ck_jobs_salary_range",
        ),
        CheckConstraint(
            "salary_currency IS NULL OR "
            "salary_currency ~ '^[A-Z]{3}$'",
            name="ck_jobs_salary_currency",
        ),
        CheckConstraint(
            "salary_period IS NULL OR salary_period IN "
            "('hourly', 'daily', 'weekly', 'monthly', 'yearly')",
            name="ck_jobs_salary_period",
        ),
        CheckConstraint(
            "("
            "salary_min IS NULL AND salary_max IS NULL "
            "AND salary_currency IS NULL "
            "AND salary_period IS NULL"
            ") OR ("
            "(salary_min IS NOT NULL OR salary_max IS NOT NULL) "
            "AND salary_currency IS NOT NULL "
            "AND salary_period IS NOT NULL"
            ")",
            name="ck_jobs_salary_metadata",
        ),
        CheckConstraint(
            "vacancies >= 1 AND vacancies <= 100000",
            name="ck_jobs_vacancies",
        ),
        CheckConstraint(
            "status IN ('draft', 'published', 'closed', 'archived')",
            name="ck_jobs_status",
        ),
        CheckConstraint(
            "("
            "status = 'draft' "
            "AND published_at IS NULL "
            "AND closed_at IS NULL"
            ") OR ("
            "status = 'published' "
            "AND published_at IS NOT NULL "
            "AND closed_at IS NULL"
            ") OR ("
            "status = 'closed' "
            "AND published_at IS NOT NULL "
            "AND closed_at IS NOT NULL"
            ") OR ("
            "status = 'archived' "
            "AND (closed_at IS NULL OR published_at IS NOT NULL)"
            ")",
            name="ck_jobs_status_timestamps",
        ),
        CheckConstraint(
            "closed_at IS NULL OR "
            "(published_at IS NOT NULL "
            "AND closed_at >= published_at)",
            name="ck_jobs_closure_timestamp",
        ),
        CheckConstraint(
            "application_deadline IS NULL "
            "OR published_at IS NULL "
            "OR application_deadline > published_at",
            name="ck_jobs_application_deadline",
        ),
        Index(
            "ix_jobs_company_id",
            "company_id",
        ),
        Index(
            "ix_jobs_created_by",
            "created_by",
        ),
        Index(
            "ix_jobs_status_published_at",
            "status",
            "published_at",
        ),
        Index(
            "ix_jobs_employment_type",
            "employment_type",
        ),
        Index(
            "ix_jobs_work_model",
            "work_model",
        ),
        Index(
            "ix_jobs_experience_level",
            "experience_level",
        ),
        Index(
            "ix_jobs_application_deadline",
            "application_deadline",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid4,
    )

    company_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "companies.id",
            ondelete="RESTRICT",
            name="fk_jobs_company_id",
        ),
        nullable=False,
    )

    created_by: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "users.id",
            ondelete="RESTRICT",
            name="fk_jobs_created_by",
        ),
        nullable=False,
    )

    title: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
    )

    description: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    responsibilities: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default="",
        server_default="",
    )

    qualifications: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default="",
        server_default="",
    )

    benefits: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default="",
        server_default="",
    )

    location: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
        default="",
        server_default="",
    )

    employment_type: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default=EmploymentType.FULL_TIME.value,
        server_default=EmploymentType.FULL_TIME.value,
    )

    work_model: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default=WorkModel.ONSITE.value,
        server_default=WorkModel.ONSITE.value,
    )

    experience_level: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default=JobExperienceLevel.ANY.value,
        server_default=JobExperienceLevel.ANY.value,
    )

    min_experience_years: Mapped[Decimal] = mapped_column(
        Numeric(4, 1),
        nullable=False,
        default=Decimal("0.0"),
        server_default="0.0",
    )

    max_experience_years: Mapped[Decimal | None] = mapped_column(
        Numeric(4, 1),
        nullable=True,
    )

    salary_min: Mapped[Decimal | None] = mapped_column(
        Numeric(14, 2),
        nullable=True,
    )

    salary_max: Mapped[Decimal | None] = mapped_column(
        Numeric(14, 2),
        nullable=True,
    )

    salary_currency: Mapped[str | None] = mapped_column(
        String(3),
        nullable=True,
    )

    salary_period: Mapped[str | None] = mapped_column(
        String(20),
        nullable=True,
    )

    vacancies: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=1,
        server_default="1",
    )

    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default=JobStatus.DRAFT.value,
        server_default=JobStatus.DRAFT.value,
    )

    application_deadline: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    published_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    closed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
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