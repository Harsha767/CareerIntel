from datetime import datetime
from enum import Enum
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Index,
    String,
    Text,
    Uuid,
    func,
    true,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.postgres import Base


class CompanySize(str, Enum):
    UNSPECIFIED = "unspecified"
    SELF_EMPLOYED = "self_employed"
    SIZE_2_10 = "2-10"
    SIZE_11_50 = "11-50"
    SIZE_51_200 = "51-200"
    SIZE_201_500 = "201-500"
    SIZE_501_1000 = "501-1000"
    SIZE_1001_5000 = "1001-5000"
    SIZE_5001_10000 = "5001-10000"
    SIZE_10001_PLUS = "10001+"


class CompanyVerificationStatus(str, Enum):
    PENDING = "pending"
    VERIFIED = "verified"
    REJECTED = "rejected"


class Company(Base):
    """Organization participating in CareerIntel recruitment."""

    __tablename__ = "companies"

    __table_args__ = (
        CheckConstraint(
            "length(trim(name)) > 0",
            name="ck_companies_name_not_empty",
        ),
        CheckConstraint(
            "slug ~ '^[a-z0-9]+(-[a-z0-9]+)*$'",
            name="ck_companies_valid_slug",
        ),
        CheckConstraint(
            "length(description) <= 10000",
            name="ck_companies_description_length",
        ),
        CheckConstraint(
            "company_size IN ("
            "'unspecified', 'self_employed', "
            "'2-10', '11-50', '51-200', '201-500', "
            "'501-1000', '1001-5000', "
            "'5001-10000', '10001+')",
            name="ck_companies_company_size",
        ),
        CheckConstraint(
            "verification_status IN "
            "('pending', 'verified', 'rejected')",
            name="ck_companies_verification_status",
        ),
        CheckConstraint(
            "(verification_status = 'verified' "
            "AND verified_at IS NOT NULL) OR "
            "(verification_status <> 'verified' "
            "AND verified_at IS NULL)",
            name="ck_companies_verification_timestamp",
        ),
        Index(
            "ix_companies_verification_status",
            "verification_status",
        ),
        Index(
            "ix_companies_industry",
            "industry",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid4,
    )

    name: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
    )

    slug: Mapped[str] = mapped_column(
        String(200),
        unique=True,
        nullable=False,
    )

    description: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default="",
        server_default="",
    )

    industry: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
        default="",
        server_default="",
    )

    company_size: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default=CompanySize.UNSPECIFIED.value,
        server_default=CompanySize.UNSPECIFIED.value,
    )

    website_url: Mapped[str] = mapped_column(
        String(500),
        nullable=False,
        default="",
        server_default="",
    )

    headquarters: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
        default="",
        server_default="",
    )

    logo_storage_key: Mapped[str | None] = mapped_column(
        String(500),
        nullable=True,
    )

    verification_status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default=CompanyVerificationStatus.PENDING.value,
        server_default=CompanyVerificationStatus.PENDING.value,
    )

    verified_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    is_active: Mapped[bool] = mapped_column(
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