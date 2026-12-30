from datetime import datetime
from enum import Enum
from uuid import UUID

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    Uuid,
    func,
    text,
    true,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.postgres import Base


class CompanyMemberRole(str, Enum):
    OWNER = "owner"
    ADMIN = "admin"
    RECRUITER = "recruiter"


class CompanyMember(Base):
    """Recruiter membership and company-level access role."""

    __tablename__ = "company_members"

    __table_args__ = (
        CheckConstraint(
            "role IN ('owner', 'admin', 'recruiter')",
            name="ck_company_members_valid_role",
        ),
        CheckConstraint(
            "role <> 'owner' OR is_active = true",
            name="ck_company_members_active_owner",
        ),
        Index(
            "ix_company_members_user_id",
            "user_id",
        ),
        Index(
            "uq_company_members_owner_per_company",
            "company_id",
            unique=True,
            postgresql_where=text("role = 'owner'"),
        ),
    )

    company_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "companies.id",
            ondelete="CASCADE",
            name="fk_company_members_company_id",
        ),
        primary_key=True,
    )

    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "users.id",
            ondelete="RESTRICT",
            name="fk_company_members_user_id",
        ),
        primary_key=True,
    )

    role: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default=CompanyMemberRole.RECRUITER.value,
        server_default=CompanyMemberRole.RECRUITER.value,
    )

    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=true(),
    )

    joined_at: Mapped[datetime] = mapped_column(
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