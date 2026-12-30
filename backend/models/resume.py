from datetime import datetime
from enum import Enum
from uuid import UUID, uuid4

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    false,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.postgres import Base


class ResumeProcessingStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class Resume(Base):
    """Resume metadata and extracted content owned by a candidate."""

    __tablename__ = "resumes"

    __table_args__ = (
        UniqueConstraint(
            "id",
            "candidate_id",
            name="uq_resumes_id_candidate_id",
        ),
        CheckConstraint(
            "length(trim(title)) > 0",
            name="ck_resumes_title_not_empty",
        ),
        CheckConstraint(
            "length(trim(original_filename)) > 0",
            name="ck_resumes_filename_not_empty",
        ),
        CheckConstraint(
            "length(trim(storage_key)) > 0",
            name="ck_resumes_storage_key_not_empty",
        ),
        CheckConstraint(
            "file_size_bytes > 0 AND file_size_bytes <= 10485760",
            name="ck_resumes_file_size",
        ),
        CheckConstraint(
            "mime_type IN ("
            "'application/pdf', "
            "'application/vnd.openxmlformats-officedocument."
            "wordprocessingml.document')",
            name="ck_resumes_mime_type",
        ),
        CheckConstraint(
            "checksum_sha256 ~ '^[0-9a-f]{64}$'",
            name="ck_resumes_checksum_sha256",
        ),
        CheckConstraint(
            "processing_status IN "
            "('pending', 'processing', 'completed', 'failed')",
            name="ck_resumes_processing_status",
        ),
        CheckConstraint(
            "length(processing_error) <= 2000",
            name="ck_resumes_processing_error_length",
        ),
        Index(
            "ix_resumes_candidate_id",
            "candidate_id",
        ),
        Index(
            "ix_resumes_processing_status",
            "processing_status",
        ),
        Index(
            "uq_resumes_primary_per_candidate",
            "candidate_id",
            unique=True,
            postgresql_where=text("is_primary = true"),
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid4,
    )

    candidate_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "candidate_profiles.id",
            ondelete="CASCADE",
            name="fk_resumes_candidate_id",
        ),
        nullable=False,
    )

    title: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
        default="My Resume",
        server_default="My Resume",
    )

    original_filename: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    storage_key: Mapped[str] = mapped_column(
        String(500),
        unique=True,
        nullable=False,
    )

    mime_type: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
    )

    file_size_bytes: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False,
    )

    checksum_sha256: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    extracted_text: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default="",
        server_default="",
    )

    processing_status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default=ResumeProcessingStatus.PENDING.value,
        server_default=ResumeProcessingStatus.PENDING.value,
    )

    processing_error: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default="",
        server_default="",
    )

    is_primary: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=false(),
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