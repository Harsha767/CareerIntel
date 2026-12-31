from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    SecretStr,
    field_validator,
)

from backend.models.user import UserRole
from backend.security import (
    MAX_PASSWORD_LENGTH,
    MIN_PASSWORD_LENGTH,
)


class RegisterRequest(BaseModel):
    """Validated public account registration request."""

    model_config = ConfigDict(
        extra="forbid",
        hide_input_in_errors=True,
    )

    email: EmailStr

    password: SecretStr = Field(
        min_length=MIN_PASSWORD_LENGTH,
        max_length=MAX_PASSWORD_LENGTH,
    )

    full_name: str = Field(
        min_length=1,
        max_length=100,
    )

    role: Literal["candidate", "recruiter"] = "candidate"

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, value):
        if isinstance(value, str):
            return value.strip().lower()

        return value

    @field_validator("email")
    @classmethod
    def validate_email_length(cls, value):
        normalized = value.lower()

        if len(normalized) > 254:
            raise ValueError("Email must not exceed 254 characters.")

        return normalized

    @field_validator("full_name", mode="before")
    @classmethod
    def normalize_full_name(cls, value):
        if isinstance(value, str):
            return " ".join(value.split())

        return value


class LoginRequest(BaseModel):
    """Validated account login request."""

    model_config = ConfigDict(
        extra="forbid",
        hide_input_in_errors=True,
    )

    email: EmailStr

    password: SecretStr = Field(
        min_length=1,
        max_length=MAX_PASSWORD_LENGTH,
    )

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, value):
        if isinstance(value, str):
            return value.strip().lower()

        return value

    @field_validator("email")
    @classmethod
    def validate_email_length(cls, value):
        normalized = value.lower()

        if len(normalized) > 254:
            raise ValueError("Email must not exceed 254 characters.")

        return normalized


class UserResponse(BaseModel):
    """Public account representation without credentials."""

    model_config = ConfigDict(
        from_attributes=True,
    )

    id: UUID
    email: EmailStr
    full_name: str
    role: UserRole
    is_active: bool
    is_email_verified: bool
    created_at: datetime
    updated_at: datetime


class TokenResponse(BaseModel):
    """Successful login response."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"

    expires_in: int = Field(gt=0)

    user: UserResponse
