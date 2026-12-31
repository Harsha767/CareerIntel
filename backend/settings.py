from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Centralized configuration for CareerIntel V2."""

    # PostgreSQL configuration
    db_host: str = "127.0.0.1"
    db_port: int = Field(default=5432, ge=1, le=65535)
    db_name: str = "careerintel_v2"
    db_user: str = "careerintel_app"
    db_password: SecretStr = Field(min_length=1)

    # Authentication configuration
    jwt_secret_key: SecretStr = Field(min_length=32)
    jwt_access_token_expire_minutes: int = Field(
        default=15,
        ge=1,
        le=60,
    )
    jwt_issuer: str = Field(
        default="careerintel",
        min_length=1,
    )
    jwt_audience: str = Field(
        default="careerintel-api",
        min_length=1,
    )

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @field_validator("jwt_secret_key")
    @classmethod
    def validate_jwt_secret(
        cls,
        value: SecretStr,
    ) -> SecretStr:
        secret = value.get_secret_value()

        if len(secret) != 64:
            raise ValueError("JWT secret must contain 64 hexadecimal characters.")

        if any(character not in "0123456789abcdef" for character in secret):
            raise ValueError("JWT secret must be lowercase hexadecimal.")

        if len(set(secret)) < 8:
            raise ValueError("JWT secret must not use a repetitive pattern.")

        return value

    @property
    def database_url(self) -> URL:
        """Build a PostgreSQL URL without manual password encoding."""

        return URL.create(
            drivername="postgresql+psycopg",
            username=self.db_user,
            password=self.db_password.get_secret_value(),
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""

    return Settings()
