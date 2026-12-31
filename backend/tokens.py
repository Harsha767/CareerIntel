from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import jwt
from jwt.exceptions import InvalidTokenError

from backend.settings import Settings, get_settings

JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_TYPE = "access"

REQUIRED_CLAIMS = (
    "sub",
    "iss",
    "aud",
    "iat",
    "nbf",
    "exp",
    "jti",
    "token_type",
)


class TokenValidationError(ValueError):
    """Raised when an authentication token is invalid."""


@dataclass(frozen=True)
class AccessTokenClaims:
    """Validated access token identity and timestamps."""

    user_id: UUID
    token_id: UUID
    issued_at: datetime
    not_before: datetime
    expires_at: datetime


def create_access_token(
    user_id: UUID,
    settings: Settings | None = None,
) -> str:
    """Create a signed, short-lived JWT access token."""

    if not isinstance(user_id, UUID):
        raise TypeError("User ID must be a UUID.")

    config = settings if settings is not None else get_settings()

    now = datetime.now(timezone.utc)

    expires_at = now + timedelta(minutes=config.jwt_access_token_expire_minutes)

    payload = {
        "sub": str(user_id),
        "iss": config.jwt_issuer,
        "aud": config.jwt_audience,
        "iat": now,
        "nbf": now,
        "exp": expires_at,
        "jti": str(uuid4()),
        "token_type": ACCESS_TOKEN_TYPE,
    }

    return jwt.encode(
        payload,
        config.jwt_secret_key.get_secret_value(),
        algorithm=JWT_ALGORITHM,
    )


def decode_access_token(
    token: str,
    settings: Settings | None = None,
) -> AccessTokenClaims:
    """Validate a JWT and return its trusted identity claims."""

    if not isinstance(token, str):
        raise TokenValidationError("Invalid access token.")

    if not token or len(token) > 4096:
        raise TokenValidationError("Invalid access token.")

    config = settings if settings is not None else get_settings()

    try:
        payload = jwt.decode(
            token,
            config.jwt_secret_key.get_secret_value(),
            algorithms=[JWT_ALGORITHM],
            issuer=config.jwt_issuer,
            audience=config.jwt_audience,
            options={
                "require": list(REQUIRED_CLAIMS),
                "verify_signature": True,
                "verify_exp": True,
                "verify_iat": True,
                "verify_nbf": True,
                "verify_iss": True,
                "verify_aud": True,
                "strict_aud": True,
            },
            leeway=0,
        )

        if payload["token_type"] != ACCESS_TOKEN_TYPE:
            raise ValueError("Unexpected token type.")

        user_id = UUID(payload["sub"])
        token_id = UUID(payload["jti"])

        for claim in ("iat", "nbf", "exp"):
            if type(payload[claim]) is not int:
                raise ValueError("Invalid timestamp claim.")

        issued_at = datetime.fromtimestamp(
            payload["iat"],
            tz=timezone.utc,
        )

        not_before = datetime.fromtimestamp(
            payload["nbf"],
            tz=timezone.utc,
        )

        expires_at = datetime.fromtimestamp(
            payload["exp"],
            tz=timezone.utc,
        )

        if not_before != issued_at:
            raise ValueError("Invalid token activation time.")

        if expires_at <= issued_at:
            raise ValueError("Invalid token expiration.")

        maximum_lifetime = timedelta(minutes=config.jwt_access_token_expire_minutes)

        if expires_at - issued_at > maximum_lifetime:
            raise ValueError("Token lifetime exceeds policy.")

        return AccessTokenClaims(
            user_id=user_id,
            token_id=token_id,
            issued_at=issued_at,
            not_before=not_before,
            expires_at=expires_at,
        )

    except (
        InvalidTokenError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        OSError,
    ):
        raise TokenValidationError("Invalid or expired access token.") from None
