import secrets
from datetime import datetime, timezone
from uuid import uuid4

import jwt
import pytest

from backend.settings import Settings
from backend.tokens import (
    JWT_ALGORITHM,
    TokenValidationError,
    create_access_token,
    decode_access_token,
)


@pytest.fixture
def settings():
    return Settings(
        _env_file=None,
        db_password="test-only-password",
        jwt_secret_key=secrets.token_hex(32),
        jwt_access_token_expire_minutes=15,
        jwt_issuer="careerintel",
        jwt_audience="careerintel-api",
    )


@pytest.fixture
def user_id():
    return uuid4()


@pytest.fixture
def payload(settings, user_id):
    token = create_access_token(user_id, settings)

    return jwt.decode(
        token,
        settings.jwt_secret_key.get_secret_value(),
        algorithms=[JWT_ALGORITHM],
        audience=settings.jwt_audience,
        issuer=settings.jwt_issuer,
    )


def sign(payload, settings):
    return jwt.encode(
        payload,
        settings.jwt_secret_key.get_secret_value(),
        algorithm=JWT_ALGORITHM,
    )


def test_access_token_generation(settings, user_id):
    token = create_access_token(user_id, settings)

    assert isinstance(token, str)
    assert len(token.split(".")) == 3


def test_access_token_round_trip(settings, user_id):
    token = create_access_token(user_id, settings)

    claims = decode_access_token(token, settings)

    assert claims.user_id == user_id


def test_access_token_lifetime(settings, user_id):
    token = create_access_token(user_id, settings)

    claims = decode_access_token(token, settings)

    lifetime = claims.expires_at - claims.issued_at

    assert lifetime.total_seconds() == 900


def test_token_identifiers_are_unique(settings, user_id):
    first = decode_access_token(
        create_access_token(user_id, settings),
        settings,
    )

    second = decode_access_token(
        create_access_token(user_id, settings),
        settings,
    )

    assert first.token_id != second.token_id


def test_expected_token_claims(payload, user_id):
    assert payload["sub"] == str(user_id)
    assert payload["iss"] == "careerintel"
    assert payload["aud"] == "careerintel-api"
    assert payload["token_type"] == "access"


def test_no_sensitive_claims(payload):
    assert set(payload) == {
        "sub",
        "iss",
        "aud",
        "iat",
        "nbf",
        "exp",
        "jti",
        "token_type",
    }


def test_timezone_aware_timestamps(settings, user_id):
    claims = decode_access_token(
        create_access_token(user_id, settings),
        settings,
    )

    assert claims.issued_at.utcoffset() is not None
    assert claims.not_before.utcoffset() is not None
    assert claims.expires_at.utcoffset() is not None


def test_expired_token_rejected(settings, payload):
    now = int(datetime.now(timezone.utc).timestamp())

    payload["iat"] = now - 1000
    payload["nbf"] = now - 1000
    payload["exp"] = now - 100

    with pytest.raises(TokenValidationError):
        decode_access_token(
            sign(payload, settings),
            settings,
        )


def test_future_token_rejected(settings, payload):
    now = int(datetime.now(timezone.utc).timestamp())

    payload["iat"] = now + 300
    payload["nbf"] = now + 300
    payload["exp"] = now + 1200

    with pytest.raises(TokenValidationError):
        decode_access_token(
            sign(payload, settings),
            settings,
        )


def test_wrong_signature_rejected(settings, payload):
    token = jwt.encode(
        payload,
        secrets.token_hex(32),
        algorithm=JWT_ALGORITHM,
    )

    with pytest.raises(TokenValidationError):
        decode_access_token(token, settings)


def test_unsigned_token_rejected(settings, payload):
    token = jwt.encode(
        payload,
        key="",
        algorithm="none",
    )

    with pytest.raises(TokenValidationError):
        decode_access_token(token, settings)


def test_wrong_algorithm_rejected(settings, payload):
    token = jwt.encode(
        payload,
        settings.jwt_secret_key.get_secret_value(),
        algorithm="HS384",
    )

    with pytest.raises(TokenValidationError):
        decode_access_token(token, settings)


def test_tampered_signature_rejected(settings, user_id):
    token = create_access_token(user_id, settings)

    header, payload, signature = token.split(".")

    replacement = "A" if signature[0] != "A" else "B"

    tampered = f"{header}.{payload}.{replacement}{signature[1:]}"

    with pytest.raises(TokenValidationError):
        decode_access_token(tampered, settings)


@pytest.mark.parametrize(
    "claim",
    [
        "sub",
        "iss",
        "aud",
        "iat",
        "nbf",
        "exp",
        "jti",
        "token_type",
    ],
)
def test_missing_required_claim_rejected(
    settings,
    payload,
    claim,
):
    payload.pop(claim)

    with pytest.raises(TokenValidationError):
        decode_access_token(
            sign(payload, settings),
            settings,
        )


@pytest.mark.parametrize(
    ("claim", "value"),
    [
        ("iss", "untrusted-issuer"),
        ("aud", "different-api"),
        ("aud", ["careerintel-api"]),
        ("sub", "invalid-uuid"),
        ("jti", "invalid-uuid"),
        ("token_type", "refresh"),
        ("token_type", "unknown"),
    ],
)
def test_invalid_claim_rejected(
    settings,
    payload,
    claim,
    value,
):
    payload[claim] = value

    with pytest.raises(TokenValidationError):
        decode_access_token(
            sign(payload, settings),
            settings,
        )


def test_excessive_token_lifetime_rejected(
    settings,
    payload,
):
    payload["exp"] = payload["iat"] + 3600

    with pytest.raises(TokenValidationError):
        decode_access_token(
            sign(payload, settings),
            settings,
        )


def test_invalid_activation_time_rejected(
    settings,
    payload,
):
    payload["nbf"] = payload["iat"] - 10

    with pytest.raises(TokenValidationError):
        decode_access_token(
            sign(payload, settings),
            settings,
        )


def test_non_integer_timestamp_rejected(
    settings,
    payload,
):
    payload["iat"] = str(payload["iat"])

    with pytest.raises(TokenValidationError):
        decode_access_token(
            sign(payload, settings),
            settings,
        )


@pytest.mark.parametrize(
    "token",
    [
        "",
        "invalid-token",
        "a.b.c",
        "x" * 4097,
        None,
        123,
    ],
)
def test_malformed_token_rejected(settings, token):
    with pytest.raises(TokenValidationError):
        decode_access_token(token, settings)


def test_invalid_user_id_rejected(settings):
    with pytest.raises(TypeError):
        create_access_token("invalid-uuid", settings)
