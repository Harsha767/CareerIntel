from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import jwt
import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy.orm import Session

from backend.dependencies import (
    authentication_error,
    bearer_scheme,
    get_current_user,
    require_admin,
    require_candidate,
    require_recruiter,
    require_roles,
)
from backend.models.user import User, UserRole
from backend.settings import Settings
from backend.tokens import create_access_token, decode_access_token


@pytest.fixture
def settings(monkeypatch):
    """Use isolated JWT settings without accessing real secrets."""

    from secrets import token_hex

    config = Settings(
        _env_file=None,
        db_password="test-only-password",
        jwt_secret_key=token_hex(32),
        jwt_access_token_expire_minutes=15,
        jwt_issuer="careerintel-test",
        jwt_audience="careerintel-test-api",
    )

    monkeypatch.setattr(
        "backend.tokens.get_settings",
        lambda: config,
    )

    return config


@pytest.fixture
def sample_user():
    """Create an active candidate account in memory."""

    return User(
        id=uuid4(),
        email="candidate@example.com",
        full_name="Test Candidate",
        password_hash="test-only-hash",
        role=UserRole.CANDIDATE.value,
        is_active=True,
        is_email_verified=False,
    )


@pytest.fixture
def db(sample_user):
    """Mock the database session for dependency unit tests."""

    session = Mock(spec=Session)

    session.get.return_value = sample_user

    return session


@pytest.fixture
def valid_token(settings, sample_user):
    return create_access_token(
        sample_user.id,
        settings=settings,
    )


def make_credentials(token, scheme="Bearer"):
    return HTTPAuthorizationCredentials(
        scheme=scheme,
        credentials=token,
    )


def assert_unauthorized(error):
    assert error.status_code == 401

    assert error.detail == ("Invalid or missing access token.")

    assert error.headers["WWW-Authenticate"] == "Bearer"


def test_bearer_scheme_configuration():
    assert bearer_scheme.auto_error is False
    assert bearer_scheme.scheme_name == "CareerIntelBearer"


def test_authentication_error_response():
    assert_unauthorized(authentication_error())


def test_valid_token_returns_current_user(
    db,
    sample_user,
    valid_token,
):
    user = get_current_user(
        make_credentials(valid_token),
        db,
    )

    assert user is sample_user

    db.get.assert_called_once_with(
        User,
        sample_user.id,
        populate_existing=True,
    )


def test_missing_credentials_rejected(db):
    with pytest.raises(HTTPException) as exc:
        get_current_user(None, db)

    assert_unauthorized(exc.value)

    db.get.assert_not_called()


@pytest.mark.parametrize(
    "scheme",
    ["Basic", "Digest", "Token"],
)
def test_invalid_authentication_scheme_rejected(
    db,
    valid_token,
    scheme,
):
    with pytest.raises(HTTPException) as exc:
        get_current_user(
            make_credentials(valid_token, scheme),
            db,
        )

    assert_unauthorized(exc.value)

    db.get.assert_not_called()


@pytest.mark.parametrize(
    "scheme",
    ["Bearer", "bearer", "BEARER"],
)
def test_bearer_scheme_case_insensitive(
    db,
    sample_user,
    valid_token,
    scheme,
):
    user = get_current_user(
        make_credentials(valid_token, scheme),
        db,
    )

    assert user is sample_user


@pytest.mark.parametrize(
    "token",
    [
        "",
        "invalid-token",
        "a.b.c",
        "x" * 4097,
    ],
)
def test_malformed_token_rejected(
    db,
    settings,
    token,
):
    with pytest.raises(HTTPException) as exc:
        get_current_user(
            make_credentials(token),
            db,
        )

    assert_unauthorized(exc.value)

    db.get.assert_not_called()


def test_tampered_token_rejected(
    db,
    valid_token,
):
    header, payload, signature = valid_token.split(".")

    replacement = "A" if signature[0] != "A" else "B"

    tampered_signature = replacement + signature[1:]

    tampered_token = f"{header}.{payload}.{tampered_signature}"

    with pytest.raises(HTTPException) as exc:
        get_current_user(
            make_credentials(tampered_token),
            db,
        )

    assert_unauthorized(exc.value)

    db.get.assert_not_called()


def test_expired_token_rejected(
    db,
    settings,
    valid_token,
):
    payload = jwt.decode(
        valid_token,
        settings.jwt_secret_key.get_secret_value(),
        algorithms=["HS256"],
        issuer=settings.jwt_issuer,
        audience=settings.jwt_audience,
    )

    now = datetime.now(timezone.utc)

    issued_at = int((now - timedelta(minutes=30)).timestamp())

    expires_at = int((now - timedelta(minutes=15)).timestamp())

    payload["iat"] = issued_at
    payload["nbf"] = issued_at
    payload["exp"] = expires_at

    expired_token = jwt.encode(
        payload,
        settings.jwt_secret_key.get_secret_value(),
        algorithm="HS256",
    )

    with pytest.raises(HTTPException) as exc:
        get_current_user(
            make_credentials(expired_token),
            db,
        )

    assert_unauthorized(exc.value)

    db.get.assert_not_called()


def test_wrong_signing_key_rejected(
    db,
    settings,
    valid_token,
):
    from secrets import token_hex

    payload = jwt.decode(
        valid_token,
        settings.jwt_secret_key.get_secret_value(),
        algorithms=["HS256"],
        issuer=settings.jwt_issuer,
        audience=settings.jwt_audience,
    )

    forged_token = jwt.encode(
        payload,
        token_hex(32),
        algorithm="HS256",
    )

    with pytest.raises(HTTPException) as exc:
        get_current_user(
            make_credentials(forged_token),
            db,
        )

    assert_unauthorized(exc.value)

    db.get.assert_not_called()


def test_deleted_account_rejected(
    db,
    valid_token,
):
    db.get.return_value = None

    with pytest.raises(HTTPException) as exc:
        get_current_user(
            make_credentials(valid_token),
            db,
        )

    assert_unauthorized(exc.value)

    db.get.assert_called_once()


def test_inactive_account_rejected(
    db,
    sample_user,
    valid_token,
):
    sample_user.is_active = False

    with pytest.raises(HTTPException) as exc:
        get_current_user(
            make_credentials(valid_token),
            db,
        )

    assert_unauthorized(exc.value)


def test_unverified_active_account_accepted(
    db,
    sample_user,
    valid_token,
):
    sample_user.is_email_verified = False

    user = get_current_user(
        make_credentials(valid_token),
        db,
    )

    assert user is sample_user
    assert user.is_email_verified is False


@pytest.mark.parametrize(
    "role",
    [
        UserRole.CANDIDATE,
        UserRole.RECRUITER,
        UserRole.ADMIN,
    ],
)
def test_all_active_platform_roles_authenticate(
    db,
    sample_user,
    valid_token,
    role,
):
    sample_user.role = role.value

    user = get_current_user(
        make_credentials(valid_token),
        db,
    )

    assert user.role == role.value


def test_token_subject_matches_database_lookup(
    db,
    settings,
    sample_user,
    valid_token,
):
    claims = decode_access_token(
        valid_token,
        settings=settings,
    )

    get_current_user(
        make_credentials(valid_token),
        db,
    )

    assert claims.user_id == sample_user.id

    db.get.assert_called_once_with(
        User,
        claims.user_id,
        populate_existing=True,
    )


def test_current_database_role_is_used(
    db,
    sample_user,
    valid_token,
):
    sample_user.role = UserRole.RECRUITER.value

    user = get_current_user(
        make_credentials(valid_token),
        db,
    )

    assert require_recruiter(user) is user

    with pytest.raises(HTTPException) as exc:
        require_candidate(user)

    assert exc.value.status_code == 403


@pytest.mark.parametrize(
    ("required_role", "dependency"),
    [
        (UserRole.CANDIDATE, require_candidate),
        (UserRole.RECRUITER, require_recruiter),
        (UserRole.ADMIN, require_admin),
    ],
)
@pytest.mark.parametrize(
    "actual_role",
    list(UserRole),
)
def test_role_permission_matrix(
    required_role,
    dependency,
    actual_role,
):
    user = SimpleNamespace(
        role=actual_role.value,
        is_active=True,
    )

    if required_role == actual_role:
        assert dependency(user) is user

    else:
        with pytest.raises(HTTPException) as exc:
            dependency(user)

        assert exc.value.status_code == 403

        assert exc.value.detail == ("Insufficient permissions.")


@pytest.mark.parametrize(
    "role",
    [
        UserRole.RECRUITER,
        UserRole.ADMIN,
    ],
)
def test_multiple_allowed_roles(role):
    dependency = require_roles(
        UserRole.RECRUITER,
        UserRole.ADMIN,
    )

    user = SimpleNamespace(
        role=role.value,
        is_active=True,
    )

    assert dependency(user) is user


def test_shared_dependency_rejects_candidate():
    dependency = require_roles(
        UserRole.RECRUITER,
        UserRole.ADMIN,
    )

    user = SimpleNamespace(
        role=UserRole.CANDIDATE.value,
        is_active=True,
    )

    with pytest.raises(HTTPException) as exc:
        dependency(user)

    assert exc.value.status_code == 403


def test_empty_allowed_roles_rejected():
    with pytest.raises(
        ValueError,
        match="At least one allowed role",
    ):
        require_roles()


@pytest.mark.parametrize(
    "role",
    ["admin", "candidate", "unknown", None, 123],
)
def test_invalid_allowed_role_configuration(role):
    with pytest.raises(
        TypeError,
        match="Allowed roles must be UserRole",
    ):
        require_roles(role)


def test_unknown_database_role_rejected():
    user = SimpleNamespace(
        role="unknown",
        is_active=True,
    )

    dependency = require_roles(*list(UserRole))

    with pytest.raises(HTTPException) as exc:
        dependency(user)

    assert exc.value.status_code == 403


def test_database_failure_not_disguised_as_auth_error(
    db,
    valid_token,
):
    db.get.side_effect = RuntimeError("Simulated database failure")

    with pytest.raises(
        RuntimeError,
        match="Simulated database failure",
    ):
        get_current_user(
            make_credentials(valid_token),
            db,
        )
