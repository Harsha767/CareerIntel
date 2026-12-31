from datetime import datetime, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError

from backend.models.user import User, UserRole
from backend.schemas.auth import (
    LoginRequest,
    RegisterRequest,
    TokenResponse,
    UserResponse,
)
from backend.security import (
    MAX_PASSWORD_LENGTH,
    MIN_PASSWORD_LENGTH,
)


@pytest.fixture
def registration_data():
    return {
        "email": "candidate@example.com",
        "password": "CareerIntel-Test-Password-2026",
        "full_name": "Test Candidate",
    }


@pytest.fixture
def sample_user():
    now = datetime.now(timezone.utc)

    return User(
        id=uuid4(),
        email="candidate@example.com",
        password_hash="example-test-hash",
        full_name="Test Candidate",
        role=UserRole.CANDIDATE.value,
        is_active=True,
        is_email_verified=False,
        created_at=now,
        updated_at=now,
    )


def test_candidate_registration(registration_data):
    request = RegisterRequest(**registration_data)

    assert request.email == "candidate@example.com"
    assert request.full_name == "Test Candidate"
    assert request.role == "candidate"


def test_recruiter_registration(registration_data):
    request = RegisterRequest(
        **registration_data,
        role="recruiter",
    )

    assert request.role == "recruiter"


def test_registration_email_normalization(registration_data):
    registration_data["email"] = "  Candidate@Example.COM  "

    request = RegisterRequest(**registration_data)

    assert request.email == "candidate@example.com"


def test_full_name_normalization(registration_data):
    registration_data["full_name"] = "  Test   Candidate  "

    request = RegisterRequest(**registration_data)

    assert request.full_name == "Test Candidate"


@pytest.mark.parametrize(
    "role",
    [
        "admin",
        "superadmin",
        "owner",
        "unknown",
        "",
        None,
    ],
)
def test_invalid_registration_role_rejected(
    registration_data,
    role,
):
    registration_data["role"] = role

    with pytest.raises(ValidationError):
        RegisterRequest(**registration_data)


@pytest.mark.parametrize(
    "email",
    [
        "",
        "invalid-email",
        "candidate@",
        "@example.com",
        "candidate example@example.com",
        None,
    ],
)
def test_invalid_registration_email_rejected(
    registration_data,
    email,
):
    registration_data["email"] = email

    with pytest.raises(ValidationError):
        RegisterRequest(**registration_data)


@pytest.mark.parametrize(
    "password",
    [
        "",
        "x" * (MIN_PASSWORD_LENGTH - 1),
        "x" * (MAX_PASSWORD_LENGTH + 1),
        None,
    ],
)
def test_invalid_registration_password_rejected(
    registration_data,
    password,
):
    registration_data["password"] = password

    with pytest.raises(ValidationError):
        RegisterRequest(**registration_data)


@pytest.mark.parametrize(
    "length",
    [
        MIN_PASSWORD_LENGTH,
        MAX_PASSWORD_LENGTH,
    ],
)
def test_registration_password_boundaries(
    registration_data,
    length,
):
    registration_data["password"] = "x" * length

    request = RegisterRequest(**registration_data)

    assert len(request.password.get_secret_value()) == length


@pytest.mark.parametrize(
    "full_name",
    [
        "",
        "   ",
        "x" * 101,
        None,
    ],
)
def test_invalid_full_name_rejected(
    registration_data,
    full_name,
):
    registration_data["full_name"] = full_name

    with pytest.raises(ValidationError):
        RegisterRequest(**registration_data)


def test_maximum_full_name_length(registration_data):
    registration_data["full_name"] = "x" * 100

    request = RegisterRequest(**registration_data)

    assert len(request.full_name) == 100


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", str(uuid4())),
        ("is_active", True),
        ("is_email_verified", True),
        ("password_hash", "injected-hash"),
        ("created_at", "2026-01-01T00:00:00Z"),
        ("updated_at", "2026-01-01T00:00:00Z"),
        ("permissions", ["admin"]),
    ],
)
def test_registration_field_injection_rejected(
    registration_data,
    field,
    value,
):
    registration_data[field] = value

    with pytest.raises(ValidationError):
        RegisterRequest(**registration_data)


def test_password_whitespace_preserved(registration_data):
    password = "  CareerIntel Test Password  "

    registration_data["password"] = password

    request = RegisterRequest(**registration_data)

    assert request.password.get_secret_value() == password


def test_registration_password_masked(registration_data):
    request = RegisterRequest(**registration_data)

    password = registration_data["password"]

    assert password not in repr(request)
    assert password not in str(request)
    assert password not in request.model_dump_json()


def test_login_request():
    request = LoginRequest(
        email="candidate@example.com",
        password="CareerIntel-Test-Password-2026",
    )

    assert request.email == "candidate@example.com"

    assert request.password.get_secret_value() == "CareerIntel-Test-Password-2026"


def test_login_email_normalization():
    request = LoginRequest(
        email="  Candidate@Example.COM  ",
        password="example-password",
    )

    assert request.email == "candidate@example.com"


def test_login_accepts_short_existing_password():
    request = LoginRequest(
        email="candidate@example.com",
        password="short",
    )

    assert request.password.get_secret_value() == "short"


@pytest.mark.parametrize(
    "password",
    [
        "",
        "x" * (MAX_PASSWORD_LENGTH + 1),
        None,
    ],
)
def test_invalid_login_password_rejected(password):
    with pytest.raises(ValidationError):
        LoginRequest(
            email="candidate@example.com",
            password=password,
        )


def test_invalid_login_email_rejected():
    with pytest.raises(ValidationError):
        LoginRequest(
            email="invalid-email",
            password="example-password",
        )


def test_login_extra_fields_rejected():
    with pytest.raises(ValidationError):
        LoginRequest(
            email="candidate@example.com",
            password="example-password",
            role="admin",
        )


def test_login_password_masked():
    password = "CareerIntel-Secret-Test-Password"

    request = LoginRequest(
        email="candidate@example.com",
        password=password,
    )

    assert password not in repr(request)
    assert password not in request.model_dump_json()


def test_user_response_from_orm(sample_user):
    response = UserResponse.model_validate(sample_user)

    assert response.id == sample_user.id
    assert response.email == sample_user.email
    assert response.full_name == sample_user.full_name
    assert response.role == UserRole.CANDIDATE
    assert response.is_active is True
    assert response.is_email_verified is False


def test_user_response_excludes_password_hash(sample_user):
    response = UserResponse.model_validate(sample_user)

    serialized = response.model_dump()

    assert "password" not in serialized
    assert "password_hash" not in serialized

    assert sample_user.password_hash not in response.model_dump_json()


def test_user_response_expected_fields(sample_user):
    response = UserResponse.model_validate(sample_user)

    assert set(response.model_dump()) == {
        "id",
        "email",
        "full_name",
        "role",
        "is_active",
        "is_email_verified",
        "created_at",
        "updated_at",
    }


def test_user_response_timezone_preserved(sample_user):
    response = UserResponse.model_validate(sample_user)

    assert response.created_at.tzinfo is not None
    assert response.updated_at.tzinfo is not None


def test_token_response(sample_user):
    user = UserResponse.model_validate(sample_user)

    response = TokenResponse(
        access_token="example-access-token",
        expires_in=900,
        user=user,
    )

    assert response.access_token == "example-access-token"
    assert response.token_type == "bearer"
    assert response.expires_in == 900
    assert response.user.id == sample_user.id


@pytest.mark.parametrize(
    "expires_in",
    [
        0,
        -1,
        -900,
    ],
)
def test_invalid_token_expiration_rejected(
    sample_user,
    expires_in,
):
    user = UserResponse.model_validate(sample_user)

    with pytest.raises(ValidationError):
        TokenResponse(
            access_token="example-access-token",
            expires_in=expires_in,
            user=user,
        )


def test_invalid_token_type_rejected(sample_user):
    user = UserResponse.model_validate(sample_user)

    with pytest.raises(ValidationError):
        TokenResponse(
            access_token="example-access-token",
            token_type="refresh",
            expires_in=900,
            user=user,
        )


def test_token_response_excludes_sensitive_user_fields(
    sample_user,
):
    response = TokenResponse(
        access_token="example-access-token",
        expires_in=900,
        user=UserResponse.model_validate(sample_user),
    )

    serialized = response.model_dump()

    assert "password" not in serialized["user"]
    assert "password_hash" not in serialized["user"]

    assert sample_user.password_hash not in response.model_dump_json()
