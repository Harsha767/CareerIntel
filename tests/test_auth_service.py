import os
from uuid import uuid4

import pytest
from argon2 import PasswordHasher, Type
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.models.candidate_profile import CandidateProfile
from backend.models.user import User
from backend.postgres import get_engine
from backend.schemas.auth import LoginRequest, RegisterRequest
from backend.security import password_needs_rehash, verify_password
from backend.services.auth import (
    DUMMY_PASSWORD_HASH,
    DuplicateEmailError,
    InvalidCredentialsError,
    InvalidRegistrationRoleError,
    login_user,
    register_user,
)
from backend.settings import get_settings
from backend.tokens import decode_access_token

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_POSTGRES_TESTS") != "1",
    reason="PostgreSQL integration tests require explicit opt-in.",
)

TEST_PASSWORD = "CareerIntel-Test-Password-2026!"


@pytest.fixture
def db():
    """Provide an isolated PostgreSQL test session."""

    engine = get_engine()

    if (
        engine.dialect.name != "postgresql"
        or engine.url.database != "careerintel_v2"
        or engine.url.host not in ("127.0.0.1", "localhost")
    ):
        pytest.fail("Integration tests require the local CareerIntel V2 PostgreSQL database.")

    with engine.connect() as connection:
        transaction = connection.begin()

        session = Session(
            bind=connection,
            autoflush=False,
            expire_on_commit=False,
            join_transaction_mode="create_savepoint",
        )

        try:
            yield session
        finally:
            session.close()

            if transaction.is_active:
                transaction.rollback()


def make_request(
    role="candidate",
    email=None,
    password=TEST_PASSWORD,
):
    """Create a unique registration request."""

    return RegisterRequest(
        email=email or f"test-{uuid4().hex}@example.com",
        password=password,
        full_name="CareerIntel Test User",
        role=role,
    )


def test_candidate_registration(db):
    request = make_request()

    response = register_user(db, request)

    assert response.id is not None
    assert response.email == request.email
    assert response.full_name == request.full_name
    assert response.role == "candidate"


def test_candidate_profile_created(db):
    response = register_user(db, make_request())

    profile = db.scalar(select(CandidateProfile).where(CandidateProfile.user_id == response.id))

    assert profile is not None
    assert profile.user_id == response.id


def test_candidate_open_to_work_disabled(db):
    response = register_user(db, make_request())

    profile = db.scalar(select(CandidateProfile).where(CandidateProfile.user_id == response.id))

    assert profile is not None
    assert profile.is_open_to_work is False


def test_recruiter_registration(db):
    request = make_request(role="recruiter")

    response = register_user(db, request)

    assert response.id is not None
    assert response.email == request.email
    assert response.role == "recruiter"


def test_recruiter_has_no_candidate_profile(db):
    response = register_user(
        db,
        make_request(role="recruiter"),
    )

    profile = db.scalar(select(CandidateProfile).where(CandidateProfile.user_id == response.id))

    assert profile is None


def test_password_is_hashed(db):
    response = register_user(db, make_request())

    user = db.get(User, response.id)

    assert user is not None
    assert user.password_hash != TEST_PASSWORD
    assert user.password_hash.startswith("$argon2id$")


def test_stored_password_verification(db):
    response = register_user(db, make_request())

    user = db.get(User, response.id)

    assert verify_password(
        TEST_PASSWORD,
        user.password_hash,
    )


def test_incorrect_password_rejected(db):
    response = register_user(db, make_request())

    user = db.get(User, response.id)

    assert not verify_password(
        "Incorrect-Password-2026!",
        user.password_hash,
    )


def test_new_account_is_active(db):
    response = register_user(db, make_request())

    assert response.is_active is True


def test_new_account_email_is_unverified(db):
    response = register_user(db, make_request())

    assert response.is_email_verified is False


def test_duplicate_email_rejected(db):
    request = make_request()

    register_user(db, request)

    with pytest.raises(DuplicateEmailError):
        register_user(db, request)


def test_duplicate_email_across_roles_rejected(db):
    request = make_request()

    register_user(db, request)

    duplicate = make_request(
        role="recruiter",
        email=request.email,
    )

    with pytest.raises(DuplicateEmailError):
        register_user(db, duplicate)


def test_normalized_duplicate_email_rejected(db):
    request = make_request()

    register_user(db, request)

    duplicate = make_request(
        email=f"  {request.email.upper()}  ",
    )

    with pytest.raises(DuplicateEmailError):
        register_user(db, duplicate)


def test_duplicate_does_not_create_extra_user(db):
    request = make_request()

    register_user(db, request)

    with pytest.raises(DuplicateEmailError):
        register_user(db, request)

    count = db.scalar(select(func.count()).select_from(User).where(User.email == request.email))

    assert count == 1


def test_duplicate_does_not_create_extra_profile(db):
    request = make_request()

    response = register_user(db, request)

    with pytest.raises(DuplicateEmailError):
        register_user(db, request)

    count = db.scalar(
        select(func.count())
        .select_from(CandidateProfile)
        .where(CandidateProfile.user_id == response.id)
    )

    assert count == 1


def test_session_reusable_after_duplicate(db):
    request = make_request()

    register_user(db, request)

    with pytest.raises(DuplicateEmailError):
        register_user(db, request)

    assert not db.in_transaction()

    response = register_user(db, make_request())

    assert response.id is not None


@pytest.mark.parametrize(
    "role",
    ["admin", "superadmin", "unknown"],
)
def test_service_rejects_prohibited_roles(db, role):
    request = make_request().model_copy(update={"role": role})

    with pytest.raises(InvalidRegistrationRoleError):
        register_user(db, request)

    assert not db.in_transaction()

    user = db.scalar(select(User).where(User.email == request.email))

    assert user is None


def test_response_excludes_sensitive_fields(db):
    response = register_user(db, make_request())

    data = response.model_dump()

    assert "password" not in data
    assert "password_hash" not in data
    assert TEST_PASSWORD not in response.model_dump_json()


def test_registration_timestamps(db):
    response = register_user(db, make_request())

    user = db.get(User, response.id)

    assert user.created_at is not None
    assert user.updated_at is not None
    assert user.created_at.utcoffset() is not None
    assert user.updated_at.utcoffset() is not None


def test_unique_password_salts(db):
    first = register_user(db, make_request())
    second = register_user(db, make_request())

    first_user = db.get(User, first.id)
    second_user = db.get(User, second.id)

    assert first_user.password_hash != second_user.password_hash

    assert verify_password(
        TEST_PASSWORD,
        first_user.password_hash,
    )

    assert verify_password(
        TEST_PASSWORD,
        second_user.password_hash,
    )


def test_existing_transaction_rejected(db):
    request = make_request()

    with db.begin():
        with pytest.raises(
            RuntimeError,
            match="active transaction",
        ):
            register_user(db, request)

        user = db.scalar(select(User).where(User.email == request.email))

        assert user is None


def test_candidate_profile_failure_rolls_back_user(
    db,
    monkeypatch,
):
    request = make_request()

    def fail_profile_creation(*args, **kwargs):
        raise RuntimeError("Simulated profile creation failure")

    monkeypatch.setattr(
        "backend.services.auth.CandidateProfile",
        fail_profile_creation,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated profile creation failure",
    ):
        register_user(db, request)

    assert not db.in_transaction()

    user = db.scalar(select(User).where(User.email == request.email))

    assert user is None


def test_response_failure_rolls_back_registration(
    db,
    monkeypatch,
):
    request = make_request()

    def fail_response_validation(*args, **kwargs):
        raise RuntimeError("Simulated response validation failure")

    monkeypatch.setattr(
        "backend.services.auth.UserResponse.model_validate",
        fail_response_validation,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated response validation failure",
    ):
        register_user(db, request)

    assert not db.in_transaction()

    user = db.scalar(select(User).where(User.email == request.email))

    assert user is None


def make_login_request(
    email,
    password=TEST_PASSWORD,
):
    """Create a validated login request."""

    return LoginRequest(
        email=email,
        password=password,
    )


@pytest.mark.parametrize(
    "role",
    ["candidate", "recruiter"],
)
def test_successful_login(db, role):
    request = make_request(role=role)

    registered = register_user(db, request)

    response = login_user(
        db,
        make_login_request(request.email),
    )

    assert response.user.id == registered.id
    assert response.user.email == request.email
    assert response.user.role == role
    assert response.access_token
    assert response.token_type == "bearer"


def test_login_token_contains_correct_user_id(db):
    request = make_request()

    registered = register_user(db, request)

    response = login_user(
        db,
        make_login_request(request.email),
    )

    claims = decode_access_token(response.access_token)

    assert claims.user_id == registered.id


def test_login_token_expiration(db):
    request = make_request()

    register_user(db, request)

    response = login_user(
        db,
        make_login_request(request.email),
    )

    settings = get_settings()

    expected_seconds = settings.jwt_access_token_expire_minutes * 60

    claims = decode_access_token(response.access_token)

    lifetime = (claims.expires_at - claims.issued_at).total_seconds()

    assert response.expires_in == expected_seconds
    assert lifetime == expected_seconds


def test_multiple_logins_generate_unique_tokens(db):
    request = make_request()

    register_user(db, request)

    first = login_user(
        db,
        make_login_request(request.email),
    )

    second = login_user(
        db,
        make_login_request(request.email),
    )

    first_claims = decode_access_token(first.access_token)

    second_claims = decode_access_token(second.access_token)

    assert first.access_token != second.access_token
    assert first_claims.token_id != second_claims.token_id
    assert first_claims.user_id == second_claims.user_id


def test_login_email_normalization(db):
    request = make_request()

    registered = register_user(db, request)

    response = login_user(
        db,
        make_login_request(f"  {request.email.upper()}  "),
    )

    assert response.user.id == registered.id


def test_login_incorrect_password(db):
    request = make_request()

    register_user(db, request)

    with pytest.raises(
        InvalidCredentialsError,
        match="Invalid email or password",
    ):
        login_user(
            db,
            make_login_request(
                request.email,
                "Incorrect-Password-2026!",
            ),
        )

    assert not db.in_transaction()


def test_login_unknown_email(db):
    email = f"unknown-{uuid4().hex}@example.com"

    with pytest.raises(
        InvalidCredentialsError,
        match="Invalid email or password",
    ):
        login_user(
            db,
            make_login_request(email),
        )

    assert not db.in_transaction()


def test_unknown_account_uses_dummy_hash(
    db,
    monkeypatch,
):
    calls = []

    def fake_verify(password, password_hash):
        calls.append((password, password_hash))
        return False

    monkeypatch.setattr(
        "backend.services.auth.verify_password",
        fake_verify,
    )

    email = f"unknown-{uuid4().hex}@example.com"

    with pytest.raises(InvalidCredentialsError):
        login_user(
            db,
            make_login_request(email),
        )

    assert calls == [(TEST_PASSWORD, DUMMY_PASSWORD_HASH)]


def test_dummy_hash_match_does_not_authenticate(
    db,
    monkeypatch,
):
    monkeypatch.setattr(
        "backend.services.auth.verify_password",
        lambda *args: True,
    )

    email = f"unknown-{uuid4().hex}@example.com"

    with pytest.raises(InvalidCredentialsError):
        login_user(
            db,
            make_login_request(email),
        )


def test_inactive_account_cannot_login(db):
    request = make_request()

    registered = register_user(db, request)

    with db.begin():
        user = db.get(User, registered.id)
        user.is_active = False

    with pytest.raises(
        InvalidCredentialsError,
        match="Invalid email or password",
    ):
        login_user(
            db,
            make_login_request(request.email),
        )

    assert not db.in_transaction()


def test_unverified_email_can_login(db):
    request = make_request()

    registered = register_user(db, request)

    assert registered.is_email_verified is False

    response = login_user(
        db,
        make_login_request(request.email),
    )

    assert response.access_token
    assert response.user.is_email_verified is False


def test_existing_admin_can_login(db):
    request = make_request()

    registered = register_user(
        db,
        make_request(
            role="recruiter",
            email=request.email,
        ),
    )

    with db.begin():
        user = db.get(User, registered.id)
        user.role = "admin"

    response = login_user(
        db,
        make_login_request(request.email),
    )

    assert response.user.role == "admin"
    assert response.user.id == registered.id


def test_login_response_excludes_password(db):
    request = make_request()

    registered = register_user(db, request)

    with db.begin():
        user = db.get(User, registered.id)
        stored_hash = user.password_hash

    response = login_user(
        db,
        make_login_request(request.email),
    )

    serialized = response.model_dump()

    assert "password" not in serialized
    assert "password_hash" not in serialized

    assert "password" not in serialized["user"]
    assert "password_hash" not in serialized["user"]

    assert TEST_PASSWORD not in response.model_dump_json()
    assert stored_hash not in response.model_dump_json()


def test_login_preserves_password_whitespace(db):
    password = "  CareerIntel Test Password  "

    request = make_request(password=password)

    registered = register_user(db, request)

    response = login_user(
        db,
        make_login_request(
            request.email,
            password,
        ),
    )

    assert response.user.id == registered.id

    with pytest.raises(InvalidCredentialsError):
        login_user(
            db,
            make_login_request(
                request.email,
                password.strip(),
            ),
        )


def test_session_reusable_after_failed_login(db):
    request = make_request()

    registered = register_user(db, request)

    with pytest.raises(InvalidCredentialsError):
        login_user(
            db,
            make_login_request(
                request.email,
                "Incorrect-Password-2026!",
            ),
        )

    assert not db.in_transaction()

    response = login_user(
        db,
        make_login_request(request.email),
    )

    assert response.user.id == registered.id


def test_login_rejects_existing_transaction(db):
    request = make_request()

    register_user(db, request)

    with (
        db.begin(),
        pytest.raises(
            RuntimeError,
            match="active transaction",
        ),
    ):
        login_user(
            db,
            make_login_request(request.email),
        )


def test_current_password_hash_is_preserved(db):
    request = make_request()

    registered = register_user(db, request)

    with db.begin():
        user = db.get(User, registered.id)
        original_hash = user.password_hash

    login_user(
        db,
        make_login_request(request.email),
    )

    with db.begin():
        user = db.get(User, registered.id)

        assert user.password_hash == original_hash


def test_outdated_password_hash_is_upgraded(db):
    request = make_request()

    registered = register_user(db, request)

    old_hasher = PasswordHasher(
        time_cost=1,
        memory_cost=8192,
        parallelism=1,
        hash_len=32,
        salt_len=16,
        type=Type.ID,
    )

    old_hash = old_hasher.hash(TEST_PASSWORD)

    assert password_needs_rehash(old_hash)

    with db.begin():
        user = db.get(User, registered.id)
        user.password_hash = old_hash

    response = login_user(
        db,
        make_login_request(request.email),
    )

    assert response.user.id == registered.id

    with db.begin():
        user = db.get(User, registered.id)

        assert user.password_hash != old_hash

        assert not password_needs_rehash(user.password_hash)

        assert verify_password(
            TEST_PASSWORD,
            user.password_hash,
        )


def test_short_existing_password_can_login(db):
    request = make_request()

    registered = register_user(db, request)

    old_password = "short"

    old_hasher = PasswordHasher(
        time_cost=1,
        memory_cost=8192,
        parallelism=1,
        type=Type.ID,
    )

    old_hash = old_hasher.hash(old_password)

    with db.begin():
        user = db.get(User, registered.id)
        user.password_hash = old_hash

    response = login_user(
        db,
        make_login_request(
            request.email,
            old_password,
        ),
    )

    assert response.user.id == registered.id

    with db.begin():
        user = db.get(User, registered.id)

        assert user.password_hash == old_hash


def test_failed_login_does_not_upgrade_hash(db):
    request = make_request()

    registered = register_user(db, request)

    old_hasher = PasswordHasher(
        time_cost=1,
        memory_cost=8192,
        parallelism=1,
        type=Type.ID,
    )

    old_hash = old_hasher.hash(TEST_PASSWORD)

    with db.begin():
        user = db.get(User, registered.id)
        user.password_hash = old_hash

    with pytest.raises(InvalidCredentialsError):
        login_user(
            db,
            make_login_request(
                request.email,
                "Incorrect-Password-2026!",
            ),
        )

    with db.begin():
        user = db.get(User, registered.id)

        assert user.password_hash == old_hash


def test_token_failure_rolls_back_password_upgrade(
    db,
    monkeypatch,
):
    request = make_request()

    registered = register_user(db, request)

    old_hasher = PasswordHasher(
        time_cost=1,
        memory_cost=8192,
        parallelism=1,
        type=Type.ID,
    )

    old_hash = old_hasher.hash(TEST_PASSWORD)

    with db.begin():
        user = db.get(User, registered.id)
        user.password_hash = old_hash

    def fail_token_creation(*args, **kwargs):
        raise RuntimeError("Simulated token generation failure")

    monkeypatch.setattr(
        "backend.services.auth.create_access_token",
        fail_token_creation,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated token generation failure",
    ):
        login_user(
            db,
            make_login_request(request.email),
        )

    assert not db.in_transaction()

    with db.begin():
        user = db.get(User, registered.id)

        assert user.password_hash == old_hash


def test_login_does_not_create_additional_records(db):
    request = make_request()

    registered = register_user(db, request)

    for _ in range(3):
        login_user(
            db,
            make_login_request(request.email),
        )

    user_count = db.scalar(
        select(func.count()).select_from(User).where(User.email == request.email)
    )

    profile_count = db.scalar(
        select(func.count())
        .select_from(CandidateProfile)
        .where(CandidateProfile.user_id == registered.id)
    )

    assert user_count == 1
    assert profile_count == 1
