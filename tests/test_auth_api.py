import os
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select

from backend.models.candidate_profile import CandidateProfile
from backend.models.user import User
from backend.postgres import get_engine
from backend.routers.auth import router
from backend.security import verify_password
from backend.settings import get_settings

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_POSTGRES_TESTS") != "1",
    reason="PostgreSQL integration tests require explicit opt-in.",
)

BASE_URL = "/api/v2/auth"
TEST_PASSWORD = "CareerIntel-API-Test-2026!"


@pytest.fixture
def engine():
    database_engine = get_engine()

    assert database_engine.dialect.name == "postgresql"
    assert database_engine.url.database == "careerintel_v2"
    assert database_engine.url.host in (
        "127.0.0.1",
        "localhost",
    )

    return database_engine


@pytest.fixture
def client(engine):
    """Test the real authentication router."""

    app = FastAPI()
    app.include_router(router)

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def make_account(engine):
    """Generate isolated accounts and clean them up."""

    emails = []

    def factory(role="candidate", **overrides):
        email = f"api-test-{uuid4().hex}@example.com"

        payload = {
            "email": email,
            "password": TEST_PASSWORD,
            "full_name": "CareerIntel API Test User",
            "role": role,
        }

        payload.update(overrides)

        emails.append(payload["email"])

        return payload

    yield factory

    if emails:
        with engine.begin() as connection:
            connection.execute(delete(User).where(User.email.in_(emails)))

        with engine.connect() as connection:
            remaining = connection.execute(
                select(func.count()).select_from(User).where(User.email.in_(emails))
            ).scalar_one()

            assert remaining == 0


def register(client, payload):
    return client.post(
        f"{BASE_URL}/register",
        json=payload,
    )


def login(client, email, password=TEST_PASSWORD):
    return client.post(
        f"{BASE_URL}/login",
        json={
            "email": email,
            "password": password,
        },
    )


def current_user(client, token=None):
    headers = {}

    if token is not None:
        headers["Authorization"] = f"Bearer {token}"

    return client.get(
        f"{BASE_URL}/me",
        headers=headers,
    )


def assert_private_response(response):
    assert TEST_PASSWORD not in response.text
    assert '"password"' not in response.text
    assert '"password_hash"' not in response.text


def assert_unauthorized(response):
    assert response.status_code == 401

    assert response.json() == {
        "detail": "Invalid or missing access token.",
    }

    assert response.headers["WWW-Authenticate"] == "Bearer"


@pytest.fixture
def registered_account(client, make_account):
    payload = make_account()

    response = register(client, payload)

    assert response.status_code == 201

    return payload, response.json()


@pytest.fixture
def authenticated_account(client, registered_account):
    payload, user = registered_account

    response = login(client, payload["email"])

    assert response.status_code == 200

    return payload, user, response.json()["access_token"]


def test_candidate_registration(client, make_account):
    payload = make_account()

    response = register(client, payload)

    assert response.status_code == 201

    body = response.json()

    assert body["email"] == payload["email"]
    assert body["role"] == "candidate"
    assert body["is_active"] is True
    assert body["is_email_verified"] is False

    assert_private_response(response)


def test_recruiter_registration(client, make_account):
    payload = make_account(role="recruiter")

    response = register(client, payload)

    assert response.status_code == 201
    assert response.json()["role"] == "recruiter"

    assert_private_response(response)


def test_candidate_profile_persisted(
    engine,
    registered_account,
):
    payload, user = registered_account

    with engine.connect() as connection:
        record = (
            connection.execute(select(User.__table__).where(User.email == payload["email"]))
            .mappings()
            .one()
        )

        assert str(record["id"]) == user["id"]

        count = connection.execute(
            select(func.count())
            .select_from(CandidateProfile)
            .where(CandidateProfile.user_id == record["id"])
        ).scalar_one()

        assert count == 1


def test_recruiter_has_no_candidate_profile(
    client,
    engine,
    make_account,
):
    payload = make_account(role="recruiter")

    response = register(client, payload)

    assert response.status_code == 201

    with engine.connect() as connection:
        user_id = connection.execute(
            select(User.id).where(User.email == payload["email"])
        ).scalar_one()

        count = connection.execute(
            select(func.count())
            .select_from(CandidateProfile)
            .where(CandidateProfile.user_id == user_id)
        ).scalar_one()

        assert count == 0


def test_password_hash_persisted(
    engine,
    registered_account,
):
    payload, _ = registered_account

    with engine.connect() as connection:
        password_hash = connection.execute(
            select(User.password_hash).where(User.email == payload["email"])
        ).scalar_one()

    assert password_hash.startswith("$argon2id$")
    assert password_hash != TEST_PASSWORD

    assert verify_password(
        TEST_PASSWORD,
        password_hash,
    )


def test_duplicate_registration(
    client,
    registered_account,
):
    payload, _ = registered_account

    response = register(client, payload)

    assert response.status_code == 409

    assert response.json() == {
        "detail": "An account with this email already exists.",
    }


def test_duplicate_email_normalization(
    client,
    registered_account,
):
    payload, _ = registered_account

    response = register(
        client,
        {
            **payload,
            "email": f" {payload['email'].upper()} ",
        },
    )

    assert response.status_code == 409


@pytest.mark.parametrize(
    "role",
    ["admin", "superadmin", "unknown"],
)
def test_prohibited_public_roles(
    client,
    make_account,
    role,
):
    response = register(
        client,
        make_account(role=role),
    )

    assert response.status_code == 422

    assert response.json() == {
        "detail": "Invalid authentication request.",
    }

    assert_private_response(response)


@pytest.mark.parametrize(
    "overrides",
    [
        {"password": "short"},
        {"password": "x" * 129},
        {"full_name": ""},
        {"full_name": "   "},
        {"full_name": "Invalid\x00Name"},
        {"full_name": "x" * 101},
        {"unexpected_field": "sensitive-value"},
    ],
)
def test_invalid_registration_request(
    client,
    make_account,
    overrides,
):
    response = register(
        client,
        make_account(**overrides),
    )

    assert response.status_code == 422

    assert response.json() == {
        "detail": "Invalid authentication request.",
    }

    assert_private_response(response)


def test_invalid_email_validation(
    client,
    make_account,
):
    payload = make_account()

    payload["email"] = "invalid-email"

    response = register(client, payload)

    assert response.status_code == 422
    assert_private_response(response)


def test_validation_does_not_echo_password(
    client,
    make_account,
):
    secret_marker = "Sensitive-Test-Marker-2026!"

    payload = make_account(
        password=secret_marker,
        full_name="",
    )

    response = register(client, payload)

    assert response.status_code == 422
    assert secret_marker not in response.text

    assert response.json() == {
        "detail": "Invalid authentication request.",
    }


def test_malformed_json_rejected(client):
    response = client.post(
        f"{BASE_URL}/register",
        content='{"password": "private-marker",',
        headers={
            "Content-Type": "application/json",
        },
    )

    assert response.status_code == 422
    assert "private-marker" not in response.text


@pytest.mark.parametrize(
    "role",
    ["candidate", "recruiter"],
)
def test_successful_login(
    client,
    make_account,
    role,
):
    payload = make_account(role=role)

    registration = register(client, payload)

    assert registration.status_code == 201

    response = login(client, payload["email"])

    assert response.status_code == 200

    body = response.json()

    assert body["token_type"] == "bearer"
    assert len(body["access_token"].split(".")) == 3

    assert body["expires_in"] == (get_settings().jwt_access_token_expire_minutes * 60)

    assert body["user"]["id"] == registration.json()["id"]
    assert body["user"]["role"] == role

    assert_private_response(response)


def test_incorrect_password(
    client,
    registered_account,
):
    payload, _ = registered_account

    response = login(
        client,
        payload["email"],
        "Incorrect-Password-2026!",
    )

    assert response.status_code == 401

    assert response.json() == {
        "detail": "Invalid email or password.",
    }


def test_unknown_account(client):
    response = login(
        client,
        f"unknown-{uuid4().hex}@example.com",
    )

    assert response.status_code == 401

    assert response.json() == {
        "detail": "Invalid email or password.",
    }


def test_invalid_login_request(client):
    response = client.post(
        f"{BASE_URL}/login",
        json={
            "email": "invalid-email",
            "password": TEST_PASSWORD,
        },
    )

    assert response.status_code == 422
    assert_private_response(response)


def test_login_response_not_cacheable(
    client,
    registered_account,
):
    payload, _ = registered_account

    response = login(client, payload["email"])

    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert response.headers["Pragma"] == "no-cache"


def test_registration_response_not_cacheable(
    client,
    make_account,
):
    response = register(client, make_account())

    assert response.status_code == 201
    assert response.headers["Cache-Control"] == "no-store"


def test_missing_bearer_token(client):
    assert_unauthorized(current_user(client))


@pytest.mark.parametrize(
    "token",
    ["invalid-token", "a.b.c", "x" * 4097],
)
def test_invalid_bearer_tokens(client, token):
    assert_unauthorized(current_user(client, token))


def test_wrong_authorization_scheme(client):
    response = client.get(
        f"{BASE_URL}/me",
        headers={
            "Authorization": "Basic invalid-credentials",
        },
    )

    assert_unauthorized(response)


def test_authenticated_current_user(
    client,
    authenticated_account,
):
    payload, user, token = authenticated_account

    response = current_user(client, token)

    assert response.status_code == 200

    body = response.json()

    assert body["id"] == user["id"]
    assert body["email"] == payload["email"]
    assert body["role"] == "candidate"

    assert_private_response(response)


def test_current_user_not_cacheable(
    client,
    authenticated_account,
):
    _, _, token = authenticated_account

    response = current_user(client, token)

    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"


def test_tampered_token(
    client,
    authenticated_account,
):
    _, _, token = authenticated_account

    header, payload, signature = token.split(".")

    replacement = "A" if signature[0] != "A" else "B"

    tampered = f"{header}.{payload}.{replacement}{signature[1:]}"

    assert_unauthorized(current_user(client, tampered))


def test_expired_token(
    client,
    authenticated_account,
):
    _, _, token = authenticated_account

    settings = get_settings()

    secret = settings.jwt_secret_key.get_secret_value()

    payload = jwt.decode(
        token,
        secret,
        algorithms=["HS256"],
        issuer=settings.jwt_issuer,
        audience=settings.jwt_audience,
    )

    now = datetime.now(timezone.utc)

    payload["iat"] = int((now - timedelta(minutes=2)).timestamp())

    payload["nbf"] = payload["iat"]

    payload["exp"] = int((now - timedelta(minutes=1)).timestamp())

    expired_token = jwt.encode(
        payload,
        secret,
        algorithm="HS256",
    )

    assert_unauthorized(current_user(client, expired_token))


def test_inactive_account_login_rejected(
    client,
    engine,
    registered_account,
):
    payload, _ = registered_account

    with engine.begin() as connection:
        connection.execute(
            User.__table__.update().where(User.email == payload["email"]).values(is_active=False)
        )

    response = login(client, payload["email"])

    assert response.status_code == 401

    assert response.json() == {
        "detail": "Invalid email or password.",
    }


def test_existing_token_rejected_after_deactivation(
    client,
    engine,
    authenticated_account,
):
    payload, _, token = authenticated_account

    with engine.begin() as connection:
        connection.execute(
            User.__table__.update().where(User.email == payload["email"]).values(is_active=False)
        )

    assert_unauthorized(current_user(client, token))


def test_existing_token_rejected_after_account_deletion(
    client,
    engine,
    authenticated_account,
):
    payload, _, token = authenticated_account

    with engine.begin() as connection:
        connection.execute(delete(User).where(User.email == payload["email"]))

    assert_unauthorized(current_user(client, token))


def test_current_role_retrieved_from_database(
    client,
    engine,
    authenticated_account,
):
    payload, _, token = authenticated_account

    with engine.begin() as connection:
        connection.execute(
            User.__table__.update().where(User.email == payload["email"]).values(role="recruiter")
        )

    response = current_user(client, token)

    assert response.status_code == 200
    assert response.json()["role"] == "recruiter"


def test_repeated_login_issues_unique_tokens(
    client,
    registered_account,
):
    payload, _ = registered_account

    first = login(client, payload["email"])
    second = login(client, payload["email"])

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.json()["access_token"] != second.json()["access_token"]
