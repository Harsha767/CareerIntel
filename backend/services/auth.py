from secrets import token_hex

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from backend.models.candidate_profile import CandidateProfile
from backend.models.user import User, UserRole
from backend.schemas.auth import (
    LoginRequest,
    RegisterRequest,
    TokenResponse,
    UserResponse,
)
from backend.security import (
    MIN_PASSWORD_LENGTH,
    hash_password,
    password_needs_rehash,
    verify_password,
)
from backend.settings import get_settings
from backend.tokens import create_access_token


class AuthServiceError(Exception):
    """Base exception for authentication service errors."""


class DuplicateEmailError(AuthServiceError):
    """Raised when an email address is already registered."""


class InvalidRegistrationRoleError(AuthServiceError):
    """Raised when a prohibited registration role is requested."""


class InvalidCredentialsError(AuthServiceError):
    """Raised when authentication credentials are invalid."""


# Generated once per process using the current Argon2id policy.
# Used to reduce timing differences for nonexistent accounts.
DUMMY_PASSWORD_HASH = hash_password(token_hex(32))


def register_user(
    db: Session,
    request: RegisterRequest,
) -> UserResponse:
    """Register a user and create any required candidate profile.

    The service owns the registration transaction. The supplied
    session must not already have an active transaction.
    """

    if request.role not in (
        UserRole.CANDIDATE.value,
        UserRole.RECRUITER.value,
    ):
        raise InvalidRegistrationRoleError("This account role cannot be registered publicly.")

    if db.in_transaction():
        raise RuntimeError("Registration requires a session without an active transaction.")

    role = UserRole(request.role)

    password_hash = hash_password(request.password.get_secret_value())

    with db.begin():
        statement = (
            insert(User)
            .values(
                email=request.email,
                password_hash=password_hash,
                full_name=request.full_name,
                role=role.value,
                is_active=True,
                is_email_verified=False,
            )
            .on_conflict_do_nothing(index_elements=[User.email])
            .returning(User)
        )

        user = db.execute(statement).scalar_one_or_none()

        if user is None:
            raise DuplicateEmailError("An account with this email already exists.")

        if role == UserRole.CANDIDATE:
            candidate_profile = CandidateProfile(
                user_id=user.id,
                is_open_to_work=False,
            )

            db.add(candidate_profile)

        db.flush()

        response = UserResponse.model_validate(user)

    return response


def login_user(
    db: Session,
    request: LoginRequest,
) -> TokenResponse:
    """Authenticate an active user and issue a JWT access token.

    The service owns the login transaction. The supplied
    session must not already have an active transaction.
    """

    if db.in_transaction():
        raise RuntimeError("Login requires a session without an active transaction.")

    password = request.password.get_secret_value()

    with db.begin():
        user = db.scalar(select(User).where(User.email == request.email))

        if user is None:
            verify_password(
                password,
                DUMMY_PASSWORD_HASH,
            )

            raise InvalidCredentialsError("Invalid email or password.")

        password_valid = verify_password(
            password,
            user.password_hash,
        )

        if not password_valid or not user.is_active:
            raise InvalidCredentialsError("Invalid email or password.")

        if len(password) >= MIN_PASSWORD_LENGTH and password_needs_rehash(user.password_hash):
            user.password_hash = hash_password(password)

            db.flush()

        settings = get_settings()

        access_token = create_access_token(
            user.id,
            settings=settings,
        )

        response = TokenResponse(
            access_token=access_token,
            token_type="bearer",
            expires_in=(settings.jwt_access_token_expire_minutes * 60),
            user=UserResponse.model_validate(user),
        )

    return response
