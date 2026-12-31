from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import (
    HTTPAuthorizationCredentials,
    HTTPBearer,
)
from sqlalchemy.orm import Session

from backend.models.user import User, UserRole
from backend.postgres import get_db
from backend.tokens import (
    TokenValidationError,
    decode_access_token,
)

bearer_scheme = HTTPBearer(
    scheme_name="CareerIntelBearer",
    description="CareerIntel JWT access token",
    auto_error=False,
)


DatabaseSession = Annotated[
    Session,
    Depends(get_db),
]


BearerCredentials = Annotated[
    HTTPAuthorizationCredentials | None,
    Depends(bearer_scheme),
]


def authentication_error() -> HTTPException:
    """Return a consistent authentication error."""

    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing access token.",
        headers={
            "WWW-Authenticate": "Bearer",
        },
    )


def get_current_user(
    credentials: BearerCredentials,
    db: DatabaseSession,
) -> User:
    """Authenticate a Bearer token and retrieve its active user."""

    if credentials is None:
        raise authentication_error()

    if credentials.scheme.lower() != "bearer":
        raise authentication_error()

    try:
        claims = decode_access_token(credentials.credentials)

    except TokenValidationError:
        raise authentication_error() from None

    user = db.get(
        User,
        claims.user_id,
        populate_existing=True,
    )

    if user is None or not user.is_active:
        raise authentication_error()

    return user


CurrentUser = Annotated[
    User,
    Depends(get_current_user),
]


def require_roles(
    *allowed_roles: UserRole,
) -> Callable[..., User]:
    """Create a dependency enforcing allowed platform roles."""

    if not allowed_roles:
        raise ValueError("At least one allowed role is required.")

    if any(not isinstance(role, UserRole) for role in allowed_roles):
        raise TypeError("Allowed roles must be UserRole values.")

    allowed_values = frozenset(role.value for role in allowed_roles)

    def check_role(
        current_user: CurrentUser,
    ) -> User:
        """Reject authenticated users without permission."""

        if current_user.role not in allowed_values:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions.",
            )

        return current_user

    return check_role


require_candidate = require_roles(
    UserRole.CANDIDATE,
)


require_recruiter = require_roles(
    UserRole.RECRUITER,
)


require_admin = require_roles(
    UserRole.ADMIN,
)


CandidateUser = Annotated[
    User,
    Depends(require_candidate),
]


RecruiterUser = Annotated[
    User,
    Depends(require_recruiter),
]


AdminUser = Annotated[
    User,
    Depends(require_admin),
]
