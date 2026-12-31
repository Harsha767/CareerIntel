from collections.abc import Callable

from fastapi import APIRouter, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from backend.dependencies import CurrentUser, DatabaseSession
from backend.schemas.auth import (
    LoginRequest,
    RegisterRequest,
    TokenResponse,
    UserResponse,
)
from backend.services.auth import (
    DuplicateEmailError,
    InvalidCredentialsError,
    InvalidRegistrationRoleError,
    login_user,
    register_user,
)


class AuthRoute(APIRoute):
    """Prevent sensitive request values from appearing in validation errors."""

    def get_route_handler(self) -> Callable:
        original_handler = super().get_route_handler()

        async def safe_route_handler(
            request: Request,
        ) -> Response:
            try:
                return await original_handler(request)

            except RequestValidationError:
                return JSONResponse(
                    status_code=422,
                    content={
                        "detail": "Invalid authentication request.",
                    },
                    headers={
                        "Cache-Control": "no-store",
                    },
                )

        return safe_route_handler


router = APIRouter(
    prefix="/api/v2/auth",
    tags=["Authentication V2"],
    route_class=AuthRoute,
)


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new account",
    responses={
        409: {"description": "Email already registered"},
        422: {"description": "Invalid registration request"},
    },
)
def register(
    request: RegisterRequest,
    db: DatabaseSession,
    response: Response,
) -> UserResponse:
    """Register a candidate or recruiter account."""

    response.headers["Cache-Control"] = "no-store"

    if "\x00" in request.full_name:
        raise HTTPException(
            status_code=422,
            detail="Invalid authentication request.",
        )

    try:
        return register_user(db, request)

    except DuplicateEmailError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        ) from None

    except InvalidRegistrationRoleError:
        raise HTTPException(
            status_code=422,
            detail="This account role cannot be registered publicly.",
        ) from None


@router.post(
    "/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate an account",
    responses={
        401: {"description": "Invalid credentials"},
        422: {"description": "Invalid login request"},
    },
)
def login(
    request: LoginRequest,
    db: DatabaseSession,
    response: Response,
) -> TokenResponse:
    """Authenticate an active account and issue an access token."""

    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"

    try:
        return login_user(db, request)

    except InvalidCredentialsError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={
                "WWW-Authenticate": "Bearer",
                "Cache-Control": "no-store",
            },
        ) from None


@router.get(
    "/me",
    response_model=UserResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve the authenticated user",
    responses={
        401: {"description": "Invalid or missing access token"},
    },
)
def me(
    current_user: CurrentUser,
    response: Response,
) -> UserResponse:
    """Return the authenticated user's public account information."""

    response.headers["Cache-Control"] = "no-store"

    return UserResponse.model_validate(current_user)
