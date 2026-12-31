from argon2 import PasswordHasher, Type
from argon2.exceptions import (
    InvalidHashError,
    VerificationError,
    VerifyMismatchError,
)

MIN_PASSWORD_LENGTH = 15
MAX_PASSWORD_LENGTH = 128

password_hasher = PasswordHasher(
    time_cost=3,
    memory_cost=65536,
    parallelism=4,
    hash_len=32,
    salt_len=16,
    type=Type.ID,
)


def validate_password(password: str) -> None:
    """Validate password length before hashing."""

    if not isinstance(password, str):
        raise TypeError("Password must be a string.")

    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must contain at least {MIN_PASSWORD_LENGTH} characters.")

    if len(password) > MAX_PASSWORD_LENGTH:
        raise ValueError(f"Password must not exceed {MAX_PASSWORD_LENGTH} characters.")


def hash_password(password: str) -> str:
    """Generate a salted Argon2id password hash."""

    validate_password(password)

    return password_hasher.hash(password)


def verify_password(
    password: str,
    password_hash: str,
) -> bool:
    """Verify a password against its stored hash."""

    if not isinstance(password, str):
        return False

    if not isinstance(password_hash, str):
        return False

    if not password or len(password) > MAX_PASSWORD_LENGTH:
        return False

    if not password_hash.startswith("$argon2id$"):
        return False

    try:
        return password_hasher.verify(
            password_hash,
            password,
        )

    except (
        VerifyMismatchError,
        VerificationError,
        InvalidHashError,
    ):
        return False


def password_needs_rehash(password_hash: str) -> bool:
    """Check whether a stored hash needs upgrading."""

    return password_hasher.check_needs_rehash(password_hash)
