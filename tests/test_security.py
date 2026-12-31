import pytest

from backend.security import (
    hash_password,
    password_needs_rehash,
    validate_password,
    verify_password,
)

TEST_PASSWORD = "CareerIntel-Test-Password-2026"


def test_argon2id_hash_generation():
    result = hash_password(TEST_PASSWORD)

    assert result.startswith("$argon2id$")
    assert result != TEST_PASSWORD


def test_correct_password_verification():
    result = hash_password(TEST_PASSWORD)

    assert verify_password(TEST_PASSWORD, result)


def test_incorrect_password_rejected():
    result = hash_password(TEST_PASSWORD)

    assert not verify_password(
        "Incorrect-Test-Password",
        result,
    )


def test_random_salt_generation():
    first = hash_password(TEST_PASSWORD)
    second = hash_password(TEST_PASSWORD)

    assert first != second
    assert verify_password(TEST_PASSWORD, first)
    assert verify_password(TEST_PASSWORD, second)


def test_hash_fits_database_column():
    result = hash_password(TEST_PASSWORD)

    assert len(result) <= 255


def test_current_hash_does_not_need_rehash():
    result = hash_password(TEST_PASSWORD)

    assert not password_needs_rehash(result)


@pytest.mark.parametrize(
    "password",
    [
        "",
        "short",
        "x" * 14,
        "x" * 129,
    ],
)
def test_invalid_password_length(password):
    with pytest.raises(ValueError):
        hash_password(password)


@pytest.mark.parametrize(
    "password",
    [
        "x" * 15,
        "x" * 128,
    ],
)
def test_valid_password_boundaries(password):
    validate_password(password)


@pytest.mark.parametrize(
    "invalid_hash",
    [
        "",
        "invalid-hash",
        "$argon2id$invalid",
        TEST_PASSWORD,
    ],
)
def test_invalid_hash_rejected(invalid_hash):
    assert not verify_password(
        TEST_PASSWORD,
        invalid_hash,
    )


def test_empty_password_rejected():
    result = hash_password(TEST_PASSWORD)

    assert not verify_password("", result)


def test_oversized_password_rejected():
    result = hash_password(TEST_PASSWORD)

    assert not verify_password("x" * 129, result)


def test_unicode_password_supported():
    password = "CareerIntel-安全-Password-2026"

    result = hash_password(password)

    assert verify_password(password, result)


def test_password_is_case_sensitive():
    result = hash_password(TEST_PASSWORD)

    assert not verify_password(
        TEST_PASSWORD.lower(),
        result,
    )


def test_password_whitespace_preserved():
    password = "  CareerIntel-Test-Password  "

    result = hash_password(password)

    assert verify_password(password, result)
    assert not verify_password(password.strip(), result)
