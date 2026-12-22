"""Fixture passwords are write-only secrets (feature 12, AC1).

A fixture customer may carry a password (8 to 128 characters, no NUL) and a fixture staff
member must. The fixture model holds them as secrets: they never appear in a repr, a
string, a JSON dump or a validation error, so nothing that logs or returns a fixture can
leak one. Staff rows have no role field: every staff account is `staff`.
"""

from typing import Any

import pytest
from pydantic import SecretStr, ValidationError

from backend.schemas.fixtures import StoreFixture
from tests.integration.factories import FixtureBuilder

CUSTOMER_PASSWORD = "customer-secret-5521"
STAFF_PASSWORD = "staff-secret-8834"
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128


def fixture_with_passwords() -> dict[str, Any]:
    return (
        FixtureBuilder()
        .customer(1, password=CUSTOMER_PASSWORD)
        .customer(2)
        .staff(1, password=STAFF_PASSWORD)
        .build()
    )


def accepted(data: dict[str, Any]) -> StoreFixture:
    return StoreFixture.model_validate(data)


def rejected(data: dict[str, Any]) -> ValidationError:
    with pytest.raises(ValidationError) as raised:
        StoreFixture.model_validate(data)
    return raised.value


def _secret(value: Any) -> str:
    assert isinstance(value, SecretStr), type(value)
    return value.get_secret_value()


# Held as secrets


def test_a_customer_password_is_kept_as_a_secret() -> None:
    fixture = accepted(fixture_with_passwords())

    assert _secret(fixture.customers[0].password) == CUSTOMER_PASSWORD


def test_a_customer_without_a_password_has_none() -> None:
    fixture = accepted(fixture_with_passwords())

    assert fixture.customers[1].password is None


def test_a_staff_password_is_kept_as_a_secret() -> None:
    fixture = accepted(fixture_with_passwords())

    assert _secret(fixture.staff[0].password) == STAFF_PASSWORD


def test_an_empty_fixture_has_no_staff() -> None:
    assert accepted({}).staff == []


@pytest.mark.parametrize(
    "render",
    [repr, str, lambda f: f.model_dump_json(), lambda f: str(f.model_dump(mode="json"))],
    ids=["repr", "str", "json", "json-dict"],
)
def test_no_password_appears_when_the_fixture_is_rendered(render: Any) -> None:
    text = render(accepted(fixture_with_passwords()))

    assert CUSTOMER_PASSWORD not in text
    assert STAFF_PASSWORD not in text


# Length and content


@pytest.mark.parametrize("length", [MIN_PASSWORD_LENGTH, MAX_PASSWORD_LENGTH])
def test_a_customer_password_at_the_length_limits_is_accepted(length: int) -> None:
    data = FixtureBuilder().customer(1, password="p" * length).build()

    assert _secret(accepted(data).customers[0].password) == "p" * length


@pytest.mark.parametrize("length", [0, MIN_PASSWORD_LENGTH - 1, MAX_PASSWORD_LENGTH + 1])
def test_a_customer_password_outside_the_length_limits_is_rejected(length: int) -> None:
    rejected(FixtureBuilder().customer(1, password="p" * length).build())


@pytest.mark.parametrize("length", [MIN_PASSWORD_LENGTH, MAX_PASSWORD_LENGTH])
def test_a_staff_password_at_the_length_limits_is_accepted(length: int) -> None:
    accepted(FixtureBuilder().staff(1, password="p" * length).build())


@pytest.mark.parametrize("length", [0, MIN_PASSWORD_LENGTH - 1, MAX_PASSWORD_LENGTH + 1])
def test_a_staff_password_outside_the_length_limits_is_rejected(length: int) -> None:
    rejected(FixtureBuilder().staff(1, password="p" * length).build())


def test_a_staff_member_without_a_password_is_rejected() -> None:
    data = FixtureBuilder().staff(1, password=STAFF_PASSWORD).build()
    del data["staff"][0]["password"]

    rejected(data)


def test_a_staff_member_with_a_null_password_is_rejected() -> None:
    data = FixtureBuilder().staff(1, password=STAFF_PASSWORD).build()
    data["staff"][0]["password"] = None

    rejected(data)


@pytest.mark.parametrize("value", [12345678, ["password"], {"value": "password"}])
def test_a_password_that_is_not_a_string_is_rejected(value: Any) -> None:
    data = fixture_with_passwords()
    data["customers"][0]["password"] = value

    rejected(data)


def test_a_password_hash_cannot_be_loaded_directly() -> None:
    # Only a password goes in; the store makes the hash. Loading a ready-made hash would
    # let a fixture store anything at all in the hash column.
    data = fixture_with_passwords()
    data["customers"][0]["password_hash"] = "$argon2id$v=19$m=65536,t=3,p=4$c2FsdA$aGFzaA"

    rejected(data)


@pytest.mark.parametrize("role", ["admin", "customer", "staff"])
def test_a_staff_row_cannot_choose_its_role(role: str) -> None:
    data = FixtureBuilder().staff(1, password=STAFF_PASSWORD).build()
    data["staff"][0]["role"] = role

    rejected(data)


def test_a_repeated_staff_email_is_rejected() -> None:
    data = (
        FixtureBuilder()
        .staff(1, password=STAFF_PASSWORD, email="desk@example.com")
        .staff(2, password=STAFF_PASSWORD, email="desk@example.com")
        .build()
    )

    rejected(data)


# Validation errors never echo a password


def test_a_too_long_password_is_not_echoed_in_the_error() -> None:
    marker = "leak-marker-7719-" + "p" * MAX_PASSWORD_LENGTH
    error = rejected(FixtureBuilder().customer(1, password=marker).build())

    assert "7719" not in str(error)


def test_a_too_short_staff_password_is_not_echoed_in_the_error() -> None:
    error = rejected(FixtureBuilder().staff(1, password="x7719").build())

    assert "x7719" not in str(error)


def test_an_unrelated_error_does_not_echo_a_valid_password() -> None:
    data = fixture_with_passwords()
    data["customers"][1]["email"] = data["customers"][0]["email"]

    error = rejected(data)

    assert CUSTOMER_PASSWORD not in str(error)
    assert STAFF_PASSWORD not in str(error)
