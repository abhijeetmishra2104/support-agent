"""The store checks credentials for the agent (feature 12, AC2 store side).

`POST /auth/customers/verify` and `POST /auth/staff/verify` take `{"email", "password"}`
and answer 200 `{"id", "name", "role"}` or 401 `invalid_credentials`. A wrong email, a
wrong password and an account without a password get exactly the same 401, and every one
of them costs exactly one Argon2 verify, so neither the body nor the time says which part
was wrong. Customer credentials never pass the staff check and staff credentials never
pass the customer check. Emails match exactly after trimming, without case folding.
Like every store route but /health, docs and admin, both need the service token.
"""

import logging
from collections.abc import Iterator
from typing import Any

import pytest
from argon2 import PasswordHasher
from fastapi.testclient import TestClient

from tests.integration.factories import FixtureBuilder, assert_error, load

CUSTOMER_VERIFY = "/auth/customers/verify"
STAFF_VERIFY = "/auth/staff/verify"
INVALID_CREDENTIALS = {
    "code": "invalid_credentials",
    "message": "The email or password is not right.",
}

ADA_EMAIL = "ada@example.com"
ADA_PASSWORD = "ada-password-2291"
BEN_EMAIL = "ben@example.com"  # a customer without a password
STAFF_EMAIL = "desk@example.com"
STAFF_PASSWORD = "desk-password-6604"
MAX_PASSWORD_LENGTH = 128


@pytest.fixture
def store(client: TestClient) -> TestClient:
    load(
        client,
        FixtureBuilder()
        .customer(1, name="Ada Lovelace", email=ADA_EMAIL, password=ADA_PASSWORD)
        .customer(2, name="Ben Okafor", email=BEN_EMAIL)
        .staff(7, name="Desk Lead", email=STAFF_EMAIL, password=STAFF_PASSWORD)
        .build(),
    )
    return client


@pytest.fixture
def verify_calls(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Count every Argon2 verify the store makes."""
    calls: list[str] = []
    original = PasswordHasher.verify

    def counting(self: PasswordHasher, hash: str | bytes, password: str | bytes) -> bool:
        calls.append("verify")
        return original(self, hash, password)

    monkeypatch.setattr(PasswordHasher, "verify", counting)
    yield calls


def _verify(client: TestClient, path: str, email: Any, password: Any) -> Any:
    return client.post(path, json={"email": email, "password": password})


def _assert_refused(response: Any) -> None:
    assert response.status_code == 401, response.text
    assert response.json() == INVALID_CREDENTIALS


# Customers


def test_a_customer_with_the_right_password_is_verified(store: TestClient) -> None:
    response = _verify(store, CUSTOMER_VERIFY, ADA_EMAIL, ADA_PASSWORD)

    assert response.status_code == 200, response.text
    assert response.json() == {"id": 1, "name": "Ada Lovelace", "role": "customer"}


def test_a_customer_with_a_wrong_password_is_refused(store: TestClient) -> None:
    _assert_refused(_verify(store, CUSTOMER_VERIFY, ADA_EMAIL, "not-the-password"))


def test_an_unknown_email_is_refused(store: TestClient) -> None:
    _assert_refused(_verify(store, CUSTOMER_VERIFY, "nobody@example.com", ADA_PASSWORD))


def test_a_customer_without_a_password_is_refused(store: TestClient) -> None:
    _assert_refused(_verify(store, CUSTOMER_VERIFY, BEN_EMAIL, ADA_PASSWORD))


def test_a_wrong_email_and_a_wrong_password_get_the_same_response(store: TestClient) -> None:
    wrong_email = _verify(store, CUSTOMER_VERIFY, "nobody@example.com", ADA_PASSWORD)
    wrong_password = _verify(store, CUSTOMER_VERIFY, ADA_EMAIL, "not-the-password")
    no_password = _verify(store, CUSTOMER_VERIFY, BEN_EMAIL, "not-the-password")

    responses = (wrong_email, wrong_password, no_password)
    assert {r.status_code for r in responses} == {401}
    assert wrong_email.content == wrong_password.content == no_password.content


def test_the_refusal_has_the_same_headers_whatever_was_wrong(store: TestClient) -> None:
    wrong_email = _verify(store, CUSTOMER_VERIFY, "nobody@example.com", ADA_PASSWORD)
    wrong_password = _verify(store, CUSTOMER_VERIFY, ADA_EMAIL, "not-the-password")

    def comparable(response: Any) -> dict[str, str]:
        return {k: v for k, v in response.headers.items() if k.lower() != "date"}

    assert comparable(wrong_email) == comparable(wrong_password)


@pytest.mark.parametrize(
    ("email", "password"),
    [
        ("nobody@example.com", ADA_PASSWORD),
        (ADA_EMAIL, "not-the-password"),
        (BEN_EMAIL, "not-the-password"),
        (ADA_EMAIL, ADA_PASSWORD),
    ],
    ids=["unknown-email", "wrong-password", "no-password", "right-password"],
)
def test_every_customer_check_costs_exactly_one_argon2_verify(
    store: TestClient, verify_calls: list[str], email: str, password: str
) -> None:
    _verify(store, CUSTOMER_VERIFY, email, password)

    assert len(verify_calls) == 1


# Emails: exact after trimming, no case folding


def test_spaces_around_the_email_are_ignored(store: TestClient) -> None:
    response = _verify(store, CUSTOMER_VERIFY, f"  {ADA_EMAIL} ", ADA_PASSWORD)

    assert response.status_code == 200, response.text
    assert response.json()["id"] == 1


def test_an_email_in_other_case_is_refused(store: TestClient) -> None:
    _assert_refused(_verify(store, CUSTOMER_VERIFY, ADA_EMAIL.upper(), ADA_PASSWORD))


def test_the_password_is_not_trimmed(store: TestClient) -> None:
    _assert_refused(_verify(store, CUSTOMER_VERIFY, ADA_EMAIL, f" {ADA_PASSWORD} "))


def test_an_email_pattern_does_not_match_a_customer(store: TestClient) -> None:
    # Matched as text, never as a pattern: a LIKE wildcard must not find Ada.
    _assert_refused(_verify(store, CUSTOMER_VERIFY, "%@example.com", ADA_PASSWORD))


# Staff


def test_a_staff_member_with_the_right_password_is_verified(store: TestClient) -> None:
    response = _verify(store, STAFF_VERIFY, STAFF_EMAIL, STAFF_PASSWORD)

    assert response.status_code == 200, response.text
    assert response.json() == {"id": 7, "name": "Desk Lead", "role": "staff"}


def test_a_staff_member_with_a_wrong_password_is_refused(store: TestClient) -> None:
    _assert_refused(_verify(store, STAFF_VERIFY, STAFF_EMAIL, "not-the-password"))


def test_an_unknown_staff_email_is_refused(store: TestClient) -> None:
    _assert_refused(_verify(store, STAFF_VERIFY, "nobody@example.com", STAFF_PASSWORD))


def test_staff_refusals_are_identical_whatever_was_wrong(store: TestClient) -> None:
    wrong_email = _verify(store, STAFF_VERIFY, "nobody@example.com", STAFF_PASSWORD)
    wrong_password = _verify(store, STAFF_VERIFY, STAFF_EMAIL, "not-the-password")

    assert wrong_email.status_code == wrong_password.status_code == 401
    assert wrong_email.content == wrong_password.content


@pytest.mark.parametrize(
    ("email", "password"),
    [
        ("nobody@example.com", STAFF_PASSWORD),
        (STAFF_EMAIL, "not-the-password"),
        (STAFF_EMAIL, STAFF_PASSWORD),
    ],
    ids=["unknown-email", "wrong-password", "right-password"],
)
def test_every_staff_check_costs_exactly_one_argon2_verify(
    store: TestClient, verify_calls: list[str], email: str, password: str
) -> None:
    _verify(store, STAFF_VERIFY, email, password)

    assert len(verify_calls) == 1


def test_customer_credentials_do_not_pass_the_staff_check(store: TestClient) -> None:
    _assert_refused(_verify(store, STAFF_VERIFY, ADA_EMAIL, ADA_PASSWORD))


def test_staff_credentials_do_not_pass_the_customer_check(store: TestClient) -> None:
    _assert_refused(_verify(store, CUSTOMER_VERIFY, STAFF_EMAIL, STAFF_PASSWORD))


# The demo accounts from the seed


def test_the_seeded_demo_customer_can_be_verified(client: TestClient) -> None:
    assert client.post("/admin/reset").status_code == 200
    email = client.get("/customers/1").json()["email"]

    response = _verify(client, CUSTOMER_VERIFY, email, "demo-customer-pass")

    assert response.status_code == 200, response.text
    assert response.json()["id"] == 1


def test_a_seeded_customer_without_a_password_cannot_be_verified(client: TestClient) -> None:
    assert client.post("/admin/reset").status_code == 200
    email = client.get("/customers/5").json()["email"]

    _assert_refused(_verify(client, CUSTOMER_VERIFY, email, "demo-customer-pass"))


def test_the_seeded_staff_member_can_be_verified(client: TestClient) -> None:
    assert client.post("/admin/reset").status_code == 200

    response = _verify(client, STAFF_VERIFY, "staff@example.com", "demo-staff-pass")

    assert response.status_code == 200, response.text
    assert response.json()["role"] == "staff"


# Bad input


@pytest.mark.parametrize("path", [CUSTOMER_VERIFY, STAFF_VERIFY])
@pytest.mark.parametrize(
    "body",
    [
        {},
        {"email": ADA_EMAIL},
        {"password": ADA_PASSWORD},
        {"email": "", "password": ADA_PASSWORD},
        {"email": ADA_EMAIL, "password": ""},
        {"email": 5, "password": ADA_PASSWORD},
        {"email": ADA_EMAIL, "password": 12345678},
        {"email": ADA_EMAIL, "password": None},
    ],
    ids=[
        "empty",
        "no-password",
        "no-email",
        "empty-email",
        "empty-password",
        "email-not-a-string",
        "password-not-a-string",
        "null-password",
    ],
)
def test_a_malformed_body_is_422(store: TestClient, path: str, body: dict[str, Any]) -> None:
    assert_error(store.post(path, json=body), 422, "invalid_input")


def test_a_password_at_the_length_limit_is_checked(store: TestClient) -> None:
    _assert_refused(_verify(store, CUSTOMER_VERIFY, ADA_EMAIL, "p" * MAX_PASSWORD_LENGTH))


def test_a_password_over_the_length_limit_is_422_without_hashing(
    store: TestClient, verify_calls: list[str]
) -> None:
    # Argon2 work is bounded: an oversized password is refused before any hashing.
    response = _verify(store, CUSTOMER_VERIFY, ADA_EMAIL, "p" * (MAX_PASSWORD_LENGTH + 1))

    assert_error(response, 422, "invalid_input")
    assert verify_calls == []


def test_an_email_over_320_characters_is_422(store: TestClient) -> None:
    email = "a" * 309 + "@example.com"  # 321 characters

    assert_error(_verify(store, CUSTOMER_VERIFY, email, ADA_PASSWORD), 422, "invalid_input")


def test_a_password_with_a_nul_character_is_refused(store: TestClient) -> None:
    response = _verify(store, CUSTOMER_VERIFY, ADA_EMAIL, ADA_PASSWORD + "\u0000")

    assert response.status_code in (401, 422)
    assert response.status_code != 200


def test_a_validation_error_never_echoes_the_password(store: TestClient) -> None:
    password = "echo-marker-5150-".ljust(MAX_PASSWORD_LENGTH + 1, "p")

    response = _verify(store, CUSTOMER_VERIFY, ADA_EMAIL, password)

    assert response.status_code == 422
    assert "5150" not in response.text


# What the store returns and logs


def test_a_verified_account_carries_only_id_name_and_role(store: TestClient) -> None:
    body = _verify(store, CUSTOMER_VERIFY, ADA_EMAIL, ADA_PASSWORD).json()

    assert set(body) == {"id", "name", "role"}


def test_no_response_contains_a_password_or_a_hash(store: TestClient) -> None:
    responses = [
        _verify(store, CUSTOMER_VERIFY, ADA_EMAIL, ADA_PASSWORD),
        _verify(store, CUSTOMER_VERIFY, ADA_EMAIL, "not-the-password"),
        _verify(store, STAFF_VERIFY, STAFF_EMAIL, STAFF_PASSWORD),
    ]

    for response in responses:
        assert ADA_PASSWORD not in response.text
        assert STAFF_PASSWORD not in response.text
        assert "$argon2" not in response.text


def test_passwords_are_never_logged(store: TestClient, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)

    _verify(store, CUSTOMER_VERIFY, ADA_EMAIL, ADA_PASSWORD)
    _verify(store, CUSTOMER_VERIFY, ADA_EMAIL, "wrong-marker-8812")
    _verify(store, STAFF_VERIFY, STAFF_EMAIL, "wrong-marker-8812")

    assert ADA_PASSWORD not in caplog.text
    assert "8812" not in caplog.text


# The service token


@pytest.mark.parametrize("path", [CUSTOMER_VERIFY, STAFF_VERIFY])
def test_credential_checks_need_the_service_token(
    store: TestClient, anonymous_client: TestClient, path: str
) -> None:
    # A browser or a script could otherwise use the store to guess passwords without the
    # agent's login rate limit.
    response = anonymous_client.post(path, json={"email": ADA_EMAIL, "password": ADA_PASSWORD})

    assert_error(response, 401, "service_token_required")
