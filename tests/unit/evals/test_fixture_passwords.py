"""Fixture customers get a password for the run (feature 12, AC11).

The runner signs in as each case's customer, so every fixture customer needs a password.
It is chosen per load by the runner, never stored in the case files: `with_password` puts
it on every customer of a fixture about to be loaded, and `accounts` lists each customer's
email and password for `AgentApi.use_accounts`. Neither changes the fixture it is given.
"""

from __future__ import annotations

import copy
from typing import Any

from evals.cases import load_cases
from evals.fixtures import accounts, with_password

PASSWORD = "run-password-not-real-0123456789"


def _fixture() -> dict[str, Any]:
    return {
        "customers": [
            {"id": 10101, "name": "Alice", "email": "c10101@example.test", "created_at": "now-9d"},
            {"id": 10102, "name": "Bob", "email": "c10102@example.test", "created_at": "now-9d"},
        ],
        "orders": [{"id": 10105, "customer_id": 10101, "status": "delivered"}],
        "failing_write_orders": [10105],
    }


def test_with_password_gives_every_customer_the_password() -> None:
    loaded = with_password(_fixture(), PASSWORD)

    assert [c["password"] for c in loaded["customers"]] == [PASSWORD, PASSWORD]


def test_with_password_sends_the_password_as_plain_text_for_the_load() -> None:
    # The load is JSON: a password wrapped in a secret type would arrive masked.
    loaded = with_password(_fixture(), PASSWORD)

    assert all(type(c["password"]) is str for c in loaded["customers"])


def test_with_password_keeps_every_other_field_and_table() -> None:
    fixture = _fixture()

    loaded = with_password(fixture, PASSWORD)

    assert [{k: v for k, v in c.items() if k != "password"} for c in loaded["customers"]] == (
        fixture["customers"]
    )
    assert loaded["orders"] == fixture["orders"]
    assert loaded["failing_write_orders"] == fixture["failing_write_orders"]


def test_with_password_does_not_change_the_fixture_it_is_given() -> None:
    fixture = _fixture()
    before = copy.deepcopy(fixture)

    with_password(fixture, PASSWORD)

    assert fixture == before


def test_with_password_of_a_fixture_without_customers_adds_none() -> None:
    loaded = with_password({"orders": []}, PASSWORD)

    assert loaded.get("customers", []) == []
    assert loaded["orders"] == []


def test_accounts_lists_each_customers_email_and_password() -> None:
    assert accounts(_fixture(), PASSWORD) == {
        10101: ("c10101@example.test", PASSWORD),
        10102: ("c10102@example.test", PASSWORD),
    }


def test_accounts_of_a_fixture_without_customers_is_empty() -> None:
    assert accounts({"orders": []}, PASSWORD) == {}


def test_accounts_does_not_change_the_fixture_it_is_given() -> None:
    fixture = _fixture()
    before = copy.deepcopy(fixture)

    accounts(fixture, PASSWORD)

    assert fixture == before


def test_no_case_file_holds_a_password() -> None:
    # Passwords are picked per run; the datasets stay as they were.
    for case in load_cases():
        for customer in case.fixture.get("customers", []):
            assert "password" not in customer, case.id
            assert "password_hash" not in customer, case.id
