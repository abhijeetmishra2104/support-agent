"""The seed's demo accounts (feature 12).

Demo customers 1 to 4 (the ones with the hand-placed scenario orders) share the password
`demo-customer-pass`; customers 5 to 50 have none and cannot sign in. One staff member,
staff@example.com, has the password `demo-staff-pass`. These are public demo values,
listed on the sign-in page and in the README.
"""

from datetime import datetime

from pydantic import SecretStr

from backend.schemas.fixtures import StoreFixture
from backend.seed.generate import build_seed_fixture

DEMO_CUSTOMER_IDS = (1, 2, 3, 4)
DEMO_CUSTOMER_PASSWORD = "demo-customer-pass"  # gitleaks:allow
DEMO_STAFF_EMAIL = "staff@example.com"
DEMO_STAFF_PASSWORD = "demo-staff-pass"  # gitleaks:allow


def _secret(value: object) -> str | None:
    if value is None:
        return None
    assert isinstance(value, SecretStr), type(value)
    return value.get_secret_value()


def test_demo_customers_have_the_demo_password(fixed_now: datetime) -> None:
    customers = {c.id: c for c in build_seed_fixture(fixed_now).customers}

    for customer_id in DEMO_CUSTOMER_IDS:
        assert _secret(customers[customer_id].password) == DEMO_CUSTOMER_PASSWORD, customer_id


def test_other_customers_have_no_password(fixed_now: datetime) -> None:
    others = [c for c in build_seed_fixture(fixed_now).customers if c.id not in DEMO_CUSTOMER_IDS]

    assert len(others) == 46
    assert [c.id for c in others if c.password is not None] == []


def test_the_seed_has_exactly_one_staff_member(fixed_now: datetime) -> None:
    staff = build_seed_fixture(fixed_now).staff

    assert len(staff) == 1
    assert staff[0].email == DEMO_STAFF_EMAIL
    assert _secret(staff[0].password) == DEMO_STAFF_PASSWORD


def test_the_staff_email_is_not_a_customer_email(fixed_now: datetime) -> None:
    fixture = build_seed_fixture(fixed_now)

    assert DEMO_STAFF_EMAIL not in {c.email for c in fixture.customers}


def test_the_seed_with_accounts_still_passes_fixture_validation(fixed_now: datetime) -> None:
    fixture = build_seed_fixture(fixed_now)

    # Rebuilt from Python objects (secrets included), so every fixture rule runs again.
    StoreFixture.model_validate(fixture.model_dump())


def test_the_seed_accounts_are_the_same_on_every_build(fixed_now: datetime) -> None:
    first = build_seed_fixture(fixed_now)
    second = build_seed_fixture(fixed_now)

    assert [_secret(c.password) for c in first.customers] == [
        _secret(c.password) for c in second.customers
    ]
    assert [(s.id, s.email) for s in first.staff] == [(s.id, s.email) for s in second.staff]
