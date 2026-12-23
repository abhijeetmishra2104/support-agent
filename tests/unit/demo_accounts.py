"""The demo accounts as the seed defines them (feature 12): the one source the sign-in
page, the README and CI are checked against.

Customers 1 to 4 of the seed share one public demo password; the staff account is the
seed's staff row. Read from `backend.seed` so a change there shows up everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

# Any fixed moment: the seed's emails and passwords do not depend on the date.
SEED_NOW = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)


@dataclass(frozen=True, order=True)
class DemoAccount:
    role: str
    email: str
    password: str


def plain(secret: Any) -> str:
    """A password as text, whether the seed keeps it as a secret type or a string."""
    return str(secret.get_secret_value() if hasattr(secret, "get_secret_value") else secret)


def seed_demo_accounts() -> list[DemoAccount]:
    """Every demo account the seed creates: the demo customers, then the staff."""
    from backend.seed.accounts import DEMO_CUSTOMER_IDS, DEMO_CUSTOMER_PASSWORD
    from backend.seed.generate import build_seed_fixture

    fixture = build_seed_fixture(SEED_NOW)
    customers = [
        DemoAccount("customer", c.email, DEMO_CUSTOMER_PASSWORD)
        for c in fixture.customers
        if c.id in DEMO_CUSTOMER_IDS
    ]
    staff = [DemoAccount("staff", s.email, plain(s.password)) for s in fixture.staff]
    return sorted(customers) + sorted(staff)
