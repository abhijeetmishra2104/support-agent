"""The demo accounts are listed the same everywhere (feature 12, AC12).

The seed (backend/seed/accounts.py) sets the demo passwords; the sign-in page lists the
accounts (web/src/views/signin/demoAccounts.ts) and CI's production-stack job signs in
with one. A list that drifted from the seed would show visitors an account that does not
work, so each is checked against the seed.
"""

from __future__ import annotations

import re
from pathlib import Path

from tests.unit.demo_accounts import DemoAccount, plain, seed_demo_accounts

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_ACCOUNTS_TS = REPO_ROOT / "web" / "src" / "views" / "signin" / "demoAccounts.ts"
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
# The values the plan fixed; the seed is the source, these guard against it changing quietly.
DEMO_CUSTOMER_EMAILS = (
    "nadia.haddad.4@example.com",
    "nadia.lovelace.2@example.com",
    "uma.patel.1@example.com",
    "uma.singh.3@example.com",
)
DEMO_STAFF_EMAIL = "staff@example.com"


def _page_accounts() -> list[DemoAccount]:
    """Every `{ role, email, password }` object literal in demoAccounts.ts."""
    text = DEMO_ACCOUNTS_TS.read_text(encoding="utf-8")
    accounts: list[DemoAccount] = []
    for block in re.findall(r"\{[^{}]*\}", text):
        role = re.search(r"\brole:\s*\"(customer|staff)\"", block)
        email = re.search(r"\bemail:\s*\"([^\"]+)\"", block)
        password = re.search(r"\bpassword:\s*\"([^\"]+)\"", block)
        if role and email and password:
            accounts.append(DemoAccount(role.group(1), email.group(1), password.group(1)))
    return sorted(accounts)


def _ci_sign_ins() -> list[tuple[str, str]]:
    text = CI_WORKFLOW.read_text(encoding="utf-8")
    return re.findall(r"\"email\":\s*\"([^\"]+)\",\s*\"password\":\s*\"([^\"]+)\"", text)


# The seed


def test_the_seed_has_four_demo_customers_and_one_staff_account() -> None:
    accounts = seed_demo_accounts()

    assert sorted(a.email for a in accounts if a.role == "customer") == list(DEMO_CUSTOMER_EMAILS)
    assert [a.email for a in accounts if a.role == "staff"] == [DEMO_STAFF_EMAIL]


def test_the_demo_customers_are_customers_1_to_4() -> None:
    from backend.seed.accounts import DEMO_CUSTOMER_IDS

    assert tuple(DEMO_CUSTOMER_IDS) == (1, 2, 3, 4)


def test_the_seed_gives_each_demo_customer_the_demo_password() -> None:
    from backend.seed.accounts import DEMO_CUSTOMER_IDS, DEMO_CUSTOMER_PASSWORD
    from backend.seed.generate import build_seed_fixture
    from tests.unit.demo_accounts import SEED_NOW

    fixture = build_seed_fixture(SEED_NOW)
    demo = [c for c in fixture.customers if c.id in DEMO_CUSTOMER_IDS]

    assert len(demo) == 4
    assert all(plain(c.password) == DEMO_CUSTOMER_PASSWORD for c in demo)


def test_the_demo_passwords_differ_for_customers_and_staff() -> None:
    passwords = {a.role: a.password for a in seed_demo_accounts()}

    assert passwords["customer"] != passwords["staff"]
    assert all(len(p) >= 8 for p in passwords.values())


# The sign-in page


def test_the_sign_in_page_lists_exactly_the_seeds_demo_accounts() -> None:
    assert _page_accounts() == seed_demo_accounts()


def test_the_page_reader_finds_accounts() -> None:
    # Guards the reader: an empty list would make the comparison above meaningless.
    roles = {a.role for a in _page_accounts()}

    assert roles == {"customer", "staff"}


# CI


def test_ci_signs_in_with_at_least_one_demo_customer() -> None:
    customers = {(a.email, a.password) for a in seed_demo_accounts() if a.role == "customer"}

    assert set(_ci_sign_ins()) & customers


def test_every_account_ci_signs_in_with_is_a_demo_account() -> None:
    known = {(a.email, a.password) for a in seed_demo_accounts()}

    assert _ci_sign_ins()
    for sign_in in _ci_sign_ins():
        assert sign_in in known, f"CI signs in as {sign_in[0]}, which the seed does not create"
