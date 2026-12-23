"""The README after real sign-in (feature 12, AC12).

The "Known limitations" section no longer says there is no real authentication: customers
sign in, the store's writes need the agent's token, and each customer reaches only their
own data. What is still true stays listed, narrowed: a session cannot be ended early
before its 8 hours are up (stateless cookies), and the terminal chat still picks the
customer by id. The README lists the demo accounts, matching the seed, so the public demo
stays usable.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.unit.demo_accounts import seed_demo_accounts

REPO_ROOT = Path(__file__).resolve().parents[2]
README = REPO_ROOT / "README.md"


def _section(heading: str) -> str:
    text = README.read_text(encoding="utf-8")
    match = re.search(
        rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL
    )
    assert match is not None, f"the README has no '## {heading}' section"
    return match.group(1)


def _limitations() -> str:
    return _section("Known limitations")


@pytest.mark.parametrize(
    "claim",
    [
        "no real authentication",
        "chosen from a list",
        "write routes are reachable directly",
    ],
)
def test_the_limitations_no_longer_claim_what_sign_in_fixed(claim: str) -> None:
    assert claim not in _limitations().lower()


def test_the_limitations_still_list_other_limits() -> None:
    # Guards the section reader: the unrelated limitations are still found.
    assert "the store is a mock" in _limitations().lower()


def test_the_limitations_say_a_session_cannot_be_revoked_early() -> None:
    assert re.search(r"revok", _limitations(), re.IGNORECASE)


def test_the_limitations_say_the_terminal_chat_picks_the_customer_by_id() -> None:
    limitations = _limitations()

    assert "agent.cli" in limitations or "--customer" in limitations


def test_the_readme_lists_every_demo_account() -> None:
    text = README.read_text(encoding="utf-8")

    for account in seed_demo_accounts():
        assert account.email in text, f"{account.email} is not in the README"
        assert account.password in text, f"the {account.role} demo password is not in the README"
