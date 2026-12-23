"""Signed-in test clients for the agent API (feature 12).

The agent takes the customer from a signed session cookie, never from the request body. A
test that only needs to act as a customer gets a cookie issued directly by the app's own
signer (`app.state.session_signer`), so it does not depend on the login route; the login
route itself is tested in test_sign_in.py.

The secret is deliberately not the dev default, so a passing test proves the app signs with
the secret it was given.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from fastapi.testclient import TestClient

if TYPE_CHECKING:
    from agent.auth import SessionSigner

# 48 bytes: over the 32-byte minimum, and not the dev value.
TEST_SESSION_SECRET = "agent-test-session-secret-0123456789abcdefghijkl"  # gitleaks:allow
CUSTOMER_COOKIE_NAME = "customer_session"
STAFF_COOKIE_NAME = "staff_session"
STAFF_ID = 1
STAFF_NAME = "Sam Staff"


def app_signer(client: TestClient) -> SessionSigner:
    signer: SessionSigner = client.app.state.session_signer  # type: ignore[attr-defined]
    return signer


def session_token(
    client: TestClient,
    account_id: int,
    *,
    role: Literal["customer", "staff"] = "customer",
    name: str | None = None,
) -> str:
    """A cookie value the app accepts for this account, issued by the app's own signer."""
    from agent.auth import Account

    account = Account(id=account_id, name=name or f"Customer {account_id}", role=role)
    return app_signer(client).issue(account)


def signed_in_as(client: TestClient, customer_id: int, *, name: str | None = None) -> TestClient:
    """Sign `client` in as the customer, replacing any customer session it had."""
    client.cookies.set(CUSTOMER_COOKIE_NAME, session_token(client, customer_id, name=name))
    return client


def signed_in_as_staff(
    client: TestClient, staff_id: int = STAFF_ID, *, name: str = STAFF_NAME
) -> TestClient:
    """Sign `client` in to the console as a staff member, alongside any customer session."""
    token = session_token(client, staff_id, role="staff", name=name)
    client.cookies.set(STAFF_COOKIE_NAME, token)
    return client


def signed_out(client: TestClient) -> TestClient:
    """Drop every session cookie the client holds."""
    client.cookies.clear()
    return client
