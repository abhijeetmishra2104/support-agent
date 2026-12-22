"""Writes the store's origin check lets through still work, against the real database
(feature 08).

The web UI's own origin and requests with no Origin at all (the agent's store client, the
eval runner, curl) must reach the routes as before. The store is built with WEB_ORIGIN set,
as in production, so the check is active.
"""

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from agent.tools.store_client import StoreClient
from backend.config import Settings
from backend.main import create_app
from tests.conftest import STORE_TEST_SERVICE_TOKEN, STORE_TEST_URL, store_auth_headers
from tests.integration.factories import FixtureBuilder, count_rows, handoff_summary, load

WEB_ORIGIN = "http://localhost:5173"
FOREIGN_ORIGIN = "http://evil.example"
TRANSCRIPT: list[dict[str, Any]] = [
    {"role": "customer", "content": "My parcel never arrived."},
    {"role": "agent", "content": "Let me pass this to a colleague.", "tool_calls": []},
]


@pytest.fixture
def store(test_db_url: str) -> Iterator[TestClient]:
    settings = Settings(
        database_url=test_db_url,
        enable_admin_routes=True,
        web_origin=WEB_ORIGIN,
        service_token=STORE_TEST_SERVICE_TOKEN,
    )
    app = create_app(settings)
    # The agent's calls carry the service token (feature 12); this client stands in for it.
    with TestClient(app, base_url=STORE_TEST_URL, headers=store_auth_headers()) as client:
        load(client, FixtureBuilder().customer(1).order(1001, 1).build())
        yield client
    app.state.engine.dispose()


def _ticket_body() -> dict[str, Any]:
    return {
        "customer_id": 1,
        "order_id": 1001,
        "reason": "refund_above_limit",
        "summary": "Customer wants $150 back for a damaged item; agent limit is $100.",
        "transcript": TRANSCRIPT,
    }


def test_a_ticket_opened_without_an_origin_is_created(
    store: TestClient, migrated_engine: Engine
) -> None:
    response = store.post("/tickets", json=_ticket_body())

    assert response.status_code == 201, response.text
    assert count_rows(migrated_engine, "tickets") == 1


def test_a_ticket_opened_from_the_web_origin_is_created(
    store: TestClient, migrated_engine: Engine
) -> None:
    response = store.post("/tickets", json=_ticket_body(), headers={"origin": WEB_ORIGIN})

    assert response.status_code == 201, response.text
    assert count_rows(migrated_engine, "tickets") == 1


def test_a_ticket_opened_from_a_foreign_origin_is_not_created(
    store: TestClient, migrated_engine: Engine
) -> None:
    response = store.post("/tickets", json=_ticket_body(), headers={"origin": FOREIGN_ORIGIN})

    assert response.status_code == 403
    assert count_rows(migrated_engine, "tickets") == 0


def test_the_agents_store_client_can_still_write(
    store: TestClient, migrated_engine: Engine
) -> None:
    # The agent's HTTP client sends no Origin, so the check must let its writes through.
    ticket = StoreClient(store).create_ticket(
        customer_id=1,
        order_id=1001,
        reason="refund_above_limit",
        summary="Customer wants $150 back for a damaged item; agent limit is $100.",
        handoff=handoff_summary(),
        transcript=TRANSCRIPT,
    )

    assert ticket.customer_id == 1
    assert count_rows(migrated_engine, "tickets") == 1
