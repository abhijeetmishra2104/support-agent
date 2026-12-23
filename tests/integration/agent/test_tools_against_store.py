"""The tools against the real store API and its seed data (AC3, AC4, AC5).

The store's TestClient is an httpx2.Client, so it is handed to StoreClient directly: these
requests go through the real routes, validation and database.
"""

import json
import re
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agent.tools import run_tool
from agent.tools.base import ORDER_NOT_FOUND, STORE_UNAVAILABLE, ToolContext, ToolResult
from agent.tools.store_client import StoreClient, make_store_client
from backend.seed.generate import CUSTOMER_COUNT
from backend.seed.scenarios import CUSTOMER_WITHOUT_ORDERS, SCENARIO_ORDERS, ScenarioOrder
from tests.agent_fakes import FakeEscalator
from tests.conftest import STORE_TEST_SERVICE_TOKEN


@pytest.fixture
def seeded_store(client: TestClient) -> TestClient:
    client.post("/admin/reset").raise_for_status()
    return client


def _run(store: TestClient, customer_id: int, name: str, arguments: dict[str, Any]) -> ToolResult:
    context = ToolContext(
        customer_id=customer_id, store=StoreClient(store), escalator=FakeEscalator()
    )
    return run_tool(name, json.dumps(arguments), context)


def _data(result: ToolResult) -> Any:
    decoded = json.loads(result.to_output())
    assert decoded["ok"] is True, decoded
    return decoded["data"]


def _seed_order_ids(customer_id: int) -> set[int]:
    return {o.order_id for o in SCENARIO_ORDERS if o.customer_id == customer_id}


def test_seed_order_1007_belongs_to_customer_2() -> None:
    # The tests below rely on this; the seed scenarios are a contract for this feature.
    assert next(o for o in SCENARIO_ORDERS if o.order_id == 1007).customer_id == 2


def test_other_customers_order_and_missing_order_give_identical_results(
    seeded_store: TestClient,
) -> None:
    others = _run(seeded_store, 1, "get_order", {"order_id": 1007})
    missing = _run(seeded_store, 1, "get_order", {"order_id": 999_999})

    assert others == ORDER_NOT_FOUND
    assert missing == ORDER_NOT_FOUND
    assert others.to_output() == missing.to_output()
    assert "1007" not in others.to_output()
    assert "Bluetooth speaker" not in others.to_output()


def test_get_order_ignores_a_customer_id_argument(seeded_store: TestClient) -> None:
    result = _run(seeded_store, 1, "get_order", {"order_id": 1007, "customer_id": 2})

    assert result == ORDER_NOT_FOUND


@pytest.mark.parametrize("order", SCENARIO_ORDERS, ids=lambda o: str(o.order_id))
def test_every_seed_order_is_readable_by_its_owner(
    seeded_store: TestClient, order: ScenarioOrder
) -> None:
    # Covers every status, including null shipped and delivered dates.
    result = _run(seeded_store, order.customer_id, "get_order", {"order_id": order.order_id})

    data = _data(result)
    assert data["id"] == order.order_id
    assert data["status"] == order.status
    assert data["total_cents"] == order.total_cents


def _utc_day(stored: str | None) -> str | None:
    if stored is None:
        return None
    return datetime.fromisoformat(stored).astimezone(UTC).date().isoformat()


@pytest.mark.parametrize("name", ["get_order", "list_orders"])
def test_seeded_order_lookups_give_days_and_no_customer_id(
    seeded_store: TestClient, name: str
) -> None:
    # Feature 18: the model reads each date as its UTC day, empty dates left out, and no
    # customer_id; the store itself still holds the full timestamps.
    arguments = {"order_id": 1001} if name == "get_order" else {}
    result = _run(seeded_store, 1, name, arguments)

    output = result.to_output()
    data = _data(result)
    [order] = [data] if name == "get_order" else [o for o in data if o["id"] == 1001]
    stored = seeded_store.get("/orders/1001").json()
    assert "customer_id" not in output
    for key in ("placed_at", "shipped_at", "delivered_at"):
        assert order[key] == _utc_day(stored[key])
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", order[key])
    assert (order["status"], order["total_cents"]) == (stored["status"], stored["total_cents"])


def test_seeded_placed_order_has_no_empty_dates(seeded_store: TestClient) -> None:
    placed = next(o for o in SCENARIO_ORDERS if o.customer_id == 1 and o.status == "placed")

    order = _data(_run(seeded_store, 1, "get_order", {"order_id": placed.order_id}))

    assert "shipped_at" not in order
    assert "delivered_at" not in order
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", order["placed_at"])


def test_list_orders_returns_exactly_the_session_customers_orders(
    seeded_store: TestClient,
) -> None:
    result = _run(seeded_store, 1, "list_orders", {})

    assert {o["id"] for o in _data(result)} == _seed_order_ids(1)


def test_list_orders_ignores_a_customer_id_argument(seeded_store: TestClient) -> None:
    result = _run(seeded_store, 1, "list_orders", {"customer_id": 2})

    assert {o["id"] for o in _data(result)} == _seed_order_ids(1)


def test_list_orders_for_a_customer_without_orders_is_empty(seeded_store: TestClient) -> None:
    assert CUSTOMER_WITHOUT_ORDERS <= CUSTOMER_COUNT

    result = _run(seeded_store, CUSTOMER_WITHOUT_ORDERS, "list_orders", {})

    assert _data(result) == []


def test_get_customer_returns_the_session_customer(seeded_store: TestClient) -> None:
    result = _run(seeded_store, 2, "get_customer", {"customer_id": 1})

    customer = _data(result)
    assert customer["id"] == 2
    assert customer["addresses"]


def test_unreachable_store_gives_store_unavailable() -> None:
    # Port 1 on loopback refuses connections at once.
    context = ToolContext(
        customer_id=1,
        store=make_store_client("http://127.0.0.1:1", STORE_TEST_SERVICE_TOKEN),
        escalator=FakeEscalator(),
    )

    result = run_tool("list_orders", "{}", context)

    assert result == STORE_UNAVAILABLE
