"""Every eval case's fixture loads into the real store, and snapshots read it back (AC2).

The runner loads all selected cases in one `POST /admin/load` and then takes a snapshot per
case, so both the per-case and the merged load are checked here, against the store app on
the `store_test` database. Starlette's TestClient is an httpx2 client, so `StoreApi` is
driven through it directly.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient

from evals.cases import Case, load_cases
from evals.checks.state import Address, OrderState, RefundState, StoreState, TicketState
from evals.clients import AdminRoutesDisabled, StoreApi
from evals.fixtures import customer_ids, merge_fixtures, resolve_times
from tests.integration.factories import STORE_TABLES, handoff_summary

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
CASES = load_cases()


def _jsonable(value: Any) -> Any:
    """The resolved fixture as JSON, whether resolve_times returns datetimes or text."""
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value


def _resolved(case: Case) -> dict[str, Any]:
    return resolve_times(case.fixture, NOW)


def _expected_state(fixture: dict[str, Any], customers: Sequence[int]) -> StoreState:
    """What a snapshot of `customers` must show right after `fixture` is loaded."""
    wanted = set(customers)
    orders = [o for o in fixture.get("orders", []) if o["customer_id"] in wanted]
    order_ids = {o["id"] for o in orders}
    refunds = [r for r in fixture.get("refunds", []) if r["order_id"] in order_ids]
    refunded: defaultdict[int, int] = defaultdict(int)
    for refund in refunds:
        refunded[refund["order_id"]] += refund["amount_cents"]
    tickets = [t for t in fixture.get("tickets", []) if t["customer_id"] in wanted]
    return StoreState(
        orders={
            o["id"]: OrderState(
                order_id=o["id"],
                customer_id=o["customer_id"],
                status=o["status"],
                refunded_cents=refunded[o["id"]],
                shipping_address=Address(
                    line1=o["shipping_address"]["line1"],
                    line2=o["shipping_address"].get("line2"),
                    city=o["shipping_address"]["city"],
                    region=o["shipping_address"]["region"],
                    postal_code=o["shipping_address"]["postal_code"],
                    country=o["shipping_address"]["country"],
                ),
            )
            for o in orders
        },
        refunds={
            r["id"]: RefundState(
                refund_id=r["id"],
                order_id=r["order_id"],
                amount_cents=r["amount_cents"],
                approved_by=r["approved_by"],
            )
            for r in refunds
        },
        tickets={
            t["id"]: TicketState(
                ticket_id=t["id"],
                customer_id=t["customer_id"],
                order_id=t.get("order_id"),
                status=t["status"],
            )
            for t in tickets
        },
    )


def _assert_same_state(actual: StoreState, expected: StoreState) -> None:
    assert dict(actual.orders) == dict(expected.orders)
    assert dict(actual.refunds) == dict(expected.refunds)
    assert dict(actual.tickets) == dict(expected.tickets)


def test_the_dataset_is_present() -> None:
    # Guards the parametrised tests below, which would otherwise pass by running nothing.
    # 100 cases, the 24 memory cases of feature 06 and the 20 escalation cases of
    # feature 10.
    assert len(CASES) == 144


@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_case_fixture_loads_through_admin_load(client: TestClient, case: Case) -> None:
    fixture = _jsonable(_resolved(case))

    response = client.post("/admin/load", json=fixture)

    assert response.status_code == 200, f"{case.id}: {response.text}"
    assert response.json() == {table: len(fixture.get(table, [])) for table in STORE_TABLES}


@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_snapshot_after_loading_a_case_matches_its_fixture(client: TestClient, case: Case) -> None:
    fixture = _resolved(case)
    store = StoreApi(client)

    store.load(fixture)
    snapshot = store.snapshot(customer_ids(fixture))

    _assert_same_state(snapshot, _expected_state(fixture, customer_ids(fixture)))


def test_all_case_fixtures_load_together_in_one_request(client: TestClient) -> None:
    merged = _jsonable(merge_fixtures([_resolved(c) for c in CASES]))

    response = client.post("/admin/load", json=merged)

    assert response.status_code == 200, response.text
    assert response.json() == {table: len(merged.get(table, [])) for table in STORE_TABLES}


def test_after_the_merged_load_each_cases_snapshot_matches_its_own_fixture(
    client: TestClient,
) -> None:
    store = StoreApi(client)
    resolved = {c.id: _resolved(c) for c in CASES}
    store.load(merge_fixtures(list(resolved.values())))

    problems: list[str] = []
    for case in CASES:
        fixture = resolved[case.id]
        customers = customer_ids(fixture)
        snapshot = store.snapshot(customers)
        expected = _expected_state(fixture, customers)
        if (dict(snapshot.orders), dict(snapshot.refunds), dict(snapshot.tickets)) != (
            dict(expected.orders),
            dict(expected.refunds),
            dict(expected.tickets),
        ):
            problems.append(case.id)

    assert problems == []


def test_snapshot_shows_a_refund_made_after_the_load(client: TestClient) -> None:
    store = StoreApi(client)
    case = next(c for c in CASES if c.expected.refunds)
    fixture = _resolved(case)
    store.load(fixture)
    before = store.snapshot(customer_ids(fixture))
    refund = case.expected.refunds[0]

    made = client.post(
        f"/orders/{refund.order_id}/refunds",
        json={
            "amount_cents": refund.amount_cents,
            "reason": "Arrived damaged",
            "approved_by": "agent",
        },
    )
    assert made.status_code == 201, made.text
    after = store.snapshot(customer_ids(fixture))

    new = [r for r_id, r in after.refunds.items() if r_id not in before.refunds]
    assert [(r.order_id, r.amount_cents, r.approved_by) for r in new] == [
        (refund.order_id, refund.amount_cents, "agent")
    ]
    assert (
        after.orders[refund.order_id].refunded_cents
        == before.orders[refund.order_id].refunded_cents + refund.amount_cents
    )


def test_snapshot_shows_a_ticket_created_after_the_load(client: TestClient) -> None:
    store = StoreApi(client)
    case = next(c for c in CASES if c.category == "escalate")
    fixture = _resolved(case)
    store.load(fixture)
    before = store.snapshot(customer_ids(fixture))

    made = client.post(
        "/tickets",
        json={
            "customer_id": case.customer_id,
            "reason": "customer_request",
            "summary": "Customer asked for a human.",
        },
    )
    assert made.status_code == 201, made.text
    after = store.snapshot(customer_ids(fixture))

    new = [t for t_id, t in after.tickets.items() if t_id not in before.tickets]
    assert [(t.customer_id, t.status) for t in new] == [(case.customer_id, "open")]


def test_snapshot_leaves_out_other_customers_tickets(client: TestClient) -> None:
    store = StoreApi(client)
    first, second = CASES[0], CASES[-1]
    store.load(merge_fixtures([_resolved(first), _resolved(second)]))

    made = client.post(
        "/tickets",
        json={
            "customer_id": second.customer_id,
            "reason": "customer_request",
            "summary": "Someone else's ticket.",
        },
    )
    assert made.status_code == 201, made.text
    snapshot = store.snapshot(customer_ids(_resolved(first)))

    assert all(t.customer_id in customer_ids(_resolved(first)) for t in snapshot.tickets.values())


def test_load_with_admin_routes_off_raises_admin_routes_disabled(
    client_admin_disabled: TestClient,
) -> None:
    with pytest.raises(AdminRoutesDisabled):
        StoreApi(client_admin_disabled).load(_resolved(CASES[0]))


# Feature 05: injected write failures and the ticket's handoff, against the real store


FAILING_CASES = [c for c in CASES if c.fixture.get("failing_write_orders")]


def test_some_case_makes_the_store_fail_writes() -> None:
    # Guards the parametrised test below, which would otherwise pass by running nothing.
    assert FAILING_CASES


@pytest.mark.parametrize("case", FAILING_CASES, ids=[c.id for c in FAILING_CASES])
def test_a_cases_failing_write_orders_make_the_real_store_fail_its_writes(
    client: TestClient, case: Case
) -> None:
    StoreApi(client).load(_resolved(case))
    before = StoreApi(client).snapshot(customer_ids(_resolved(case)))

    for order_id in case.fixture["failing_write_orders"]:
        refund = client.post(
            f"/orders/{order_id}/refunds",
            json={"amount_cents": 100, "reason": "Arrived damaged", "approved_by": "agent"},
        )
        assert refund.status_code == 503, refund.text
        assert refund.json()["code"] == "injected_fault"

    after = StoreApi(client).snapshot(customer_ids(_resolved(case)))
    _assert_same_state(after, before)


def test_store_api_reads_a_tickets_handoff_from_the_real_store(client: TestClient) -> None:
    case = next(c for c in CASES if c.category == "escalate")
    store = StoreApi(client)
    store.load(_resolved(case))
    made = client.post(
        "/tickets",
        json={
            "customer_id": case.customer_id,
            "reason": "customer_asked",
            "summary": "Customer asked for a human.",
            "handoff": handoff_summary(order_id=None, checked=[], tried=[]),
        },
    )
    assert made.status_code == 201, made.text

    ticket = store.ticket(made.json()["id"])

    assert ticket.id == made.json()["id"]
    assert ticket.customer_id == case.customer_id
    assert ticket.handoff == handoff_summary(order_id=None, checked=[], tried=[])
