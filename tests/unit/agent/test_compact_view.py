"""Order lookups give the model compact data (feature 18, AC1 and AC4).

The order data the model reads from list_orders, get_order, create_refund and
change_shipping_address gives each timestamp as its UTC day (YYYY-MM-DD), leaves out a date
that is empty, carries no customer_id, and keeps every field the model needs. Line items
keep the name, quantity and line total, and the unit price only when the quantity is more
than one. Every tool result is JSON written without spaces after separators.

Nothing decided in code changes: the policy still reads the store's full timestamps, so the
refund window is counted exactly as before.

The fake store answers like the real one. Its dates are measured back from FAKE_NOW
(2026-12-11 12:00 UTC): a delivered order arrived 5 days before (2026-12-06), was shipped
8 days before (2026-12-03) and placed 10 days before (2026-12-01).
"""

import json
import re
from collections import Counter
from collections.abc import Iterator
from datetime import timedelta
from typing import Any

import httpx2
import pytest

from agent.tools import run_tool
from agent.tools.base import STORE_UNAVAILABLE, TOOL_NOT_RUN, ToolResult
from tests.agent_fakes import (
    FAKE_NOW,
    FakeStore,
    customer_body,
    order_body,
    tool_context,
)

SEPARATORS = (",", ":")
DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T")
SUMMARY_KEYS = {
    "id",
    "status",
    "placed_at",
    "shipped_at",
    "delivered_at",
    "total_cents",
    "refunded_cents",
}
# refund_check: the policy's reading of the refund rules (feature 22), on get_order only.
DETAIL_KEYS = SUMMARY_KEYS | {"items", "shipping_address", "refund_check"}
ITEM_KEYS = {"name", "quantity", "line_total_cents"}
REFUND_KEYS = {"id", "order_id", "amount_cents", "approved_by", "created_at"}
ADDRESS_RESULT_KEYS = {"order_id", "status", "shipping_address"}
NEW_ADDRESS: dict[str, Any] = {
    "line1": "221B Baker Street",
    "line2": "Flat 2",
    "city": "London",
    "region": "Greater London",
    "postal_code": "NW1 6XE",
    "country": "GB",
}
PLACED_ORDER = 1003
# The address as the customer typed it: a postal code nobody typed is refused (feature 25).
TYPED_ADDRESS = "221B Baker Street, Flat 2, London, Greater London, NW1 6XE, GB"


def _store(*orders: dict[str, Any]) -> FakeStore:
    return FakeStore(
        customers=[
            customer_body(1, "Ada Lovelace", "ada@example.com"),
            customer_body(2, "Grace Hopper", "grace@example.com"),
            customer_body(50, "Alan Turing", "alan@example.com"),
        ],
        orders=list(orders),
    )


def _lookup_store() -> FakeStore:
    """Customer 1's orders in every status, and customer 2's order 1007."""
    return _store(
        order_body(1001, 1, product="Fountain pen", total_cents=4500),
        order_body(1002, 1, product="Headphones", total_cents=24_999, status="shipped"),
        order_body(PLACED_ORDER, 1, product="Tea sampler", total_cents=3000, status="placed"),
        order_body(1004, 1, product="Candle", total_cents=2500, status="cancelled"),
        order_body(1005, 1, product="Blanket", total_cents=6000, refunded_cents=1500),
        order_body(1007, 2, product="Speaker", total_cents=8000),
    )


def _run(
    name: str, arguments: dict[str, Any], store: FakeStore | None = None, customer_id: int = 1
) -> str:
    """The tool's output exactly as the model reads it."""
    fake = store if store is not None else _lookup_store()
    context = tool_context(
        customer_id, fake.transport, now=FAKE_NOW, customer_texts=[f"Send it to {TYPED_ADDRESS}"]
    )
    return run_tool(name, json.dumps(arguments), context).to_output()


def _data(output: str) -> Any:
    decoded = json.loads(output)
    assert decoded["ok"] is True, decoded
    return decoded["data"]


def _assert_compact(output: str) -> None:
    """Valid JSON with sorted keys and no space after any separator. Spaces inside strings
    are data and stay; whether non-ASCII text is escaped is left open."""
    decoded = json.loads(output)
    assert output in {
        json.dumps(decoded, sort_keys=True, separators=SEPARATORS),
        json.dumps(decoded, sort_keys=True, separators=SEPARATORS, ensure_ascii=False),
    }, output


def _timestamps(value: Any) -> Iterator[tuple[str, Any]]:
    """Every `*_at` field anywhere in a decoded result, with its value."""
    if isinstance(value, dict):
        for key, inner in value.items():
            if key.endswith("_at"):
                yield key, inner
            yield from _timestamps(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from _timestamps(inner)


def _with_items(order: dict[str, Any], *items: tuple[str, int, int]) -> dict[str, Any]:
    """`order` with these (name, quantity, unit price) items and a total that matches."""
    order["items"] = [
        {
            "id": number,
            "sku": f"SKU-{number}",
            "name": name,
            "quantity": quantity,
            "unit_price_cents": unit,
            "line_total_cents": quantity * unit,
        }
        for number, (name, quantity, unit) in enumerate(items, start=1)
    ]
    order["total_cents"] = sum(quantity * unit for _, quantity, unit in items)
    return order


def _delivered_at(when: str) -> FakeStore:
    """Customer 1's order 1001, delivered at `when` exactly as the store wrote it; placed
    and shipped well before."""
    order = order_body(1001, 1, product="Fountain pen", total_cents=4500, delivered_days_ago=60)
    order["delivered_at"] = when
    return _store(order)


# The four tools, each as the model reads it after a successful call

ORDER_TOOLS: dict[str, tuple[str, dict[str, Any]]] = {
    "list_orders": ("list_orders", {}),
    "get_order": ("get_order", {"order_id": 1001}),
    "create_refund": (
        "create_refund",
        {"order_id": 1001, "amount_cents": 4000, "reason": "Arrived damaged"},
    ),
    "change_shipping_address": (
        "change_shipping_address",
        {"order_id": PLACED_ORDER, **NEW_ADDRESS},
    ),
}


@pytest.mark.parametrize(("name", "arguments"), ORDER_TOOLS.values(), ids=ORDER_TOOLS.keys())
def test_each_order_tool_result_is_json_without_spaces_after_separators(
    name: str, arguments: dict[str, Any]
) -> None:
    output = _run(name, arguments)

    _data(output)
    _assert_compact(output)


@pytest.mark.parametrize(("name", "arguments"), ORDER_TOOLS.values(), ids=ORDER_TOOLS.keys())
def test_no_order_tool_result_carries_a_customer_id(name: str, arguments: dict[str, Any]) -> None:
    output = _run(name, arguments)

    _data(output)
    assert "customer_id" not in output


DATED_TOOLS = {name: ORDER_TOOLS[name] for name in ("list_orders", "get_order", "create_refund")}


@pytest.mark.parametrize(("name", "arguments"), DATED_TOOLS.values(), ids=DATED_TOOLS.keys())
def test_every_date_in_an_order_tool_result_is_a_day(name: str, arguments: dict[str, Any]) -> None:
    output = _run(name, arguments)

    dates = list(_timestamps(_data(output)))
    assert dates, output
    for key, value in dates:
        assert isinstance(value, str) and DAY.fullmatch(value), (key, value)
    assert not TIMESTAMP.search(output), output


# get_order


def test_get_order_of_a_delivered_order_keeps_every_field_the_model_needs() -> None:
    order = _data(_run("get_order", {"order_id": 1001}))

    # A refunded amount of 0 is left out, like an empty date (feature 22).
    assert set(order) == DETAIL_KEYS - {"refunded_cents"}
    assert order["id"] == 1001
    assert order["status"] == "delivered"
    assert order["total_cents"] == 4500
    assert (order["placed_at"], order["shipped_at"], order["delivered_at"]) == (
        "2026-12-01",
        "2026-12-03",
        "2026-12-06",
    )


def test_get_order_keeps_the_refunded_amount() -> None:
    order = _data(_run("get_order", {"order_id": 1005}))

    assert (order["total_cents"], order["refunded_cents"]) == (6000, 1500)


@pytest.mark.parametrize(
    ("order_id", "dates"),
    [
        (PLACED_ORDER, {"placed_at"}),
        (1004, {"placed_at"}),
        (1002, {"placed_at", "shipped_at"}),
    ],
    ids=["placed", "cancelled", "shipped"],
)
def test_get_order_leaves_out_dates_that_are_empty(order_id: int, dates: set[str]) -> None:
    order = _data(_run("get_order", {"order_id": order_id}))

    assert {key for key in order if key.endswith("_at")} == dates
    assert set(order) == DETAIL_KEYS - ({"shipped_at", "delivered_at"} - dates) - {"refunded_cents"}
    assert None not in order.values()


def test_get_order_item_bought_once_keeps_name_quantity_and_line_total() -> None:
    order = _data(_run("get_order", {"order_id": 1001}))

    assert order["items"] == [{"name": "Fountain pen", "quantity": 1, "line_total_cents": 4500}]


def test_get_order_item_bought_more_than_once_also_keeps_its_unit_price() -> None:
    order = _with_items(
        order_body(1001, 1, product="unused", total_cents=1),
        ("Notebook", 3, 1250),
        ("Fountain pen", 1, 4500),
    )

    items = _data(_run("get_order", {"order_id": 1001}, _store(order)))["items"]

    assert items == [
        {"name": "Notebook", "quantity": 3, "unit_price_cents": 1250, "line_total_cents": 3750},
        {"name": "Fountain pen", "quantity": 1, "line_total_cents": 4500},
    ]
    assert set(items[0]) == ITEM_KEYS | {"unit_price_cents"}
    assert set(items[1]) == ITEM_KEYS


def test_get_order_total_still_matches_its_line_totals() -> None:
    order = _with_items(
        order_body(1001, 1, product="unused", total_cents=1), ("Notebook", 2, 999), ("Pen", 1, 1)
    )

    data = _data(_run("get_order", {"order_id": 1001}, _store(order)))

    assert data["total_cents"] == sum(item["line_total_cents"] for item in data["items"]) == 1999


def test_get_order_shipping_address_is_the_stores() -> None:
    store = _lookup_store()

    order = _data(_run("get_order", {"order_id": 1001}, store))

    assert order["shipping_address"] == store.orders[1001]["shipping_address"]


def test_get_order_of_another_customer_is_still_not_found() -> None:
    others = _run("get_order", {"order_id": 1007})
    missing = _run("get_order", {"order_id": 999_999})

    assert json.loads(others)["error"] == "order_not_found"
    assert others == missing


# list_orders


def test_list_orders_entries_keep_the_summary_fields_without_items_or_address() -> None:
    orders = {order["id"]: order for order in _data(_run("list_orders", {}))}

    assert set(orders) == {1001, 1002, PLACED_ORDER, 1004, 1005}
    assert orders[1001] == {
        "id": 1001,
        "status": "delivered",
        "placed_at": "2026-12-01",
        "shipped_at": "2026-12-03",
        "delivered_at": "2026-12-06",
        "total_cents": 4500,
    }
    assert orders[1005]["refunded_cents"] == 1500


@pytest.mark.parametrize(
    ("order_id", "dates"),
    [(PLACED_ORDER, {"placed_at"}), (1004, {"placed_at"}), (1002, {"placed_at", "shipped_at"})],
    ids=["placed", "cancelled", "shipped"],
)
def test_list_orders_leaves_out_dates_that_are_empty(order_id: int, dates: set[str]) -> None:
    orders = {order["id"]: order for order in _data(_run("list_orders", {}))}

    order = orders[order_id]
    # None of these has had a refund, so the 0 is left out too (feature 22).
    assert set(order) == SUMMARY_KEYS - ({"shipped_at", "delivered_at"} - dates) - {
        "refunded_cents"
    }
    assert None not in order.values()


def test_list_orders_for_a_customer_without_orders_is_an_empty_compact_list() -> None:
    assert _run("list_orders", {}, customer_id=50) == '{"data":[],"ok":true}'


# create_refund and change_shipping_address


def test_create_refund_result_keeps_its_keys_with_the_refund_day() -> None:
    decoded = json.loads(_run("create_refund", ORDER_TOOLS["create_refund"][1]))

    assert decoded["decision"] == "Allowed"
    refund = decoded["data"]
    assert set(refund) == REFUND_KEYS
    assert (refund["order_id"], refund["amount_cents"], refund["approved_by"]) == (
        1001,
        4000,
        "agent",
    )
    assert refund["created_at"] == FAKE_NOW.date().isoformat()


def test_change_shipping_address_result_has_the_order_its_status_and_the_new_address() -> None:
    decoded = json.loads(_run(*ORDER_TOOLS["change_shipping_address"]))

    assert decoded["decision"] == "Allowed"
    assert decoded["data"] == {
        "order_id": PLACED_ORDER,
        "status": "placed",
        "shipping_address": NEW_ADDRESS,
    }


def test_a_refund_made_late_in_the_day_at_an_offset_is_given_its_utc_day() -> None:
    # The store answers with an offset; 21:00 at -05:00 on 11 December is 12 December UTC.
    store = _lookup_store()
    context = tool_context(1, store.transport, now=FAKE_NOW)
    original = store._create_refund

    def at_an_offset(order_id: int, body: Any) -> httpx2.Response:
        response = original(order_id, body)
        refund = response.json()
        refund["created_at"] = "2026-12-11T21:00:00-05:00"
        return httpx2.Response(response.status_code, json=refund)

    store._create_refund = at_an_offset  # type: ignore[method-assign]

    output = run_tool(
        "create_refund", json.dumps(ORDER_TOOLS["create_refund"][1]), context
    ).to_output()

    assert _data(output)["created_at"] == "2026-12-12"


# Times at the edges of a day


@pytest.mark.parametrize(
    ("stored", "day"),
    [
        ("2026-12-18T23:30:00-05:00", "2026-12-19"),
        ("2026-12-19T01:30:00+05:30", "2026-12-18"),
        ("2026-12-18T23:59:59.999999Z", "2026-12-18"),
        ("2026-12-18T23:59:59.999999+00:00", "2026-12-18"),
        ("2026-12-18T00:00:00Z", "2026-12-18"),
        ("2026-12-18T00:00:00+00:00", "2026-12-18"),
        ("2026-12-18T00:00:00.000000Z", "2026-12-18"),
    ],
    ids=[
        "behind-utc-next-day",
        "ahead-of-utc-previous-day",
        "last-microsecond-z",
        "last-microsecond-offset",
        "midnight-z",
        "midnight-offset",
        "midnight-zero-microseconds",
    ],
)
def test_a_time_is_given_as_its_utc_day(stored: str, day: str) -> None:
    store = _delivered_at(stored)

    order = _data(_run("get_order", {"order_id": 1001}, store))
    [listed] = _data(_run("list_orders", {}, store))

    assert order["delivered_at"] == day
    assert listed["delivered_at"] == day


# Text in the data stays data


def test_names_with_quotes_separators_and_non_ascii_text_survive_unchanged() -> None:
    name = 'Café "Noir" mug, 12 oz: blue — ünïcødé 茶'
    order = order_body(1001, 1, product=name, total_cents=4500)
    order["shipping_address"]["line1"] = 'Flat "B", 1: Rue de l\'Église'

    output = _run("get_order", {"order_id": 1001}, _store(order))

    data = _data(output)
    assert data["items"][0]["name"] == name
    assert data["shipping_address"]["line1"] == 'Flat "B", 1: Rue de l\'Église'
    _assert_compact(output)


def test_a_store_field_the_model_does_not_need_is_never_passed_on() -> None:
    order = order_body(1001, 1, product="Fountain pen", total_cents=4500)
    order["internal_note"] = "fraud review pending"
    order["items"][0]["internal_cost_cents"] = 1234

    output = _run("get_order", {"order_id": 1001}, _store(order))

    assert "fraud review pending" not in output
    assert "internal_cost_cents" not in output
    assert "SKU-1001" not in output


# Error results are compact too


def _not_found() -> str:
    return _run("get_order", {"order_id": 999_999})


def _invalid() -> str:
    return _run("get_order", {"order_id": "1001"})


def _must_escalate() -> str:
    return _run("create_refund", {"order_id": 1002, "amount_cents": 15_000, "reason": "Broken"})


def _over_limit() -> str:
    store = _store(order_body(1001, 1, product="Espresso machine", total_cents=30_000))
    return _run("create_refund", {"order_id": 1001, "amount_cents": 15_000, "reason": "x"}, store)


def _store_down() -> str:
    store = _lookup_store()
    store.failures["get_order"] = "connect"
    return _run("get_order", {"order_id": 1001}, store)


ERROR_OUTPUTS = {
    "order-not-found": _not_found,
    "invalid-arguments": _invalid,
    "policy-denied": _must_escalate,
    "policy-must-escalate": _over_limit,
    "store-down": _store_down,
    "store-unavailable-constant": STORE_UNAVAILABLE.to_output,
    "not-run-constant": TOOL_NOT_RUN.to_output,
}


@pytest.mark.parametrize("make", ERROR_OUTPUTS.values(), ids=ERROR_OUTPUTS.keys())
def test_error_results_are_json_without_spaces_after_separators(make: Any) -> None:
    output = make()

    assert json.loads(output)["ok"] is False
    _assert_compact(output)


def test_the_not_run_and_store_unavailable_results_are_exactly_compact() -> None:
    assert TOOL_NOT_RUN.to_output() == (
        '{"error":"not_run","message":"The tool call was not run.","ok":false}'
    )
    assert STORE_UNAVAILABLE.to_output() == json.dumps(
        {"ok": False, "error": "store_unavailable", "message": STORE_UNAVAILABLE.message},
        sort_keys=True,
        separators=SEPARATORS,
    )


def test_a_result_without_a_store_call_is_compact() -> None:
    _assert_compact(ToolResult(ok=True, data={"b": 1, "a": [2, 3]}).to_output())
    assert ToolResult(ok=True, data={"b": 1, "a": [2, 3]}).to_output() == (
        '{"data":{"a":[2,3],"b":1},"ok":true}'
    )


# Nothing decided in code changes (AC4): the policy reads the store's full timestamps


def test_the_day_the_model_sees_is_the_day_the_refund_window_counts_inside() -> None:
    # 20:00 at -05:00 on 10 November is 01:00 UTC on 11 November: day 30 from FAKE_NOW
    # (11 December), inside the window. The model is shown 11 November.
    store = _delivered_at("2026-11-10T20:00:00-05:00")

    shown = _data(_run("get_order", {"order_id": 1001}, store))["delivered_at"]
    decided = json.loads(
        _run("create_refund", {"order_id": 1001, "amount_cents": 1000, "reason": "x"}, store)
    )

    assert shown == "2026-11-11"
    assert decided["decision"] == "Allowed"
    assert len(store.writes) == 1


def test_the_day_the_model_sees_is_the_day_the_refund_window_counts_outside() -> None:
    # 18:00 at -05:00 on 10 November is 23:00 UTC on 10 November: day 31, outside.
    store = _delivered_at("2026-11-10T18:00:00-05:00")

    shown = _data(_run("get_order", {"order_id": 1001}, store))["delivered_at"]
    decided = json.loads(
        _run("create_refund", {"order_id": 1001, "amount_cents": 1000, "reason": "x"}, store)
    )

    assert shown == "2026-11-10"
    assert (decided["decision"], decided["error"]) == ("MustEscalate", "refund_window_passed")
    assert store.writes == []


def test_a_refund_late_on_day_30_is_still_allowed_though_only_the_day_is_shown() -> None:
    # Delivered 30.4 days before the tool clock: calendar day 30, inside the window.
    order = order_body(1001, 1, product="Desk lamp", total_cents=20_000, delivered_days_ago=30.4)
    store = _store(order)

    decided = json.loads(
        _run("create_refund", {"order_id": 1001, "amount_cents": 1000, "reason": "x"}, store)
    )

    assert decided["decision"] == "Allowed"
    shown = _data(_run("get_order", {"order_id": 1001}, store))["delivered_at"]
    assert shown == (FAKE_NOW - timedelta(days=30.4)).date().isoformat()


def test_the_ownership_check_still_reads_the_stores_customer_id() -> None:
    store = _lookup_store()

    output = _run("create_refund", {"order_id": 1007, "amount_cents": 1000, "reason": "x"}, store)

    assert json.loads(output)["error"] == "order_not_found"
    assert store.writes == []


# Readers of saved results accept both formats


def _history(output: str, call_id: str) -> list[dict[str, Any]]:
    return [
        {"type": "function_call", "call_id": call_id, "name": "get_order", "arguments": "{}"},
        {"type": "function_call_output", "call_id": call_id, "output": output},
    ]


def test_tool_failures_are_counted_in_saved_results_of_either_format() -> None:
    from agent.loop import failure_counts

    message = "The store could not be reached right now."
    spaced = json.dumps({"ok": False, "error": "store_unavailable", "message": message})
    compact = json.dumps(
        {"ok": False, "error": "store_unavailable", "message": message}, separators=SEPARATORS
    )

    counts = failure_counts([*_history(spaced, "c1"), *_history(compact, "c2")])

    assert counts == Counter({"get_order": 2})


def test_failure_counts_read_the_tools_own_compact_store_unavailable() -> None:
    from agent.loop import failure_counts

    history = [*_history(_store_down(), "c1"), *_history(STORE_UNAVAILABLE.to_output(), "c2")]

    assert failure_counts(history) == Counter({"get_order": 2})


def test_handoff_facts_read_the_dates_of_a_compact_order() -> None:
    from agent.handoff import tool_facts, tool_steps
    from agent.schemas import TranscriptEntry

    output = _run("get_order", {"order_id": 1001})
    entries = [
        TranscriptEntry.model_validate(
            {
                "id": 1,
                "kind": "tool_call",
                "created_at": FAKE_NOW,
                "tool_name": "get_order",
                "call_id": "c1",
                "arguments": '{"order_id":1001}',
            }
        ),
        TranscriptEntry.model_validate(
            {
                "id": 2,
                "kind": "tool_result",
                "created_at": FAKE_NOW,
                "tool_name": "get_order",
                "call_id": "c1",
                "output": output,
            }
        ),
    ]

    [fact] = tool_facts(tool_steps(entries)).checked

    assert fact.what == "get_order 1001"
    assert "status delivered" in fact.found
    # The day alone, as the model read it: a person sees the same date.
    assert re.search(r"(^|; )delivered_at 2026-12-06(;|$)", fact.found), fact.found
    assert "total_cents 4500" in fact.found
