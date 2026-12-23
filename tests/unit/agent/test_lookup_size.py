"""Order lookups are small enough for the demo turn to fit the local model (feature 18, AC2
and AC3).

In the demo recording of 2026-12-23 the customer wrote "The fountain pen from order 1001
leaks. Can I get a refund?"; the model called list_orders and then get_order(1001). With the
instructions and tool definitions, that single turn was estimated at 4,281 tokens with every
note and every earlier turn already left out, just over the 4,259 the likely rule lets
through at 4,096 tokens, so the model rejected it and the turn ended in a model_failure
ticket.

The store data here is the seed's, built at the moment of the recording, for the demo
customer (customer 1, six orders), served by the fake store exactly as the store's routes
return it. The tools are the real handlers; nothing calls a model.
"""

import json
from datetime import UTC, date, datetime
from typing import Any

import pytest

from agent.context_fit import estimate_request_tokens, estimate_text_tokens, turn_fits
from agent.llm import ModelRequest, tool_output_item, user_item
from agent.prompts import build_instructions
from agent.tools import run_tool, tool_definitions
from agent.tools.memory import SEARCH_MEMORY
from tests.agent_fakes import FakeStore, function_call_item, tool_context

# The moment of the demo recording; the seed's timestamps are measured back from it, with
# microseconds, as the store returns them.
FIXED_NOW = datetime(2026, 12, 23, 18, 21, 24, 449565, tzinfo=UTC)
DEMO_CUSTOMER = 1
DEMO_MESSAGE = "The fountain pen from order 1001 leaks. Can I get a refund?"
# The estimate (agent.context_fit.estimate_text_tokens) of list_orders' output for the demo
# customer's six seeded orders at FIXED_NOW, measured on main's code before this feature
# (main at dee73bd: 1,292 characters, every order with customer_id and three timestamps
# with microseconds), with the same seed bodies and fake store as below.
MAIN_LIST_ORDERS_ESTIMATE = 572
# The same demo turn measured on main: 4,281 with the notes guidance in the instructions
# (as in the recording) and 4,009 without notes. The likely rule lets through 4,259.
MAIN_DEMO_TURN_ESTIMATE = 4281
MODEL_CONTEXT_TOKENS = 4096
REQUIRED_SPARE_TOKENS = 300
LARGEST_SHARE_OF_MAIN = 0.6


def _iso(moment: datetime | None) -> str | None:
    """A timestamp as the store's JSON writes it: UTC with a Z, microseconds kept."""
    if moment is None:
        return None
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _seed_store() -> FakeStore:
    """The demo customer and their seeded orders, as the store's routes return them."""
    from backend.seed.generate import build_seed_fixture

    fixture = build_seed_fixture(FIXED_NOW)
    customer = next(c for c in fixture.customers if c.id == DEMO_CUSTOMER)
    addresses = [a for a in fixture.addresses if a.customer_id == DEMO_CUSTOMER]
    orders: list[dict[str, Any]] = []
    for order in fixture.orders:
        if order.customer_id != DEMO_CUSTOMER:
            continue
        items = [
            {
                "id": item.id,
                "sku": item.sku,
                "name": item.name,
                "quantity": item.quantity,
                "unit_price_cents": item.unit_price_cents,
                "line_total_cents": item.quantity * item.unit_price_cents,
            }
            for item in fixture.order_items
            if item.order_id == order.id
        ]
        orders.append(
            {
                "id": order.id,
                "customer_id": order.customer_id,
                "status": order.status,
                "placed_at": _iso(order.placed_at),
                "shipped_at": _iso(order.shipped_at),
                "delivered_at": _iso(order.delivered_at),
                "total_cents": sum(item["line_total_cents"] for item in items),
                "refunded_cents": sum(
                    r.amount_cents for r in fixture.refunds if r.order_id == order.id
                ),
                "items": items,
                "shipping_address": order.shipping_address.model_dump(mode="json"),
            }
        )
    return FakeStore(
        customers=[
            {
                "id": customer.id,
                "name": customer.name,
                "email": customer.email,
                "created_at": _iso(customer.created_at),
                "addresses": [
                    {"id": a.id, **a.model_dump(mode="json", exclude={"id", "customer_id"})}
                    for a in addresses
                ],
            }
        ],
        orders=orders,
    )


@pytest.fixture
def seed_store() -> FakeStore:
    return _seed_store()


def _output(store: FakeStore, name: str, arguments: str) -> str:
    context = tool_context(DEMO_CUSTOMER, store.transport, now=FIXED_NOW)
    return run_tool(name, arguments, context).to_output()


def test_the_demo_customer_has_the_six_seeded_orders_of_the_recording(
    seed_store: FakeStore,
) -> None:
    orders = json.loads(_output(seed_store, "list_orders", "{}"))["data"]

    assert len(orders) == 6
    assert {order["id"] for order in orders} == {1001, 1002, 1003, 1004, 1005, 1006}


def test_list_orders_for_the_demo_customer_is_at_least_40_percent_smaller(
    seed_store: FakeStore,
) -> None:
    estimate = estimate_text_tokens(_output(seed_store, "list_orders", "{}"))

    assert estimate <= LARGEST_SHARE_OF_MAIN * MAIN_LIST_ORDERS_ESTIMATE, (
        f"list_orders for the six seeded orders is estimated at {estimate} tokens, "
        f"{estimate / MAIN_LIST_ORDERS_ESTIMATE:.0%} of main's {MAIN_LIST_ORDERS_ESTIMATE}; "
        f"it must be at most {LARGEST_SHARE_OF_MAIN:.0%}"
    )


def test_get_order_for_the_fountain_pen_is_smaller_than_on_main(seed_store: FakeStore) -> None:
    # Main: 518 characters, estimated at 204 tokens.
    output = _output(seed_store, "get_order", '{"order_id": 1001}')

    assert json.loads(output)["data"]["items"][0]["name"] == "Fountain pen"
    assert estimate_text_tokens(output) < 204


def _demo_turn(store: FakeStore, *, with_notes: bool) -> ModelRequest:
    """The recorded turn: today's instructions and tools, the pen-refund message, the
    list_orders call and its result, the get_order(1001) call and its result. No notes and
    no earlier turns: everything the loop can leave out is left out."""
    instructions = build_instructions(
        date(2026, 12, 23),
        escalated=False,
        with_notes=with_notes,
        memory_tools=True,
        memory_policy=True,
    )
    tools = tool_definitions() if with_notes else tool_definitions(leave_out={SEARCH_MEMORY.name})
    listed = _output(store, "list_orders", "{}")
    looked_up = _output(store, "get_order", '{"order_id":1001}')
    items = [
        user_item(DEMO_MESSAGE).item,
        function_call_item("call_list", "list_orders", "{}"),
        tool_output_item("call_list", listed).item,
        function_call_item("call_get", "get_order", '{"order_id":1001}'),
        tool_output_item("call_get", looked_up).item,
    ]
    return ModelRequest(instructions=instructions, input=items, tools=tools)


@pytest.mark.parametrize(
    "with_notes",
    [True, False],
    ids=["notes-guidance-as-recorded", "customer-without-notes"],
)
def test_the_demo_turn_fits_the_likely_rule_with_300_tokens_to_spare(
    seed_store: FakeStore, with_notes: bool
) -> None:
    estimate = estimate_request_tokens(_demo_turn(seed_store, with_notes=with_notes))

    assert turn_fits(estimate + REQUIRED_SPARE_TOKENS, MODEL_CONTEXT_TOKENS, "likely"), (
        f"the demo turn is estimated at {estimate} tokens (main: {MAIN_DEMO_TURN_ESTIMATE} "
        f"with notes guidance); with {REQUIRED_SPARE_TOKENS} to spare it must pass the "
        f"likely rule at {MODEL_CONTEXT_TOKENS} tokens"
    )


def test_the_demo_turn_is_smaller_than_it_was_on_main(seed_store: FakeStore) -> None:
    estimate = estimate_request_tokens(_demo_turn(seed_store, with_notes=True))

    assert estimate < MAIN_DEMO_TURN_ESTIMATE
