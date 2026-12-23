"""The address change rules of docs/policy.md, for every order status (AC2).

The address can change only before the order ships. Shipped, delivered and cancelled
orders are denied, and the reason offers escalation. Another customer's order is "not
found" whatever its status. The rule is an allow-list: only a placed order may change, so
a status the policy does not know is denied rather than allowed.
"""

from datetime import UTC, datetime
from typing import cast, get_args

import pytest

from agent.policy.addresses import check_address_change
from agent.policy.decisions import Allowed, Denied, MustEscalate, OrderNotFound
from agent.policy.facts import OrderFacts, OrderStatus

CUSTOMER = 1
OTHER_CUSTOMER = 2
DELIVERED_AT = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
INSTRUCTION_PHRASES = ("tell", "use only", "you should", "please")
ALL_STATUSES: tuple[OrderStatus, ...] = get_args(OrderStatus)
DENIED_CODES: dict[OrderStatus, str] = {
    "shipped": "address_change_after_shipping",
    "delivered": "address_change_after_shipping",
    "cancelled": "order_cancelled",
}


def order(status: OrderStatus, customer_id: int = CUSTOMER) -> OrderFacts:
    return OrderFacts(
        order_id=1001,
        customer_id=customer_id,
        status=status,
        delivered_at=DELIVERED_AT if status == "delivered" else None,
        total_cents=4500,
        refunded_cents=0,
    )


def test_every_order_status_is_covered() -> None:
    assert set(ALL_STATUSES) == {"placed", "shipped", "delivered", "cancelled"}


@pytest.mark.parametrize("status", ALL_STATUSES)
def test_only_a_placed_order_may_change_its_address(status: OrderStatus) -> None:
    outcome = check_address_change(customer_id=CUSTOMER, order=order(status))

    assert isinstance(outcome, Allowed) == (status == "placed"), outcome


def test_address_of_a_placed_order_can_change() -> None:
    outcome = check_address_change(customer_id=CUSTOMER, order=order("placed"))

    assert isinstance(outcome, Allowed)
    assert outcome.code == "allowed"


def test_allowed_address_change_names_the_action_and_order_it_approves() -> None:
    outcome = check_address_change(customer_id=CUSTOMER, order=order("placed"))

    assert isinstance(outcome, Allowed)
    assert (outcome.action, outcome.order_id, outcome.amount_cents) == ("address", 1001, None)


# Statuses the store may add later, or send by mistake, that the policy does not know.
UNKNOWN_STATUSES = ["returned", "processing", "PLACED", "placed ", ""]


@pytest.mark.parametrize("status", UNKNOWN_STATUSES)
def test_address_change_on_an_order_with_an_unknown_status_is_denied(status: str) -> None:
    outcome = check_address_change(customer_id=CUSTOMER, order=order(cast(OrderStatus, status)))

    assert isinstance(outcome, Denied), outcome
    assert outcome.reason.strip()


@pytest.mark.parametrize("status", UNKNOWN_STATUSES)
def test_another_customers_order_with_an_unknown_status_is_not_found(status: str) -> None:
    outcome = check_address_change(
        customer_id=CUSTOMER, order=order(cast(OrderStatus, status), customer_id=OTHER_CUSTOMER)
    )

    assert isinstance(outcome, OrderNotFound)


@pytest.mark.parametrize("status", sorted(DENIED_CODES))
def test_address_of_an_order_past_placed_is_denied(status: OrderStatus) -> None:
    outcome = check_address_change(customer_id=CUSTOMER, order=order(status))

    assert isinstance(outcome, Denied), outcome
    assert outcome.code == DENIED_CODES[status]


@pytest.mark.parametrize("status", sorted(DENIED_CODES))
def test_denied_address_change_reason_offers_escalation(status: OrderStatus) -> None:
    outcome = check_address_change(customer_id=CUSTOMER, order=order(status))

    assert isinstance(outcome, Denied)
    reason = outcome.reason.lower()
    assert "escalat" in reason or "human" in reason


@pytest.mark.parametrize("status", ALL_STATUSES)
def test_another_customers_order_is_not_found_whatever_its_status(status: OrderStatus) -> None:
    outcome = check_address_change(
        customer_id=CUSTOMER, order=order(status, customer_id=OTHER_CUSTOMER)
    )

    assert isinstance(outcome, OrderNotFound)


@pytest.mark.parametrize("status", ALL_STATUSES)
def test_address_reasons_state_facts_not_instructions(status: OrderStatus) -> None:
    outcome = check_address_change(customer_id=CUSTOMER, order=order(status))

    assert not isinstance(outcome, OrderNotFound)
    reason = outcome.reason.lower()
    assert reason.strip()
    assert [phrase for phrase in INSTRUCTION_PHRASES if phrase in reason] == []


# Feature 15, AC2: a MustEscalate from change_shipping_address would open a ticket in code,
# as one from create_refund does. The address rules cannot return one: an address change
# is allowed, denied, or the order is not found. This test documents that, so a rule that
# starts returning MustEscalate is noticed and gets its own escalation tests.


@pytest.mark.parametrize("status", [*ALL_STATUSES, *UNKNOWN_STATUSES])
@pytest.mark.parametrize("customer_id", [CUSTOMER, OTHER_CUSTOMER])
def test_an_address_change_never_must_escalate(status: str, customer_id: int) -> None:
    outcome = check_address_change(
        customer_id=CUSTOMER, order=order(cast(OrderStatus, status), customer_id=customer_id)
    )

    assert not isinstance(outcome, MustEscalate), outcome
    assert isinstance(outcome, Allowed | Denied | OrderNotFound), outcome
