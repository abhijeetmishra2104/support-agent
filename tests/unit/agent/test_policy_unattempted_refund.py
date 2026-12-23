"""When an over-limit refund request the model never tried must go to a person (feature 17,
AC4 and AC5).

`unattempted_request_escalates` is pure policy: given the customer in the session and the
order the request is about, it says whether the request needs a person. Only the
customer's own order counts. An order that no one may refund (cancelled, or nothing left
to refund) is not escalated, for the same reason the refund rules deny before they
escalate: a person could not approve it either. Otherwise it escalates when more than the
agent's $100 is left to refund: the window and the delivery status do not matter here,
because a person reviews the request whatever they are.
"""

from datetime import UTC, datetime, timedelta

import pytest

from agent.policy.facts import OrderFacts, OrderStatus
from agent.policy.limits import AGENT_REFUND_LIMIT_CENTS

NOW = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)
CUSTOMER = 1
OTHER_CUSTOMER = 2


def order(
    *,
    customer_id: int = CUSTOMER,
    status: OrderStatus = "delivered",
    delivered_days_ago: int | None = 12,
    total_cents: int = 24_999,
    refunded_cents: int = 0,
) -> OrderFacts:
    delivered_at = (
        NOW - timedelta(days=delivered_days_ago)
        if delivered_days_ago is not None and status == "delivered"
        else None
    )
    return OrderFacts(
        order_id=1002,
        customer_id=customer_id,
        status=status,
        delivered_at=delivered_at,
        total_cents=total_cents,
        refunded_cents=refunded_cents,
    )


def escalates(facts: OrderFacts, customer_id: int = CUSTOMER) -> bool:
    from agent.policy.refunds import unattempted_request_escalates

    return unattempted_request_escalates(customer_id=customer_id, order=facts)


def test_the_demo_order_escalates() -> None:
    # Order 1002: $249.99, delivered 11 December, asked about on 23 December.
    assert escalates(order()) is True


def test_another_customers_order_never_escalates() -> None:
    assert escalates(order(customer_id=OTHER_CUSTOMER)) is False


def test_a_cancelled_order_does_not_escalate() -> None:
    assert escalates(order(status="cancelled")) is False


def test_a_fully_refunded_order_does_not_escalate() -> None:
    assert escalates(order(refunded_cents=24_999)) is False


@pytest.mark.parametrize(
    ("total_cents", "refunded_cents", "expected"),
    [
        (AGENT_REFUND_LIMIT_CENTS, 0, False),
        (AGENT_REFUND_LIMIT_CENTS + 1, 0, True),
        (4_500, 0, False),
        (24_999, 24_999 - AGENT_REFUND_LIMIT_CENTS, False),
        (24_999, 24_999 - AGENT_REFUND_LIMIT_CENTS - 1, True),
        (24_999, 15_000, False),
        (30_000, 5_000, True),
    ],
    ids=[
        "total-exactly-100",
        "total-100.01",
        "small-order",
        "exactly-100-left",
        "100.01-left",
        "99.99-left",
        "250-left",
    ],
)
def test_it_escalates_only_when_more_than_100_dollars_is_left(
    total_cents: int, refunded_cents: int, expected: bool
) -> None:
    facts = order(total_cents=total_cents, refunded_cents=refunded_cents)

    assert escalates(facts) is expected


@pytest.mark.parametrize("status", ["placed", "shipped"])
def test_an_order_not_yet_delivered_still_escalates(status: OrderStatus) -> None:
    assert escalates(order(status=status, delivered_days_ago=None)) is True


@pytest.mark.parametrize("days", [30, 31, 90])
def test_the_refund_window_does_not_matter(days: int) -> None:
    assert escalates(order(delivered_days_ago=days)) is True


def test_another_customers_large_order_does_not_escalate_even_with_money_left() -> None:
    assert escalates(order(customer_id=OTHER_CUSTOMER, total_cents=90_000)) is False
