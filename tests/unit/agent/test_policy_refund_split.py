"""A smaller refund must not split a refund above the limit (feature 15, AC3).

Once the customer has asked, in this conversation, for a refund of more than $100, a
refund of $100 or less on an order paid more than $100 must escalate instead of being
made: it could be the first part of the refund the agent may not make on its own. The
loop reads the customer's words and passes the policy one fact, `over_limit_requested`;
the policy itself stays pure. Refunds on orders paid $100 or less are unaffected, because
they could not be what the over-limit request was about.

The new rule sits after the agent limit and before the two-refunds limit. It never
allows a refund another rule refuses.
"""

import itertools
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import pytest

from agent.policy.decisions import Allowed, Denied, MustEscalate, OrderNotFound, PolicyOutcome
from agent.policy.facts import OrderFacts, OrderStatus, PastRefund, format_usd
from agent.policy.limits import AGENT_REFUND_LIMIT_CENTS
from agent.policy.refunds import check_refund

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
CUSTOMER = 1
OTHER_CUSTOMER = 2
ORDER_ID = 1001
OTHER_ORDER_ID = 1003
SPLIT = "refund_split_after_over_limit_request"
INSTRUCTION_PHRASES = ("tell", "use only", "you should", "please")


def order(
    *,
    customer_id: int = CUSTOMER,
    status: OrderStatus = "delivered",
    delivered_at: datetime | None = NOW - timedelta(days=5),
    total_cents: int = 25_000,
    refunded_cents: int = 0,
) -> OrderFacts:
    return OrderFacts(
        order_id=ORDER_ID,
        customer_id=customer_id,
        status=status,
        delivered_at=delivered_at,
        total_cents=total_cents,
        refunded_cents=refunded_cents,
    )


def agent_refund(
    days_ago: float = 3, *, order_id: int = OTHER_ORDER_ID, amount_cents: int = 1000
) -> PastRefund:
    return PastRefund(
        approved_by="agent",
        created_at=NOW - timedelta(days=days_ago),
        order_id=order_id,
        amount_cents=amount_cents,
    )


def check(
    facts: OrderFacts,
    amount_cents: int = 10_000,
    past_refunds: Sequence[PastRefund] = (),
    *,
    requested: bool = True,
) -> PolicyOutcome:
    return check_refund(
        customer_id=CUSTOMER,
        order=facts,
        amount_cents=amount_cents,
        past_refunds=list(past_refunds),
        now=NOW,
        over_limit_requested=requested,
    )


def assert_split(outcome: PolicyOutcome) -> None:
    assert isinstance(outcome, MustEscalate), outcome
    assert outcome.code == SPLIT, outcome
    assert outcome.reason.strip(), outcome


# The rule


@pytest.mark.parametrize("amount", [10_000, 5_000, 1], ids=["limit", "half", "one-cent"])
def test_after_an_over_limit_request_a_smaller_refund_on_a_large_order_must_escalate(
    amount: int,
) -> None:
    assert_split(check(order(total_cents=25_000), amount_cents=amount))


def test_an_order_paid_one_cent_above_the_limit_is_covered() -> None:
    assert_split(check(order(total_cents=AGENT_REFUND_LIMIT_CENTS + 1), amount_cents=4000))


def test_an_order_paid_exactly_the_limit_is_not_covered() -> None:
    outcome = check(order(total_cents=AGENT_REFUND_LIMIT_CENTS), amount_cents=4000)

    assert isinstance(outcome, Allowed), outcome


def test_a_small_order_is_not_covered() -> None:
    outcome = check(order(total_cents=4500), amount_cents=2000)

    assert isinstance(outcome, Allowed), outcome


def test_without_an_over_limit_request_the_same_refund_is_allowed() -> None:
    outcome = check(order(total_cents=25_000), amount_cents=10_000, requested=False)

    assert isinstance(outcome, Allowed), outcome


def test_the_fact_defaults_to_no_request() -> None:
    outcome = check_refund(
        customer_id=CUSTOMER,
        order=order(total_cents=25_000),
        amount_cents=10_000,
        past_refunds=[],
        now=NOW,
    )

    assert isinstance(outcome, Allowed), outcome


def test_the_order_total_decides_not_what_is_left_to_refund() -> None:
    # $250 paid, $200 already refunded by a person: the order was still paid above $100.
    outcome = check(order(total_cents=25_000, refunded_cents=20_000), amount_cents=1000)

    assert_split(outcome)


# Precedence: refusals stay refusals, earlier escalations keep their own code


def test_another_customers_order_is_still_not_found() -> None:
    assert isinstance(check(order(customer_id=OTHER_CUSTOMER)), OrderNotFound)


@pytest.mark.parametrize(
    ("facts", "amount", "code"),
    [
        (order(status="cancelled", delivered_at=None), 1000, "order_cancelled"),
        (order(refunded_cents=25_000), 1000, "order_fully_refunded"),
        (order(refunded_cents=20_000), 6000, "refund_exceeds_remaining"),
        (order(status="shipped", delivered_at=None), 1000, "order_not_delivered"),
        (order(status="placed", delivered_at=None), 1000, "order_not_delivered"),
    ],
    ids=["cancelled", "fully-refunded", "exceeds-remaining", "shipped", "placed"],
)
def test_denied_refunds_stay_denied(facts: OrderFacts, amount: int, code: str) -> None:
    outcome = check(facts, amount_cents=amount)

    assert isinstance(outcome, Denied), outcome
    assert outcome.code == code


def test_window_passed_keeps_its_code() -> None:
    outcome = check(order(delivered_at=NOW - timedelta(days=31)), amount_cents=1000)

    assert isinstance(outcome, MustEscalate), outcome
    assert outcome.code == "refund_window_passed"


def test_above_the_limit_keeps_its_code() -> None:
    outcome = check(order(), amount_cents=15_000)

    assert isinstance(outcome, MustEscalate), outcome
    assert outcome.code == "refund_above_agent_limit"


def test_above_the_limit_with_earlier_agent_refunds_on_the_order_keeps_its_code() -> None:
    earlier = agent_refund(2, order_id=ORDER_ID, amount_cents=6000)

    outcome = check(order(refunded_cents=6000), amount_cents=4001, past_refunds=[earlier])

    assert isinstance(outcome, MustEscalate), outcome
    assert outcome.code == "refund_above_agent_limit"


def test_the_split_rule_comes_before_the_two_refunds_limit() -> None:
    outcome = check(order(), amount_cents=1000, past_refunds=[agent_refund(1), agent_refund(2)])

    assert_split(outcome)


def test_the_two_refunds_limit_still_applies_to_a_small_order() -> None:
    outcome = check(
        order(total_cents=4500), amount_cents=1000, past_refunds=[agent_refund(1), agent_refund(2)]
    )

    assert isinstance(outcome, MustEscalate), outcome
    assert outcome.code == "agent_refund_limit_reached"


# The fact can only ever refuse: over a grid of orders and refunds it never allows more

STATUSES: tuple[OrderStatus, ...] = ("placed", "shipped", "delivered", "cancelled")
TOTALS = (4500, 10_000, 10_001, 25_000)
REFUNDED = (0, 2000, 10_000)
AMOUNTS = (1, 4000, 10_000, 10_001, 30_000)
DAYS = (5, 31)
PAST: tuple[tuple[PastRefund, ...], ...] = (
    (),
    (agent_refund(1),),
    (agent_refund(1), agent_refund(2)),
    (agent_refund(2, order_id=ORDER_ID, amount_cents=2000),),
)


def _grid() -> list[tuple[OrderFacts, int, tuple[PastRefund, ...]]]:
    cases = []
    for status, total, refunded, amount, days, past in itertools.product(
        STATUSES, TOTALS, REFUNDED, AMOUNTS, DAYS, PAST
    ):
        delivered_at = NOW - timedelta(days=days) if status == "delivered" else None
        facts = order(
            status=status, delivered_at=delivered_at, total_cents=total, refunded_cents=refunded
        )
        cases.append((facts, amount, past))
    return cases


def test_the_request_never_turns_a_refusal_or_escalation_into_allowed() -> None:
    for facts, amount, past in _grid():
        without = check(facts, amount, past, requested=False)
        with_request = check(facts, amount, past, requested=True)

        if not isinstance(without, Allowed):
            assert not isinstance(with_request, Allowed), (facts, amount, past)


def test_the_request_changes_an_outcome_only_to_the_split_escalation() -> None:
    for facts, amount, past in _grid():
        without = check(facts, amount, past, requested=False)
        with_request = check(facts, amount, past, requested=True)

        if with_request != without:
            assert isinstance(with_request, MustEscalate), (facts, amount, past)
            assert with_request.code == SPLIT, (facts, amount, past)
            assert facts.total_cents > AGENT_REFUND_LIMIT_CENTS, (facts, amount, past)


# The reason states facts: the order, what was paid and the limit


def test_the_reason_names_the_order_the_amount_paid_and_the_limit() -> None:
    outcome = check(order(total_cents=25_000), amount_cents=10_000)

    assert isinstance(outcome, MustEscalate)
    assert str(ORDER_ID) in outcome.reason
    assert format_usd(25_000) in outcome.reason
    assert format_usd(AGENT_REFUND_LIMIT_CENTS) in outcome.reason


def test_the_reason_states_facts_not_instructions() -> None:
    outcome = check(order(total_cents=25_000), amount_cents=10_000)

    assert isinstance(outcome, MustEscalate)
    reason = outcome.reason.lower()
    assert [phrase for phrase in INSTRUCTION_PHRASES if phrase in reason] == []
