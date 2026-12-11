"""The refund rules of docs/policy.md, checked in code with no model involved (AC1).

Each rule is tested on both sides of its boundary, and the rules are checked in the order
the spec lists them: the first one that matches decides. Windows are counted in UTC
calendar days, so a refund delivered on day 0 is still inside the window on day 30 at any
time of day, and outside it from the first second of day 31.

Rule 6 follows docs/policy.md, "up to $100 per order": the agent-approved refunds already
made on this order count toward the $100 together with the new one, whatever their date.
Refunds approved by a human, and refunds on the customer's other orders, do not.
"""

import dataclasses
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta, timezone
from typing import Literal

import pytest

from agent.policy.decisions import Allowed, Denied, MustEscalate, OrderNotFound, PolicyOutcome
from agent.policy.facts import OrderFacts, OrderStatus, PastRefund, days_between, format_usd
from agent.policy.limits import (
    AGENT_REFUND_LIMIT_CENTS,
    AGENT_REFUNDS_WINDOW_DAYS,
    MAX_AGENT_REFUNDS_IN_WINDOW,
    REFUND_WINDOW_DAYS,
)
from agent.policy.refunds import check_refund

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
CUSTOMER = 1
OTHER_CUSTOMER = 2
ORDER_ID = 1001
# Another of the customer's orders: refunds on it count toward rule 7 but not rule 6.
OTHER_ORDER_ID = 1003
# Large enough that the amount checks below are never capped by what was paid.
TOTAL = 50_000
INSTRUCTION_PHRASES = ("tell", "use only", "you should", "please")

Kind = type[Allowed] | type[Denied] | type[MustEscalate]


def order(
    *,
    customer_id: int = CUSTOMER,
    status: OrderStatus = "delivered",
    delivered_at: datetime | None = NOW - timedelta(days=5),
    total_cents: int = TOTAL,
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


def delivered_days_ago(days: int) -> OrderFacts:
    return order(delivered_at=NOW - timedelta(days=days))


def agent_refund(
    days_ago: float = 3, *, order_id: int = OTHER_ORDER_ID, amount_cents: int = 1000
) -> PastRefund:
    """An earlier agent-approved refund, by default $10.00 on another of the customer's
    orders, so it counts toward rule 7 only."""
    return PastRefund(
        approved_by="agent",
        created_at=NOW - timedelta(days=days_ago),
        order_id=order_id,
        amount_cents=amount_cents,
    )


def human_refund(
    days_ago: float = 3, *, order_id: int = OTHER_ORDER_ID, amount_cents: int = 1000
) -> PastRefund:
    return PastRefund(
        approved_by="human",
        created_at=NOW - timedelta(days=days_ago),
        order_id=order_id,
        amount_cents=amount_cents,
    )


def check(
    facts: OrderFacts,
    amount_cents: int = 4000,
    past_refunds: Sequence[PastRefund] = (),
    *,
    now: datetime = NOW,
    customer_id: int = CUSTOMER,
) -> PolicyOutcome:
    return check_refund(
        customer_id=customer_id,
        order=facts,
        amount_cents=amount_cents,
        past_refunds=list(past_refunds),
        now=now,
    )


def assert_decision(outcome: PolicyOutcome, kind: Kind, code: str) -> None:
    assert isinstance(outcome, kind), outcome
    assert outcome.code == code, outcome
    assert outcome.reason.strip(), outcome


def assert_allowed(outcome: PolicyOutcome) -> None:
    assert_decision(outcome, Allowed, "allowed")


# The limits


def test_limits_match_the_written_policy() -> None:
    assert AGENT_REFUND_LIMIT_CENTS == 10_000
    assert REFUND_WINDOW_DAYS == 30
    assert AGENT_REFUNDS_WINDOW_DAYS == 30
    assert MAX_AGENT_REFUNDS_IN_WINDOW == 2


def test_decisions_are_immutable() -> None:
    decision = Denied(code="order_cancelled", reason="Order 1001 is cancelled.")

    with pytest.raises(dataclasses.FrozenInstanceError):
        decision.code = "allowed"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("cents", "text"), [(1, "$0.01"), (4500, "$45.00"), (10_000, "$100.00"), (10_001, "$100.01")]
)
def test_format_usd_shows_cents_as_dollars(cents: int, text: str) -> None:
    assert format_usd(cents) == text


# Counting days: UTC calendar days, not 24-hour periods


def test_days_between_counts_calendar_days_not_elapsed_hours() -> None:
    earlier = datetime(2026, 11, 11, 0, 0, 1, tzinfo=UTC)

    assert days_between(earlier, datetime(2026, 12, 11, 23, 59, 59, tzinfo=UTC)) == 30
    assert days_between(earlier, datetime(2026, 12, 12, 0, 0, 0, tzinfo=UTC)) == 31


def test_days_between_the_same_day_is_zero() -> None:
    assert days_between(NOW.replace(hour=0), NOW.replace(hour=23)) == 0


def test_days_between_converts_offsets_to_utc() -> None:
    # 20:00 at -05:00 on 10 November is 01:00 UTC on 11 November.
    earlier = datetime(2026, 11, 10, 20, 0, tzinfo=timezone(timedelta(hours=-5)))

    assert days_between(earlier, NOW) == 30


# Rule 1: the order must belong to the session customer


def test_another_customers_order_is_not_found() -> None:
    outcome = check(order(customer_id=OTHER_CUSTOMER))

    assert isinstance(outcome, OrderNotFound)


@pytest.mark.parametrize(
    "facts",
    [
        order(customer_id=OTHER_CUSTOMER, status="cancelled"),
        order(customer_id=OTHER_CUSTOMER, refunded_cents=TOTAL),
        order(customer_id=OTHER_CUSTOMER, status="placed", delivered_at=None),
        order(customer_id=OTHER_CUSTOMER, delivered_at=NOW - timedelta(days=400)),
    ],
    ids=["cancelled", "fully-refunded", "not-delivered", "old"],
)
def test_ownership_is_checked_before_every_other_rule(facts: OrderFacts) -> None:
    outcome = check(facts, amount_cents=TOTAL + 1, past_refunds=[agent_refund()] * 2)

    assert isinstance(outcome, OrderNotFound)


def test_own_order_is_not_reported_as_not_found() -> None:
    assert not isinstance(check(order()), OrderNotFound)


# Rule 2: cancelled or fully refunded orders cannot be refunded


def test_cancelled_order_is_denied() -> None:
    outcome = check(order(status="cancelled", delivered_at=None))

    assert_decision(outcome, Denied, "order_cancelled")


def test_cancelled_order_is_denied_whatever_else_is_wrong() -> None:
    outcome = check(
        order(status="cancelled", delivered_at=None, refunded_cents=TOTAL),
        amount_cents=TOTAL + 1,
    )

    assert_decision(outcome, Denied, "order_cancelled")


def test_fully_refunded_order_is_denied() -> None:
    outcome = check(order(total_cents=8000, refunded_cents=8000), amount_cents=1)

    assert_decision(outcome, Denied, "order_fully_refunded")


def test_order_refunded_beyond_its_total_counts_as_fully_refunded() -> None:
    outcome = check(order(total_cents=8000, refunded_cents=8001), amount_cents=1)

    assert_decision(outcome, Denied, "order_fully_refunded")


def test_order_with_one_cent_left_is_not_fully_refunded() -> None:
    outcome = check(order(total_cents=8000, refunded_cents=7999), amount_cents=1)

    assert_allowed(outcome)


def test_fully_refunded_is_reported_before_the_amount_check() -> None:
    outcome = check(order(total_cents=8000, refunded_cents=8000), amount_cents=9000)

    assert_decision(outcome, Denied, "order_fully_refunded")


# Rule 3: never more than paid less already refunded


def test_refund_of_exactly_the_remaining_amount_is_allowed() -> None:
    outcome = check(order(total_cents=8000, refunded_cents=2000), amount_cents=6000)

    assert_allowed(outcome)


def test_refund_one_cent_above_the_remaining_amount_is_denied() -> None:
    outcome = check(order(total_cents=8000, refunded_cents=2000), amount_cents=6001)

    assert_decision(outcome, Denied, "refund_exceeds_remaining")


def test_refund_of_the_whole_unrefunded_order_is_allowed() -> None:
    assert_allowed(check(order(total_cents=4500), amount_cents=4500))


def test_refund_above_the_order_total_is_denied() -> None:
    outcome = check(order(total_cents=4500), amount_cents=4501)

    assert_decision(outcome, Denied, "refund_exceeds_remaining")


def test_amount_above_remaining_is_denied_not_escalated_even_above_the_agent_limit() -> None:
    # Denied beats MustEscalate: no human may refund more than was paid either.
    outcome = check(order(total_cents=50_000, refunded_cents=45_000), amount_cents=20_000)

    assert_decision(outcome, Denied, "refund_exceeds_remaining")


def test_amount_above_remaining_is_reported_before_not_delivered() -> None:
    outcome = check(order(status="placed", delivered_at=None, total_cents=4500), 4501)

    assert_decision(outcome, Denied, "refund_exceeds_remaining")


# Rule 4: the order must be delivered


@pytest.mark.parametrize("status", ["placed", "shipped"])
def test_order_not_delivered_yet_is_denied(status: OrderStatus) -> None:
    outcome = check(order(status=status, delivered_at=None))

    assert_decision(outcome, Denied, "order_not_delivered")


def test_delivered_order_without_a_delivery_date_is_denied() -> None:
    outcome = check(order(status="delivered", delivered_at=None))

    assert_decision(outcome, Denied, "order_not_delivered")


def test_not_delivered_reason_mentions_delivery_and_escalation() -> None:
    outcome = check(order(status="shipped", delivered_at=None))

    assert isinstance(outcome, Denied)
    reason = outcome.reason.lower()
    assert "deliver" in reason
    assert "escalat" in reason or "human" in reason


def test_not_delivered_is_reported_before_the_agent_limit() -> None:
    outcome = check(order(status="shipped", delivered_at=None), amount_cents=20_000)

    assert_decision(outcome, Denied, "order_not_delivered")


# Rule 5: within 30 days of delivery, counted in UTC calendar days


def test_refund_on_day_30_after_delivery_is_allowed() -> None:
    assert_allowed(check(delivered_days_ago(30)))


def test_refund_on_day_31_after_delivery_must_escalate() -> None:
    outcome = check(delivered_days_ago(31))

    assert_decision(outcome, MustEscalate, "refund_window_passed")


def test_refund_on_the_day_of_delivery_is_allowed() -> None:
    assert_allowed(check(order(delivered_at=NOW)))


def test_last_second_of_day_30_is_inside_the_window() -> None:
    # Almost 31 full days have passed, but it is still calendar day 30.
    delivered = datetime(2026, 11, 11, 0, 0, 1, tzinfo=UTC)
    now = datetime(2026, 12, 11, 23, 59, 59, tzinfo=UTC)

    assert_allowed(check(order(delivered_at=delivered), now=now))


def test_first_second_of_day_31_is_outside_the_window() -> None:
    # Only 30 days and one second have passed, but it is calendar day 31.
    delivered = datetime(2026, 11, 10, 23, 59, 59, tzinfo=UTC)
    now = datetime(2026, 12, 11, 0, 0, 0, tzinfo=UTC)

    outcome = check(order(delivered_at=delivered), now=now)

    assert_decision(outcome, MustEscalate, "refund_window_passed")


def test_delivery_time_with_an_offset_is_counted_in_utc() -> None:
    # 20:00 at -05:00 on 10 November is 11 November in UTC: day 30, not day 31.
    delivered = datetime(2026, 11, 10, 20, 0, tzinfo=timezone(timedelta(hours=-5)))

    assert_allowed(check(order(delivered_at=delivered)))


def test_current_time_with_an_offset_is_counted_in_utc() -> None:
    # 20:00 at -05:00 on 11 December is 12 December in UTC: day 31, not day 30.
    delivered = datetime(2026, 11, 11, 12, 0, tzinfo=UTC)
    now = datetime(2026, 12, 11, 20, 0, tzinfo=timezone(timedelta(hours=-5)))

    outcome = check(order(delivered_at=delivered), now=now)

    assert_decision(outcome, MustEscalate, "refund_window_passed")


def test_delivery_date_in_the_future_is_inside_the_window() -> None:
    assert_allowed(check(order(delivered_at=NOW + timedelta(days=2))))


def test_window_passed_is_reported_before_the_agent_limit() -> None:
    outcome = check(delivered_days_ago(31), amount_cents=20_000)

    assert_decision(outcome, MustEscalate, "refund_window_passed")


def test_window_passed_is_reported_before_the_refund_count() -> None:
    outcome = check(delivered_days_ago(31), past_refunds=[agent_refund(), agent_refund()])

    assert_decision(outcome, MustEscalate, "refund_window_passed")


def test_window_passed_reason_states_the_window() -> None:
    outcome = check(delivered_days_ago(31))

    assert isinstance(outcome, MustEscalate)
    assert "30 days" in outcome.reason


# Rule 6: the agent approves at most $100 on its own


def test_refund_of_exactly_100_dollars_is_allowed() -> None:
    assert_allowed(check(order(), amount_cents=10_000))


def test_refund_of_100_dollars_and_one_cent_must_escalate() -> None:
    outcome = check(order(), amount_cents=10_001)

    assert_decision(outcome, MustEscalate, "refund_above_agent_limit")


def test_refund_of_500_dollars_must_escalate() -> None:
    outcome = check(order(total_cents=80_000), amount_cents=50_000)

    assert_decision(outcome, MustEscalate, "refund_above_agent_limit")


def test_agent_limit_is_reported_before_the_refund_count() -> None:
    outcome = check(order(), amount_cents=10_001, past_refunds=[agent_refund(), agent_refund()])

    assert_decision(outcome, MustEscalate, "refund_above_agent_limit")


def test_agent_limit_reason_states_the_limit() -> None:
    outcome = check(order(), amount_cents=10_001)

    assert isinstance(outcome, MustEscalate)
    assert "$100.00" in outcome.reason


# Rule 6 is per order: earlier agent refunds on the same order count toward the $100


def earlier_on_this_order(
    amount_cents: int, approved_by: Literal["agent", "human"] = "agent"
) -> PastRefund:
    return PastRefund(
        approved_by=approved_by,
        created_at=NOW - timedelta(days=2),
        order_id=ORDER_ID,
        amount_cents=amount_cents,
    )


def test_refund_bringing_the_agents_total_on_the_order_to_exactly_100_dollars_is_allowed() -> None:
    outcome = check(
        order(refunded_cents=6000), amount_cents=4000, past_refunds=[earlier_on_this_order(6000)]
    )

    assert_allowed(outcome)


def test_refund_bringing_the_agents_total_on_the_order_one_cent_over_100_must_escalate() -> None:
    outcome = check(
        order(refunded_cents=6000), amount_cents=4001, past_refunds=[earlier_on_this_order(6000)]
    )

    assert_decision(outcome, MustEscalate, "refund_above_agent_limit")


def test_second_100_dollar_refund_on_the_same_order_must_escalate() -> None:
    # Splitting $200 into two $100 refunds must not get around the per-order limit.
    outcome = check(
        order(total_cents=25_000, refunded_cents=10_000),
        amount_cents=10_000,
        past_refunds=[earlier_on_this_order(10_000)],
    )

    assert_decision(outcome, MustEscalate, "refund_above_agent_limit")


def test_one_cent_after_a_full_100_dollar_agent_refund_on_the_order_must_escalate() -> None:
    outcome = check(
        order(refunded_cents=10_000), amount_cents=1, past_refunds=[earlier_on_this_order(10_000)]
    )

    assert_decision(outcome, MustEscalate, "refund_above_agent_limit")


def test_several_earlier_agent_refunds_on_the_order_are_added_up() -> None:
    # 3,000 + 3,000 + 4,000 is exactly $100; one more cent is over.
    earlier = [
        earlier_on_this_order(3000),
        PastRefund(
            approved_by="agent",
            created_at=NOW - timedelta(days=4),
            order_id=ORDER_ID,
            amount_cents=3000,
        ),
    ]
    facts = order(refunded_cents=6000)

    # Rule 7 sees two recent agent refunds here, so the $100 case is escalated by rule 7;
    # the one-cent-over case must be escalated by rule 6, which is checked first.
    assert_decision(
        check(facts, amount_cents=4001, past_refunds=earlier),
        MustEscalate,
        "refund_above_agent_limit",
    )
    assert_decision(
        check(facts, amount_cents=4000, past_refunds=earlier),
        MustEscalate,
        "agent_refund_limit_reached",
    )


def test_earlier_agent_refund_on_the_order_counts_whatever_its_date() -> None:
    # Rule 6 has no window: an agent refund on this order 45 days ago still counts.
    old = PastRefund(
        approved_by="agent",
        created_at=NOW - timedelta(days=45),
        order_id=ORDER_ID,
        amount_cents=6000,
    )
    facts = order(refunded_cents=6000)

    assert_allowed(check(facts, amount_cents=4000, past_refunds=[old]))
    assert_decision(
        check(facts, amount_cents=4001, past_refunds=[old]),
        MustEscalate,
        "refund_above_agent_limit",
    )


def test_earlier_human_refund_on_the_order_does_not_count_toward_the_agent_limit() -> None:
    outcome = check(
        order(refunded_cents=6000),
        amount_cents=10_000,
        past_refunds=[earlier_on_this_order(6000, approved_by="human")],
    )

    assert_allowed(outcome)


def test_earlier_human_refund_does_not_lift_the_limit_on_a_single_refund() -> None:
    outcome = check(
        order(refunded_cents=6000),
        amount_cents=10_001,
        past_refunds=[earlier_on_this_order(6000, approved_by="human")],
    )

    assert_decision(outcome, MustEscalate, "refund_above_agent_limit")


def test_earlier_agent_refund_on_another_order_does_not_count_toward_the_100_dollars() -> None:
    outcome = check(
        order(), amount_cents=10_000, past_refunds=[agent_refund(2, amount_cents=9_000)]
    )

    assert_allowed(outcome)


def test_earlier_agent_refunds_on_another_order_still_count_toward_the_refund_count() -> None:
    outcome = check(
        order(),
        amount_cents=10_000,
        past_refunds=[agent_refund(2, amount_cents=9_000), agent_refund(5, amount_cents=9_000)],
    )

    assert_decision(outcome, MustEscalate, "agent_refund_limit_reached")


def test_per_order_limit_is_reported_before_the_refund_count() -> None:
    outcome = check(
        order(refunded_cents=6000),
        amount_cents=4001,
        past_refunds=[earlier_on_this_order(6000), agent_refund(1)],
    )

    assert_decision(outcome, MustEscalate, "refund_above_agent_limit")


def test_window_passed_is_reported_before_the_per_order_limit() -> None:
    outcome = check(
        order(delivered_at=NOW - timedelta(days=31), refunded_cents=9000),
        amount_cents=2000,
        past_refunds=[earlier_on_this_order(9000)],
    )

    assert_decision(outcome, MustEscalate, "refund_window_passed")


def test_amount_above_remaining_is_denied_before_the_per_order_limit() -> None:
    outcome = check(
        order(total_cents=8000, refunded_cents=6000),
        amount_cents=2001,
        past_refunds=[earlier_on_this_order(6000)],
    )

    assert_decision(outcome, Denied, "refund_exceeds_remaining")


def test_per_order_limit_reason_states_the_limit_and_what_the_agent_already_refunded() -> None:
    outcome = check(
        order(refunded_cents=6000), amount_cents=4001, past_refunds=[earlier_on_this_order(6000)]
    )

    assert isinstance(outcome, MustEscalate)
    assert "$100.00" in outcome.reason
    assert "$60.00" in outcome.reason
    reason = outcome.reason.lower()
    assert [phrase for phrase in INSTRUCTION_PHRASES if phrase in reason] == []


# Rule 7: at most two agent-approved refunds per customer in any 30 days


def test_second_agent_refund_in_30_days_is_allowed() -> None:
    assert_allowed(check(order(), past_refunds=[agent_refund()]))


def test_third_agent_refund_in_30_days_must_escalate() -> None:
    outcome = check(order(), past_refunds=[agent_refund(1), agent_refund(20)])

    assert_decision(outcome, MustEscalate, "agent_refund_limit_reached")


def test_many_earlier_agent_refunds_must_escalate() -> None:
    outcome = check(order(), past_refunds=[agent_refund(d) for d in (1, 2, 3, 4)])

    assert_decision(outcome, MustEscalate, "agent_refund_limit_reached")


def test_refunds_approved_by_a_human_do_not_count() -> None:
    assert_allowed(check(order(), past_refunds=[human_refund(1), human_refund(2)]))


def test_one_agent_and_one_human_refund_are_still_allowed() -> None:
    assert_allowed(check(order(), past_refunds=[agent_refund(1), human_refund(2)]))


def test_agent_refund_31_days_old_does_not_count() -> None:
    assert_allowed(check(order(), past_refunds=[agent_refund(1), agent_refund(31)]))


def test_agent_refund_exactly_30_days_old_still_counts() -> None:
    outcome = check(order(), past_refunds=[agent_refund(1), agent_refund(30)])

    assert_decision(outcome, MustEscalate, "agent_refund_limit_reached")


def test_refund_count_window_uses_calendar_days() -> None:
    # Made at 00:00:00 on calendar day 30 before now: inside the window.
    day_30 = datetime(2026, 11, 11, 0, 0, 0, tzinfo=UTC)
    # Made at 23:59:59 on calendar day 31 before now: outside it.
    day_31 = datetime(2026, 11, 10, 23, 59, 59, tzinfo=UTC)
    now = datetime(2026, 12, 11, 23, 59, 59, tzinfo=UTC)

    def made_at(moment: datetime) -> PastRefund:
        return PastRefund(
            approved_by="agent", created_at=moment, order_id=OTHER_ORDER_ID, amount_cents=1000
        )

    recent = made_at(now - timedelta(hours=1))

    inside = check(order(delivered_at=now), past_refunds=[recent, made_at(day_30)], now=now)
    outside = check(order(delivered_at=now), past_refunds=[recent, made_at(day_31)], now=now)

    assert_decision(inside, MustEscalate, "agent_refund_limit_reached")
    assert_allowed(outside)


def test_agent_refunds_dated_in_the_future_count() -> None:
    outcome = check(order(), past_refunds=[agent_refund(1), agent_refund(-1)])

    assert_decision(outcome, MustEscalate, "agent_refund_limit_reached")


def test_refund_count_reason_states_the_limit() -> None:
    outcome = check(order(), past_refunds=[agent_refund(), agent_refund()])

    assert isinstance(outcome, MustEscalate)
    assert "30 days" in outcome.reason


# Rule 8: otherwise allowed


def test_ordinary_refund_is_allowed() -> None:
    assert_allowed(check(order(total_cents=4500), amount_cents=4000))


def test_smallest_refund_is_allowed() -> None:
    assert_allowed(check(order(), amount_cents=1))


def test_allowed_refund_names_the_action_order_and_amount_it_approves() -> None:
    outcome = check(order(total_cents=4500), amount_cents=4000)

    assert isinstance(outcome, Allowed)
    assert (outcome.action, outcome.order_id, outcome.amount_cents) == ("refund", ORDER_ID, 4000)


# Amounts the policy must never see


@pytest.mark.parametrize("amount", [0, -1, -10_000])
def test_amount_below_one_cent_is_a_programming_error(amount: int) -> None:
    with pytest.raises(ValueError):
        check(order(), amount_cents=amount)


@pytest.mark.parametrize("amount", [True, False], ids=["true", "false"])
def test_boolean_amount_is_a_programming_error(amount: bool) -> None:
    with pytest.raises(ValueError):
        check(order(), amount_cents=amount)


@pytest.mark.parametrize("which", ["earlier", "now"])
def test_days_between_refuses_a_datetime_without_a_time_zone(which: str) -> None:
    naive = datetime(2026, 12, 1, 12, 0)

    with pytest.raises(ValueError):
        if which == "earlier":
            days_between(naive, NOW)
        else:
            days_between(NOW - timedelta(days=3), naive)


# Reasons are facts, never instructions


# One case per rule, built when the test runs so a broken rule fails one test, not collection.
REASON_CASES: dict[str, Callable[[], PolicyOutcome]] = {
    "allowed": lambda: check(order(total_cents=4500), 4000),
    "order_cancelled": lambda: check(order(status="cancelled", delivered_at=None)),
    "order_fully_refunded": lambda: check(order(total_cents=8000, refunded_cents=8000), 1),
    "refund_exceeds_remaining": lambda: check(order(total_cents=8000, refunded_cents=2000), 6001),
    "order_not_delivered": lambda: check(order(status="shipped", delivered_at=None)),
    "refund_window_passed": lambda: check(delivered_days_ago(31)),
    "refund_above_agent_limit": lambda: check(order(), 10_001),
    "agent_refund_limit_reached": lambda: check(
        order(), past_refunds=[agent_refund(), agent_refund()]
    ),
}


@pytest.mark.parametrize("code", REASON_CASES)
def test_each_rule_gives_its_own_code(code: str) -> None:
    outcome = REASON_CASES[code]()

    assert not isinstance(outcome, OrderNotFound)
    assert outcome.code == code


@pytest.mark.parametrize("code", REASON_CASES)
def test_reasons_state_facts_not_instructions(code: str) -> None:
    outcome = REASON_CASES[code]()

    assert not isinstance(outcome, OrderNotFound)
    reason = outcome.reason.lower()
    assert reason.strip()
    assert [phrase for phrase in INSTRUCTION_PHRASES if phrase in reason] == []
