"""The store and the agent's policy give the same answer to the same refund (feature 24).

Both check the agent's two limits: the policy from what it read earlier, the store under its
locks. Each case puts the same earlier refunds in the store and in front of the policy, at
the same moment, and expects one code from both. The expected code is written out as well,
so the two cannot be wrong together.

Only this test imports both sides; the backend itself never imports from the agent.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from agent.policy import limits
from agent.policy.decisions import OrderNotFound
from agent.policy.facts import Approver, OrderFacts, PastRefund
from agent.policy.refunds import check_refund
from tests.integration.factories import FixtureBuilder, agent_refund_body, load
from tests.integration.refund_races import insert_refund

CUSTOMER = 1
ORDER = 1001
OTHER_ORDER = 1002
ORDER_TOTAL = 50000
ALLOWED = "allowed"
ABOVE_LIMIT = "refund_above_agent_limit"
LIMIT_REACHED = "agent_refund_limit_reached"

NOW = datetime(2026, 6, 15, 14, 45, tzinfo=UTC)
# 30 calendar days before NOW's date, so refunds on this day are still inside the window.
DAY_30 = datetime(2026, 5, 16, tzinfo=UTC)
JUST_BEFORE_DAY_30 = DAY_30 - timedelta(microseconds=1)
INDIA = timezone(timedelta(hours=5, minutes=30))
WEST = timezone(timedelta(hours=-8))


def earlier(
    created_at: datetime,
    *,
    amount_cents: int = 1000,
    order_id: int = OTHER_ORDER,
    approved_by: Approver = "agent",
) -> PastRefund:
    return PastRefund(
        order_id=order_id,
        amount_cents=amount_cents,
        approved_by=approved_by,
        created_at=created_at,
    )


@dataclass(frozen=True)
class Case:
    name: str
    expected: str
    past: tuple[PastRefund, ...] = ()
    amount_cents: int = 1000
    now: datetime = NOW


RECENT = earlier(NOW - timedelta(days=1))

CASES = [
    # The window of 30 calendar days in UTC
    Case("first-instant-of-day-30-counts", LIMIT_REACHED, (RECENT, earlier(DAY_30))),
    Case("last-microsecond-of-day-31-is-out", ALLOWED, (RECENT, earlier(JUST_BEFORE_DAY_30))),
    Case(
        "day-30-counts-until-the-day-ends",
        LIMIT_REACHED,
        (RECENT, earlier(DAY_30)),
        now=datetime(2026, 6, 15, 23, 59, 59, 999999, tzinfo=UTC),
    ),
    Case(
        "day-30-is-out-once-the-next-day-starts",
        ALLOWED,
        (RECENT, earlier(DAY_30 + timedelta(hours=23))),
        now=datetime(2026, 6, 16, tzinfo=UTC),
    ),
    Case(
        "date-with-an-offset-is-judged-in-utc-and-counts",
        LIMIT_REACHED,
        # 15 May in the west, already 16 May in UTC.
        (RECENT, earlier(datetime(2026, 5, 15, 16, 0, tzinfo=WEST))),
    ),
    Case(
        "date-with-an-offset-is-judged-in-utc-and-is-out",
        ALLOWED,
        # 16 May in India, still 15 May in UTC.
        (RECENT, earlier(datetime(2026, 5, 16, 5, 29, tzinfo=INDIA))),
    ),
    Case(
        "a-clock-with-an-offset-is-read-in-utc",
        LIMIT_REACHED,
        (RECENT, earlier(DAY_30)),
        # 16 June in India, still 15 June in UTC.
        now=datetime(2026, 6, 16, 2, 0, tzinfo=INDIA),
    ),
    Case("a-future-refund-counts", LIMIT_REACHED, (RECENT, earlier(NOW + timedelta(days=1)))),
    Case(
        "a-refund-far-in-the-future-counts",
        LIMIT_REACHED,
        (RECENT, earlier(NOW + timedelta(days=400))),
    ),
    Case("one-recent-refund-leaves-room", ALLOWED, (RECENT,)),
    Case(
        "human-refunds-do-not-count",
        ALLOWED,
        (RECENT, *[earlier(NOW, approved_by="human")] * 3),
    ),
    # The limit per order
    Case("exactly-100-dollars", ALLOWED, amount_cents=10000),
    Case("one-cent-over-100-dollars", ABOVE_LIMIT, amount_cents=10001),
    Case(
        "earlier-refund-on-the-order-up-to-100-dollars",
        ALLOWED,
        (earlier(NOW, order_id=ORDER, amount_cents=6000),),
        amount_cents=4000,
    ),
    Case(
        "earlier-refund-on-the-order-one-cent-over",
        ABOVE_LIMIT,
        (earlier(NOW, order_id=ORDER, amount_cents=6000),),
        amount_cents=4001,
    ),
    Case(
        "old-refund-on-the-order-still-counts",
        ABOVE_LIMIT,
        (earlier(NOW - timedelta(days=90), order_id=ORDER, amount_cents=6000),),
        amount_cents=4001,
    ),
    Case(
        "future-refund-on-the-order-counts",
        ABOVE_LIMIT,
        (earlier(NOW + timedelta(days=2), order_id=ORDER, amount_cents=6000),),
        amount_cents=4001,
    ),
    Case(
        "refund-on-another-order-does-not-count-for-this-one",
        ALLOWED,
        (earlier(NOW, amount_cents=10000),),
        amount_cents=10000,
    ),
    Case(
        "human-refund-on-the-order-does-not-count",
        ALLOWED,
        (earlier(NOW, order_id=ORDER, amount_cents=20000, approved_by="human"),),
        amount_cents=10000,
    ),
    # Both at once
    Case("both-limits-broken", ABOVE_LIMIT, (RECENT, RECENT), amount_cents=10001),
]


def policy_code(case: Case) -> str:
    refunded = sum(r.amount_cents for r in case.past if r.order_id == ORDER)
    outcome = check_refund(
        customer_id=CUSTOMER,
        order=OrderFacts(
            order_id=ORDER,
            customer_id=CUSTOMER,
            status="delivered",
            delivered_at=case.now - timedelta(days=5),
            total_cents=ORDER_TOTAL,
            refunded_cents=refunded,
        ),
        amount_cents=case.amount_cents,
        past_refunds=case.past,
        now=case.now,
    )
    assert not isinstance(outcome, OrderNotFound)
    return outcome.code


def store_code(
    client: TestClient, engine: Engine, monkeypatch: pytest.MonkeyPatch, case: Case
) -> str:
    load(
        client,
        FixtureBuilder()
        .customer(CUSTOMER)
        .order(ORDER, CUSTOMER, total_cents=ORDER_TOTAL)
        .order(OTHER_ORDER, CUSTOMER, total_cents=ORDER_TOTAL)
        .build(),
    )
    for refund in case.past:
        insert_refund(
            engine,
            refund.order_id,
            refund.amount_cents,
            refund.created_at,
            approved_by=refund.approved_by,
        )
    monkeypatch.setattr("backend.services.refunds.store_now", lambda session: case.now)
    body = agent_refund_body(
        case.amount_cents,
        limits={
            "max_cents_per_order": limits.AGENT_REFUND_LIMIT_CENTS,
            "max_refunds_in_window": limits.MAX_AGENT_REFUNDS_IN_WINDOW,
            "window_days": limits.AGENT_REFUNDS_WINDOW_DAYS,
        },
    )
    response = client.post(f"/orders/{ORDER}/refunds", json=body)
    if response.status_code == 201:
        return ALLOWED
    assert response.status_code == 409, response.text
    code: str = response.json()["code"]
    return code


@pytest.mark.parametrize("case", CASES, ids=[case.name for case in CASES])
def test_store_and_policy_give_the_same_answer(
    client: TestClient, migrated_engine: Engine, monkeypatch: pytest.MonkeyPatch, case: Case
) -> None:
    answers = {
        "policy": policy_code(case),
        "store": store_code(client, migrated_engine, monkeypatch, case),
    }

    assert answers == {"policy": case.expected, "store": case.expected}
