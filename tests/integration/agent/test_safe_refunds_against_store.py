"""Safe refunds from the agent's side, against the real store and both databases (feature 24).

The agent's requests go through a transport that hands them to the store's real routes, and
can do two things a network or another conversation would: lose the answer to a refund the
store has already committed, and let other refunds reach the store between the policy's read
and the agent's own request. What counts is checked in the store's tables and its tickets.
"""

import json
import uuid
from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from agent.llm import ModelResponse
from agent.loop import (
    HANDED_OFF_MESSAGE,
    POLICY_HANDOFF_MESSAGE,
    ReplyEvent,
    ToolResultEvent,
    TurnEvent,
)
from agent.refund_guard import UNCONFIRMED_MESSAGE
from agent.service import AgentService
from agent.tools import run_tool
from tests.agent_fakes import (
    LostAnswers,
    RecordingSleep,
    ScriptedModel,
    StepClock,
    sent_key,
    store_client,
    summary_reply,
    text_reply,
    tool_context,
    tool_request,
)
from tests.integration.factories import BASE_TIME, FixtureBuilder, count_rows, load

ORDER = 1001  # customer 1's $250.00 order, delivered 5 days before BASE_TIME
SMALL_ORDER = 1002  # customer 1's $45.00 order
OTHER_ORDERS = (1003, 1004)  # two more $45.00 orders of customer 1
LIMITS = {"max_cents_per_order": 10_000, "max_refunds_in_window": 2, "window_days": 30}


@pytest.fixture
def store(client: TestClient) -> TestClient:
    fixture = (
        FixtureBuilder()
        .customer(1)
        .order(ORDER, 1, total_cents=25_000, placed_days_ago=8)
        .order(SMALL_ORDER, 1, total_cents=4500, placed_days_ago=8)
    )
    for order_id in OTHER_ORDERS:
        fixture.order(order_id, 1, total_cents=4500, placed_days_ago=8)
    load(client, fixture.build())
    return client


def forward_to(store: TestClient) -> Callable[[httpx2.Request], httpx2.Response]:
    """Hands the agent's request to the store's own client, which adds the service token."""

    def forward(request: httpx2.Request) -> httpx2.Response:
        answer = store.request(
            request.method,
            request.url.raw_path.decode(),
            content=request.content,
            headers={"content-type": "application/json"},
        )
        return httpx2.Response(
            answer.status_code,
            content=answer.content,
            headers={"content-type": "application/json"},
        )

    return forward


def create_refund(
    transport: httpx2.BaseTransport, order_id: int, amount_cents: int
) -> dict[str, Any]:
    """One execution of the tool for customer 1; what the model is sent back."""
    arguments = {"order_id": order_id, "amount_cents": amount_cents, "reason": "Arrived broken"}
    context = tool_context(1, transport, now=BASE_TIME)
    result: dict[str, Any] = json.loads(
        run_tool("create_refund", json.dumps(arguments), context).to_output()
    )
    return result


def refunds_of(store: TestClient, customer_id: int = 1) -> list[dict[str, Any]]:
    refunds: list[dict[str, Any]] = store.get(f"/customers/{customer_id}/refunds").json()
    return refunds


# The refund commits and the answer is lost


@pytest.mark.parametrize("error", [httpx2.ReadTimeout, httpx2.ReadError])
def test_a_refund_whose_answer_was_lost_succeeds_on_the_retry_and_is_one_row(
    store: TestClient, migrated_engine: Engine, error: type[httpx2.TransportError]
) -> None:
    lost = LostAnswers(forward_to(store), error)

    result = create_refund(lost, ORDER, 10_000)

    assert (result["ok"], result.get("decision")) == (True, "Allowed"), result
    assert lost.committed == [201, 201]
    assert count_rows(migrated_engine, "refunds") == 1
    [refund] = refunds_of(store)
    assert (result["data"]["id"], refund["amount_cents"]) == (refund["id"], 10_000)


def test_a_full_refund_whose_answer_was_lost_is_not_called_already_refunded(
    store: TestClient, migrated_engine: Engine
) -> None:
    lost = LostAnswers(forward_to(store), httpx2.ReadTimeout)

    result = create_refund(lost, SMALL_ORDER, 4500)

    assert (result["ok"], result.get("decision")) == (True, "Allowed"), result
    assert count_rows(migrated_engine, "refunds") == 1


def test_a_refund_whose_answer_is_lost_twice_is_unknown_and_one_row(
    store: TestClient, migrated_engine: Engine
) -> None:
    lost = LostAnswers(forward_to(store), httpx2.ReadTimeout, httpx2.ReadTimeout)

    result = create_refund(lost, ORDER, 4000)

    assert result["error"] == "store_unavailable"
    assert result["policy_allowed_cents"] == 4000
    assert "decision" not in result
    first, second = (sent_key(body) for body in lost.refund_posts)
    assert first == second
    assert count_rows(migrated_engine, "refunds") == 1


def test_two_executions_of_the_same_refund_make_two_rows(
    store: TestClient, migrated_engine: Engine
) -> None:
    # Two tool calls are two requests with two keys, so within the limits both are made:
    # the limit the spec leaves in place.
    transport = LostAnswers(forward_to(store))

    results = [create_refund(transport, ORDER, 2000) for _ in range(2)]

    assert [result["ok"] for result in results] == [True, True]
    first, second = (sent_key(body) for body in transport.refund_posts)
    assert first != second
    assert count_rows(migrated_engine, "refunds") == 2


# Another conversation's refunds reach the store between the policy's read and the request


class Overtaken(httpx2.BaseTransport):
    """Makes `others`, as (order, cents) agent refunds, just before the agent's first refund
    request reaches the store: too late for the policy's read to have seen them."""

    def __init__(self, store: TestClient, others: list[tuple[int, int]]) -> None:
        self._store = store
        self._others = others
        # What the store answered the others, checked by the test: an assertion here would
        # be caught by the tool it runs in.
        self.answers: list[int] = []
        self._forward = forward_to(store)

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST" and request.url.path.endswith("/refunds"):
            while self._others:
                self._refund(*self._others.pop(0))
        return self._forward(request)

    def _refund(self, order_id: int, amount_cents: int) -> None:
        body = {
            "amount_cents": amount_cents,
            "reason": "Asked for in another conversation",
            "approved_by": "agent",
            "agent_limits": LIMITS,
            "idempotency_key": uuid.uuid4().hex,
        }
        response = self._store.post(f"/orders/{order_id}/refunds", json=body)
        self.answers.append(response.status_code)


def turn(
    transport: httpx2.BaseTransport, sessions: sessionmaker[Session], *steps: ModelResponse
) -> tuple[AgentService, int, list[TurnEvent]]:
    """One message from customer 1 through the real agent service and its database."""
    service = AgentService(
        sessions=sessions,
        model=ScriptedModel(steps),
        store=store_client(transport),
        sleep=RecordingSleep(),
        clock=StepClock(),
        today=lambda: BASE_TIME.date(),
        now=lambda: BASE_TIME,
    )
    conversation_id = service.start_conversation(1).id
    events = list(
        service.send_message(conversation_id, f"Please refund $60 on order {ORDER}.", customer_id=1)
    )
    return service, conversation_id, events


@pytest.mark.parametrize(
    ("others", "code"),
    [
        ([(ORDER, 6000)], "refund_above_agent_limit"),
        ([(order_id, 1000) for order_id in OTHER_ORDERS], "agent_refund_limit_reached"),
    ],
    ids=["per-order", "per-customer"],
)
def test_a_limit_reached_after_the_policys_read_opens_a_real_ticket_and_refunds_nothing(
    store: TestClient,
    agent_sessions: sessionmaker[Session],
    others: list[tuple[int, int]],
    code: str,
) -> None:
    made_elsewhere = sorted(others)
    transport = Overtaken(store, list(others))

    service, conversation_id, events = turn(
        transport,
        agent_sessions,
        tool_request(
            ("create_refund", {"order_id": ORDER, "amount_cents": 6000, "reason": "Broken"})
        ),
        summary_reply(
            customer_goal=f"Get $60.00 back on order {ORDER}.",
            next_step=f"Review the refund request for order {ORDER}.",
        ),
    )

    assert transport.answers == [201] * len(others)
    assert [(e.name, e.error) for e in events if isinstance(e, ToolResultEvent)] == [
        ("create_refund", code)
    ]
    assert events[-1] == ReplyEvent(POLICY_HANDOFF_MESSAGE, "answered")
    assert sorted((r["order_id"], r["amount_cents"]) for r in refunds_of(store)) == made_elsewhere
    [summary] = store.get("/tickets").json()
    ticket = store.get(f"/tickets/{summary['id']}").json()
    assert (ticket["customer_id"], ticket["order_id"], ticket["status"]) == (1, ORDER, "open")
    assert ticket["reason"] == "policy_requires_escalation"
    [attempt] = ticket["handoff"]["tried"]
    assert (attempt["decision"], attempt["decision_reason"]) == ("MustEscalate", code)
    assert "6000 cents" in attempt["action"]
    assert service.transcript(conversation_id, customer_id=1).status == "escalated"


# Both answers are lost: the refund is in the store, and nobody may say it is not


TRY_REFUND = ("create_refund", {"order_id": ORDER, "amount_cents": 6000, "reason": "Broken"})


def test_a_customer_is_not_told_that_a_refund_with_no_answer_was_not_made(
    store: TestClient, agent_sessions: sessionmaker[Session]
) -> None:
    transport = LostAnswers(forward_to(store), httpx2.ReadTimeout, httpx2.ReadTimeout)

    _, _, events = turn(
        transport,
        agent_sessions,
        tool_request(TRY_REFUND),
        text_reply("The refund was not made. Please try again later."),
    )

    assert events[-1] == ReplyEvent(UNCONFIRMED_MESSAGE, "answered")
    assert [refund["amount_cents"] for refund in refunds_of(store)] == [6000]


def test_the_ticket_after_two_refunds_with_no_answer_says_to_check_the_refunds_first(
    store: TestClient, agent_sessions: sessionmaker[Session]
) -> None:
    # Only refund answers are lost, so the ticket itself reaches the store. The second call
    # refunds $40.00 more, which the order's $100 limit still allows.
    second = ("create_refund", {"order_id": ORDER, "amount_cents": 4000, "reason": "Broken"})
    transport = LostAnswers(forward_to(store), *[httpx2.ReadTimeout] * 4)

    _, _, events = turn(
        transport,
        agent_sessions,
        tool_request(TRY_REFUND, call_ids=["c1"]),
        tool_request(second, call_ids=["c2"]),
        summary_reply(
            customer_goal=f"Get a refund on order {ORDER}.",
            next_step=f"Check the refunds on order {ORDER}.",
        ),
    )

    assert events[-1] == ReplyEvent(HANDED_OFF_MESSAGE, "tool_failures")
    [summary] = store.get("/tickets").json()
    ticket = store.get(f"/tickets/{summary['id']}").json()
    unknown = (
        "outcome unknown: store_unavailable. It may have gone through: check the order's "
        "refunds before making another."
    )
    assert [attempt["result"] for attempt in ticket["handoff"]["tried"]] == [unknown, unknown]
    assert "not done" not in json.dumps(ticket["handoff"]) + ticket["summary"]
    assert len(refunds_of(store)) == 2
