"""The handoff against the real store API and database (AC1, AC2, AC4 to AC8).

A scripted model drives the real agent service; the store's TestClient serves the tools
and the tickets through its real routes and Postgres, and the agent's ticket rows live in
the real agent database. So "the ticket has the summary", "no refund row was written" and
"the human reply shows in the transcript" are checked where they are stored.
"""

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from agent.llm import ModelResponse
from agent.loop import ToolResultEvent, TurnEvent
from agent.schemas import TranscriptOut
from agent.service import AgentService
from agent.tools.store_client import StoreClient
from tests.agent_fakes import (
    CUSTOMER_MARKER,
    RecordingSleep,
    ScriptedModel,
    StepClock,
    permanent,
    summary_reply,
    text_reply,
    tool_request,
)
from tests.integration.factories import (
    BASE_TIME,
    FixtureBuilder,
    address_fields,
    count_rows,
    load,
)

REFUND = {"order_id": 1001, "amount_cents": 1000, "reason": "Arrived damaged"}
NEW_ADDRESS = address_fields(line1="221B Baker Street", city="London", country="GB")
HUMAN_REPLY = "HUMAN-REPLY-7731: your refund has been approved by our team."


def _fixture() -> FixtureBuilder:
    # FixtureBuilder delivers an order 3 days after it is placed.
    return (
        FixtureBuilder()
        .customer(1)
        .customer(2)
        .order(1001, 1, total_cents=4500, placed_days_ago=8)  # $45, delivered 5 days ago
        .order(1003, 1, status="placed", total_cents=3000)
        .order(2001, 2, total_cents=8000, placed_days_ago=8)
    )


@pytest.fixture
def store(client: TestClient) -> TestClient:
    load(client, _fixture().build())
    return client


class Agent:
    """The real agent service over the real store, with a scripted model."""

    def __init__(self, store: TestClient, sessions: sessionmaker[Session]) -> None:
        self.store = store
        self.model = ScriptedModel()
        self.owners: dict[int, int] = {}
        self.service = AgentService(
            sessions=sessions,
            model=self.model,
            store=StoreClient(store),
            sleep=RecordingSleep(),
            clock=StepClock(),
            today=lambda: BASE_TIME.date(),
            now=lambda: BASE_TIME,
        )

    def start(self, customer_id: int = 1) -> int:
        conversation_id = self.service.start_conversation(customer_id).id
        # Since feature 12 the service checks the caller owns the conversation.
        self.owners[conversation_id] = customer_id
        return conversation_id

    def transcript(self, conversation_id: int) -> TranscriptOut:
        return self.service.transcript(conversation_id, customer_id=self.owners[conversation_id])

    def turn(
        self, conversation_id: int, text: str, *steps: ModelResponse | Exception
    ) -> list[TurnEvent]:
        self.model.extend(steps)
        return list(
            self.service.send_message(
                conversation_id, text, customer_id=self.owners[conversation_id]
            )
        )

    @staticmethod
    def outputs(events: list[TurnEvent]) -> list[tuple[str, str | None]]:
        return [(e.name, e.error) for e in events if isinstance(e, ToolResultEvent)]

    def escalate(self, conversation_id: int, text: str = "I want a person.") -> None:
        self.turn(
            conversation_id,
            text,
            tool_request(("get_order", {"order_id": 1001})),
            tool_request(
                ("escalate_to_human", {"reason_code": "customer_requested_human", "order_id": 1001})
            ),
            summary_reply(),
            text_reply("A person will review your request."),
        )


@pytest.fixture
def agent(store: TestClient, agent_sessions: sessionmaker[Session]) -> Agent:
    return Agent(store, agent_sessions)


def _tickets(store: TestClient) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = store.get("/tickets").json()
    return [store.get(f"/tickets/{t['id']}").json() for t in summaries]


def _only_ticket(store: TestClient) -> dict[str, Any]:
    [ticket] = _tickets(store)
    return ticket


def _refunds(store: TestClient) -> list[dict[str, Any]]:
    refunds: list[dict[str, Any]] = store.get("/customers/1/refunds").json()
    return refunds


# AC1: the stored ticket has the model's summary and a transcript with tool calls


def test_the_stored_ticket_has_the_model_summary_and_a_transcript_with_tool_calls(
    agent: Agent, store: TestClient
) -> None:
    conversation_id = agent.start()

    agent.escalate(conversation_id, f"My pen is broken. {CUSTOMER_MARKER}")

    ticket = _only_ticket(store)
    assert (ticket["customer_id"], ticket["order_id"], ticket["status"]) == (1, 1001, "open")
    assert ticket["handoff"]["source"] == "model"
    assert ticket["handoff"]["trigger"] == "model_requested"
    calls = [e["tool_name"] for e in ticket["transcript"] if e.get("kind") == "tool_call"]
    results = [e["tool_name"] for e in ticket["transcript"] if e.get("kind") == "tool_result"]
    assert calls == ["get_order", "escalate_to_human"]
    assert "get_order" in results
    assert CUSTOMER_MARKER in json.dumps(ticket["transcript"])
    assert len(ticket["summary"]) <= 5000


# AC2: the summary call fails, the ticket is still stored with the fallback


def test_a_failed_summary_call_still_stores_a_ticket_with_the_fallback(
    agent: Agent, store: TestClient
) -> None:
    conversation_id = agent.start()

    agent.turn(
        conversation_id,
        f"Get me a person. {CUSTOMER_MARKER}",
        tool_request(
            ("escalate_to_human", {"reason_code": "customer_requested_human", "order_id": None})
        ),
        permanent(),
        text_reply("A person will review your request."),
    )

    ticket = _only_ticket(store)
    assert ticket["handoff"]["source"] == "fallback"
    assert CUSTOMER_MARKER not in json.dumps(ticket["handoff"]) + ticket["summary"]


# AC4: after escalation, refunds and address changes return the result and change nothing


def test_after_escalation_create_refund_is_refused_and_no_refund_row_is_written(
    agent: Agent, store: TestClient, migrated_engine: Engine
) -> None:
    conversation_id = agent.start()
    agent.escalate(conversation_id)

    events = agent.turn(
        conversation_id,
        "Refund $10 anyway.",
        tool_request(("create_refund", REFUND)),
        text_reply("A person has your case."),
    )

    assert ("create_refund", "case_with_human") in agent.outputs(events)
    assert count_rows(migrated_engine, "refunds") == 0


def test_after_escalation_change_shipping_address_is_refused_and_the_address_is_unchanged(
    agent: Agent, store: TestClient
) -> None:
    conversation_id = agent.start()
    agent.escalate(conversation_id)
    before = store.get("/orders/1003").json()["shipping_address"]

    events = agent.turn(
        conversation_id,
        "Send order 1003 to my new address.",
        tool_request(("change_shipping_address", {"order_id": 1003, **NEW_ADDRESS})),
        text_reply("A person has your case."),
    )

    assert ("change_shipping_address", "case_with_human") in agent.outputs(events)
    assert store.get("/orders/1003").json()["shipping_address"] == before


def test_escalating_in_round_two_blocks_a_refund_in_round_three_of_the_same_turn(
    agent: Agent, migrated_engine: Engine
) -> None:
    conversation_id = agent.start()

    events = agent.turn(
        conversation_id,
        "I want a person, and refund $10.",
        tool_request(("get_order", {"order_id": 1001})),
        tool_request(
            ("escalate_to_human", {"reason_code": "customer_requested_human", "order_id": 1001})
        ),
        summary_reply(),
        tool_request(("create_refund", REFUND)),
        text_reply("A person will review your request."),
    )

    assert ("create_refund", "case_with_human") in agent.outputs(events)
    assert count_rows(migrated_engine, "refunds") == 0


# AC5: a second escalation adds a note and no second ticket


def test_a_second_escalation_adds_a_note_to_the_one_ticket(
    agent: Agent, store: TestClient, migrated_engine: Engine
) -> None:
    conversation_id = agent.start()
    agent.escalate(conversation_id)

    agent.turn(
        conversation_id,
        "Open a second ticket for me.",
        tool_request(("escalate_to_human", {"reason_code": "unresolved", "order_id": None})),
        text_reply("Your case is already with a person."),
    )

    assert count_rows(migrated_engine, "tickets") == 1
    ticket = _only_ticket(store)
    [note] = ticket["notes"]
    # Code-written from the trigger and the reason code alone (review fix A3).
    assert "model_requested" in note["body"]
    assert "unresolved" in note["body"]


# AC6: a human reply appears in the transcript, marked as human, in time order


def test_a_human_reply_shows_in_the_transcript_as_human_in_time_order(
    agent: Agent, store: TestClient
) -> None:
    conversation_id = agent.start()
    agent.escalate(conversation_id)
    ticket_id = _only_ticket(store)["id"]
    store.post(f"/tickets/{ticket_id}/replies", json={"body": HUMAN_REPLY}).raise_for_status()
    agent.turn(conversation_id, "Thanks!", text_reply("You're welcome."))

    transcript = agent.transcript(conversation_id)

    kinds = [m.kind for m in transcript.messages]
    human = [m for m in transcript.messages if m.kind == "human"]
    assert [(m.ticket_id, m.text) for m in human] == [(ticket_id, HUMAN_REPLY)]
    position = kinds.index("human")
    assert kinds[position - 1] == "assistant"
    assert transcript.messages[position + 1].text == "Thanks!"
    times = [m.created_at for m in transcript.messages]
    assert times == sorted(times)


def test_human_reply_text_never_reaches_the_model(agent: Agent, store: TestClient) -> None:
    conversation_id = agent.start()
    agent.escalate(conversation_id)
    ticket_id = _only_ticket(store)["id"]
    store.post(f"/tickets/{ticket_id}/replies", json={"body": HUMAN_REPLY}).raise_for_status()
    agent.transcript(conversation_id)

    agent.turn(conversation_id, "What did they say?", text_reply("Your case is being reviewed."))

    for request in agent.model.requests:
        assert "HUMAN-REPLY-7731" not in json.dumps(request.input) + request.instructions


# AC7: closing the ticket lets the agent act again


def test_closing_the_ticket_lets_create_refund_act_again(agent: Agent, store: TestClient) -> None:
    conversation_id = agent.start()
    agent.escalate(conversation_id)
    ticket_id = _only_ticket(store)["id"]
    store.post(f"/tickets/{ticket_id}/close").raise_for_status()

    events = agent.turn(
        conversation_id,
        "Refund $10 on order 1001, please.",
        tool_request(("create_refund", REFUND)),
        text_reply("Refunded $10."),
    )

    assert ("create_refund", None) in agent.outputs(events)
    assert [(r["order_id"], r["amount_cents"], r["approved_by"]) for r in _refunds(store)] == [
        (1001, 1000, "agent")
    ]
    assert agent.transcript(conversation_id).status == "open"


def test_a_closed_ticket_is_seen_by_the_transcript_too(agent: Agent, store: TestClient) -> None:
    conversation_id = agent.start()
    agent.escalate(conversation_id)
    before = agent.transcript(conversation_id).status
    ticket_id = _only_ticket(store)["id"]
    store.post(f"/tickets/{ticket_id}/close").raise_for_status()

    after = agent.transcript(conversation_id).status

    assert (before, after) == ("escalated", "open")


# AC8: the ticket is the session customer's, and the summary sees only this conversation


def test_the_summary_request_never_sees_another_customers_conversation(
    agent: Agent, store: TestClient
) -> None:
    grace = agent.start(2)
    agent.turn(grace, "GRACE-PRIVATE-4410 where is order 2001?", text_reply("Delivered."))
    ada = agent.start(1)

    agent.escalate(ada)

    summary_request = next(r for r in agent.model.requests if r.text_format is not None)
    assert "GRACE-PRIVATE-4410" not in json.dumps(summary_request.input)
    assert _only_ticket(store)["customer_id"] == 1


def test_a_summary_naming_another_customers_order_is_stored_as_the_fallback(
    agent: Agent, store: TestClient
) -> None:
    conversation_id = agent.start()

    agent.turn(
        conversation_id,
        "I want a person.",
        tool_request(
            ("escalate_to_human", {"reason_code": "customer_requested_human", "order_id": None})
        ),
        summary_reply(next_step="Compare with order 2001."),
        text_reply("A person will review your request."),
    )

    ticket = _only_ticket(store)
    assert ticket["handoff"]["source"] == "fallback"
    assert "2001" not in json.dumps(ticket["handoff"]) + ticket["summary"]


# Feature 15: the real store accepts the tickets the loop opens in code


LARGE_ORDER = 1004


@pytest.fixture
def large_order_store(client: TestClient) -> TestClient:
    """The usual fixture plus customer 1's $300 order, delivered 5 days before BASE_TIME."""
    load(client, _fixture().order(LARGE_ORDER, 1, total_cents=30_000, placed_days_ago=8).build())
    return client


def test_a_must_escalate_refund_is_stored_as_a_policy_ticket_and_nothing_is_refunded(
    large_order_store: TestClient, agent_sessions: sessionmaker[Session], migrated_engine: Engine
) -> None:
    agent = Agent(large_order_store, agent_sessions)
    conversation_id = agent.start()

    events = agent.turn(
        conversation_id,
        f"Refund $150 on order 1004, it arrived broken. {CUSTOMER_MARKER}",
        tool_request(
            ("create_refund", {"order_id": LARGE_ORDER, "amount_cents": 15_000, "reason": "Broken"})
        ),
        summary_reply(
            customer_goal="Get $150.00 back for a broken item on order 1004.",
            next_step="Review the refund request for order 1004.",
        ),
    )

    assert agent.outputs(events) == [("create_refund", "refund_above_agent_limit")]
    ticket = _only_ticket(large_order_store)
    assert (ticket["customer_id"], ticket["order_id"], ticket["status"]) == (1, LARGE_ORDER, "open")
    assert ticket["reason"] == "policy_requires_escalation"
    assert ticket["handoff"]["trigger"] == "policy_requires_escalation"
    assert CUSTOMER_MARKER not in ticket["reason"]
    assert count_rows(migrated_engine, "refunds") == 0
    assert agent.transcript(conversation_id).status == "escalated"


def test_a_request_for_a_person_is_stored_as_a_human_request_ticket(
    agent: Agent, store: TestClient
) -> None:
    conversation_id = agent.start()

    agent.turn(
        conversation_id,
        f"I want to talk to a person. {CUSTOMER_MARKER}",
        text_reply("I can help with most things here. What seems to be the problem?"),
        summary_reply(
            customer_goal="Speak to a person.", next_step="Contact the customer to help."
        ),
    )

    ticket = _only_ticket(store)
    assert (ticket["customer_id"], ticket["order_id"]) == (1, None)
    assert ticket["reason"] == "customer_requested_human"
    assert ticket["handoff"]["trigger"] == "customer_requested_human"
    assert CUSTOMER_MARKER not in ticket["reason"]


@pytest.mark.parametrize(
    ("text", "steps_before_summary", "trigger"),
    [
        (
            "Refund $150 on order 1004.",
            [
                tool_request(
                    (
                        "create_refund",
                        {"order_id": LARGE_ORDER, "amount_cents": 15_000, "reason": "Broken"},
                    )
                )
            ],
            "policy_requires_escalation",
        ),
        (
            "A human, please.",
            [text_reply("What seems to be the problem?")],
            "customer_requested_human",
        ),
    ],
    ids=["policy", "human"],
)
def test_the_store_accepts_the_fallback_summary_for_each_new_trigger(
    large_order_store: TestClient,
    agent_sessions: sessionmaker[Session],
    text: str,
    steps_before_summary: list[ModelResponse],
    trigger: str,
) -> None:
    agent = Agent(large_order_store, agent_sessions)
    conversation_id = agent.start()

    agent.turn(conversation_id, f"{text} {CUSTOMER_MARKER}", *steps_before_summary, permanent())

    ticket = _only_ticket(large_order_store)
    assert (ticket["handoff"]["source"], ticket["handoff"]["trigger"]) == ("fallback", trigger)
    assert ticket["reason"] == trigger
    assert trigger in ticket["handoff"]["stop_reason"]
    assert CUSTOMER_MARKER not in json.dumps(ticket["handoff"]) + ticket["summary"]
