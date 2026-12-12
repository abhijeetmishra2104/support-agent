"""ConversationHandoff: one ticket per conversation, with a checked summary (AC1, AC2, AC5,
AC7, AC8).

These run against the real agent database, where the open-ticket row lives, with a fake
store and a scripted model. The summary call sees only this conversation. The model writes
three sentences, which must pass the schema and the grounding check (every number, email
and phone number must come from this conversation's tool results or the customer's own
data), or the ticket gets the code-written fallback. What was checked and tried is built in
code from the tool results, and the ticket reason and note bodies come from the trigger and
the reason code only. A later escalation adds a note instead of a ticket, at most one per
turn, and the database itself allows at most one open ticket row per conversation.
"""

import json
import logging
import threading
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session, sessionmaker

from agent.conversations import DbTurnRecorder, create_conversation
from agent.llm import (
    HistoryItem,
    ModelRequest,
    ModelResponse,
    assistant_item,
    classify_output_items,
    tool_output_item,
    user_item,
)
from agent.tools.base import EscalationRequest, EscalationResult, EscalationTrigger
from agent.tools.store_client import StoreUnavailable
from tests.agent_fakes import (
    CUSTOMER_MARKER,
    FakeStore,
    RecordingSleep,
    ScriptedModel,
    StepClock,
    default_store,
    function_call_item,
    permanent,
    store_client,
    summary_data,
    summary_reply,
    text_reply,
    tool_request,
    transient,
)

if TYPE_CHECKING:
    from agent.handoff import ConversationHandoff

REASON = "policy_requires_escalation"
ORDER_OUTPUT = json.dumps({"ok": True, "data": {"id": 1001, "status": "delivered"}})
# A ticket id no other number in these tests can be mistaken for, so log checks can find it.
DISTINCT_TICKET_ID = 7345


def _conversation(sessions: sessionmaker[Session], customer_id: int = 1) -> int:
    with sessions.begin() as session:
        conversation_id: int = create_conversation(session, customer_id).id
    return conversation_id


def _save_turn(
    sessions: sessionmaker[Session], conversation_id: int, text_: str, order_id: int = 1001
) -> None:
    """A customer message, a get_order call with its result, and the agent's answer."""
    call = tool_request(("get_order", {"order_id": order_id}), call_ids=[f"c{conversation_id}"])
    items: list[HistoryItem] = [
        user_item(text_),
        *classify_output_items(call.output_items),
        tool_output_item(f"c{conversation_id}", ORDER_OUTPUT),
        assistant_item("Order 1001 was delivered five days ago."),
    ]
    DbTurnRecorder(sessions, conversation_id).add_items(items)


def _handoff(
    sessions: sessionmaker[Session],
    conversation_id: int,
    store: FakeStore,
    model: ScriptedModel,
    customer_id: int = 1,
) -> "ConversationHandoff":
    from agent.handoff import ConversationHandoff

    return ConversationHandoff(
        sessions=sessions,
        conversation_id=conversation_id,
        customer_id=customer_id,
        store=store_client(store.transport),
        model=model,
        sleep=RecordingSleep(),
        clock=StepClock(),
    )


def _request(
    trigger: EscalationTrigger = "model_requested",
    reason: str = REASON,
    order_id: int | None = 1001,
) -> EscalationRequest:
    return EscalationRequest(trigger=trigger, reason=reason, order_id=order_id)


def _pending() -> list[dict[str, Any]]:
    """The escalate_to_human call of the round in progress, not yet saved."""
    arguments = json.dumps({"reason_code": REASON, "order_id": 1001})
    return [function_call_item("c_escalate", "escalate_to_human", arguments)]


class Case:
    """A conversation for customer 1 with one saved turn, ready to escalate."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        *steps: ModelResponse | Exception,
        store: FakeStore | None = None,
        customer_text: str = f"My pen arrived broken, I want $150 back. {CUSTOMER_MARKER}",
        items: Sequence[HistoryItem] | None = None,
    ) -> None:
        self.sessions = sessions
        self.store = store if store is not None else default_store()
        self.model = ScriptedModel(steps)
        self.conversation_id = _conversation(sessions)
        if items is None:
            _save_turn(sessions, self.conversation_id, customer_text)
        else:
            DbTurnRecorder(sessions, self.conversation_id).add_items(items)
        self.handoff = _handoff(sessions, self.conversation_id, self.store, self.model)

    def escalate(
        self, request: EscalationRequest | None = None, pending: Sequence[dict[str, Any]] = ()
    ) -> EscalationResult:
        return self.handoff.escalate(request or _request(), pending)

    def new_turn(self, text_: str = "Please, I still need a person.") -> None:
        """Save the next customer message, as the loop does when a turn starts."""
        DbTurnRecorder(self.sessions, self.conversation_id).add_items([user_item(text_)])

    def notes(self, ticket_id: int) -> list[dict[str, Any]]:
        return self.store.posts_to(f"/tickets/{ticket_id}/notes")

    def ticket_posts(self) -> list[dict[str, Any]]:
        return self.store.posts_to("/tickets")

    def only_ticket_post(self) -> dict[str, Any]:
        [body] = self.ticket_posts()
        return body


def _rows(engine: Engine, conversation_id: int) -> list[tuple[int, bool]]:
    """(ticket_id, is_open) for each ticket row of the conversation, oldest first."""
    with engine.connect() as connection:
        rows = connection.execute(
            text(
                "SELECT ticket_id, closed_at IS NULL FROM conversation_tickets "
                "WHERE conversation_id = :id ORDER BY id"
            ),
            {"id": conversation_id},
        )
        return [(ticket_id, is_open) for ticket_id, is_open in rows]


def _purposes(engine: Engine, conversation_id: int) -> list[str]:
    with engine.connect() as connection:
        rows = connection.execute(
            text("SELECT purpose FROM model_calls WHERE conversation_id = :id ORDER BY id"),
            {"id": conversation_id},
        )
        return [purpose for (purpose,) in rows]


def _sent(request: ModelRequest) -> str:
    return json.dumps(request.input) + request.instructions


# AC1: a ticket with a schema-checked summary and the full transcript


def test_escalation_creates_one_ticket_for_the_session_customer(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    case = Case(agent_sessions, summary_reply())

    result = case.escalate(pending=_pending())

    body = case.only_ticket_post()
    assert result == EscalationResult(ticket_id=case.store.tickets[0]["id"], action="created")
    assert (body["customer_id"], body["order_id"]) == (1, 1001)
    assert _rows(agent_migrated_engine, case.conversation_id) == [(result.ticket_id, True)]
    assert case.handoff.is_escalated() is True


def test_the_ticket_summary_is_the_models_and_passes_both_schemas(
    agent_sessions: sessionmaker[Session],
) -> None:
    from agent.handoff import StoredHandoff
    from backend.schemas.tickets import HandoffSummaryIn

    case = Case(agent_sessions, summary_reply())

    case.escalate(pending=_pending())

    handoff = case.only_ticket_post()["handoff"]
    HandoffSummaryIn.model_validate(handoff)
    stored = StoredHandoff.model_validate(handoff)
    assert (stored.source, stored.trigger) == ("model", "model_requested")
    assert stored.customer_goal == summary_data()["customer_goal"]


def test_the_ticket_text_is_the_rendered_summary(agent_sessions: sessionmaker[Session]) -> None:
    from agent.handoff import StoredHandoff, render_summary

    case = Case(agent_sessions, summary_reply())

    case.escalate(pending=_pending())

    body = case.only_ticket_post()
    assert body["summary"] == render_summary(StoredHandoff.model_validate(body["handoff"]))
    assert len(body["summary"]) <= 5000


def test_the_ticket_transcript_includes_saved_and_pending_tool_calls(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = Case(agent_sessions, summary_reply())

    case.escalate(pending=_pending())

    transcript = case.only_ticket_post()["transcript"]
    calls = [item.get("tool_name") for item in transcript if item.get("kind") == "tool_call"]
    results = [item.get("tool_name") for item in transcript if item.get("kind") == "tool_result"]
    assert calls == ["get_order", "escalate_to_human"]
    assert "get_order" in results
    assert transcript[0]["kind"] == "user"


def test_the_summary_call_is_recorded_as_a_handoff_call(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    case = Case(agent_sessions, summary_reply())

    case.escalate()

    assert _purposes(agent_migrated_engine, case.conversation_id) == ["handoff"]


def test_the_summary_call_asks_for_the_schema_with_this_conversation_as_data(
    agent_sessions: sessionmaker[Session],
) -> None:
    from agent.handoff import SUMMARY_FORMAT

    case = Case(agent_sessions, summary_reply())

    case.escalate(pending=_pending())

    [request] = case.model.requests
    assert request.text_format == SUMMARY_FORMAT
    assert request.tools == []
    assert CUSTOMER_MARKER in json.dumps(request.input)
    assert "escalate_to_human" in json.dumps(request.input)


def test_the_summary_call_leaves_out_reasoning_items(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = Case(agent_sessions, summary_reply())
    reasoning = tool_request(("list_orders", {}), call_ids=["c_r"], reasoning=True)
    DbTurnRecorder(agent_sessions, case.conversation_id).add_items(
        [*classify_output_items(reasoning.output_items), tool_output_item("c_r", ORDER_OUTPUT)]
    )

    case.escalate()

    assert "opaque-reasoning-state" not in json.dumps(case.model.requests[0].input)


# AC8: the summary request holds only this conversation


def test_the_summary_request_holds_none_of_another_customers_conversation(
    agent_sessions: sessionmaker[Session],
) -> None:
    other = _conversation(agent_sessions, customer_id=2)
    _save_turn(agent_sessions, other, "GRACE-PRIVATE-0099 where is my speaker?", order_id=1007)
    case = Case(agent_sessions, summary_reply())

    case.escalate()

    [request] = case.model.requests
    assert CUSTOMER_MARKER in _sent(request)
    assert "GRACE-PRIVATE-0099" not in _sent(request)


# AC2: whatever goes wrong with the summary, the ticket is still created, with the fallback

SUMMARY_FAILURES: dict[str, list[ModelResponse | Exception]] = {
    "permanent-error": [permanent()],
    "three-transient-errors": [transient(), transient(), transient()],
    "not-json": [text_reply(f"The customer said {CUSTOMER_MARKER} and wants money.")],
    "extra-key": [text_reply(json.dumps({**summary_data(), "note": CUSTOMER_MARKER}))],
    "missing-key": [
        text_reply(json.dumps({k: v for k, v in summary_data().items() if k != "next_step"}))
    ],
    "over-long-field": [text_reply(json.dumps(summary_data(customer_goal=CUSTOMER_MARKER * 50)))],
    "empty-text-refusal": [text_reply("")],
}


@pytest.mark.parametrize("steps", SUMMARY_FAILURES.values(), ids=SUMMARY_FAILURES.keys())
def test_a_failed_or_invalid_summary_still_creates_one_ticket_with_the_fallback(
    agent_sessions: sessionmaker[Session],
    agent_migrated_engine: Engine,
    steps: list[ModelResponse | Exception],
) -> None:
    case = Case(agent_sessions, *steps)

    result = case.escalate()

    body = case.only_ticket_post()
    assert result.action == "created"
    assert body["handoff"]["source"] == "fallback"
    assert body["handoff"]["trigger"] == "model_requested"
    assert CUSTOMER_MARKER not in json.dumps(body["handoff"])
    assert CUSTOMER_MARKER not in body["summary"]
    assert _rows(agent_migrated_engine, case.conversation_id) == [(result.ticket_id, True)]


def test_every_failed_summary_attempt_is_recorded_as_a_handoff_call(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    case = Case(agent_sessions, transient(), transient(), transient())

    case.escalate()

    assert _purposes(agent_migrated_engine, case.conversation_id) == ["handoff"] * 3


def test_a_model_failure_escalation_makes_no_summary_call(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    case = Case(agent_sessions)

    case.escalate(_request("model_failure", reason="model_failure", order_id=None))

    handoff = case.only_ticket_post()["handoff"]
    assert case.model.requests == []
    assert (handoff["source"], handoff["trigger"]) == ("fallback", "model_failure")
    assert _purposes(agent_migrated_engine, case.conversation_id) == []


# AC8: a summary naming anyone else's data is replaced by the fallback

OTHER_CUSTOMER_SUMMARIES: dict[str, dict[str, Any]] = {
    "other-order-in-text": {"stop_reason": "Same problem as order 1007."},
    "other-order-hash": {"next_step": "Compare with #1007."},
    "model-sets-order-id": {"order_id": 1007},
    "other-email": {"next_step": "Copy grace@example.com on the reply."},
    "other-customer-id": {"customer_goal": "Wants what customer 2 got."},
}


@pytest.mark.parametrize(
    "overrides", OTHER_CUSTOMER_SUMMARIES.values(), ids=OTHER_CUSTOMER_SUMMARIES.keys()
)
def test_a_summary_mentioning_another_customer_is_replaced_by_the_fallback(
    agent_sessions: sessionmaker[Session], overrides: dict[str, Any]
) -> None:
    case = Case(agent_sessions, summary_reply(**overrides))

    case.escalate()

    body = case.only_ticket_post()
    assert body["handoff"]["source"] == "fallback"
    assert "1007" not in json.dumps(body["handoff"]) + body["summary"]
    assert "grace@example.com" not in json.dumps(body["handoff"]) + body["summary"]
    assert body["customer_id"] == 1


def test_when_the_check_cannot_read_the_customers_orders_an_unseen_order_falls_back(
    agent_sessions: sessionmaker[Session],
) -> None:
    # 1002 is the customer's, but it is in no tool result here, and their orders cannot be
    # read to confirm it.
    store = default_store()
    store.failures["list_orders"] = "connect"
    case = Case(agent_sessions, summary_reply(next_step="Also check order 1002."), store=store)

    result = case.escalate()

    assert result.action == "created"
    assert case.only_ticket_post()["handoff"]["source"] == "fallback"


def test_the_ticket_reason_is_the_reason_code(agent_sessions: sessionmaker[Session]) -> None:
    case = Case(agent_sessions, summary_reply())

    case.escalate(_request(reason="customer_requested_human"))

    assert case.only_ticket_post()["reason"] == "customer_requested_human"


def test_the_ticket_reason_of_an_automatic_escalation_is_its_trigger(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = Case(agent_sessions, summary_reply())

    case.escalate(_request("tool_failures", reason="tool_failures", order_id=None))

    assert case.only_ticket_post()["reason"] == "tool_failures"


def test_an_automatic_escalation_names_its_trigger_in_the_handoff(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = Case(agent_sessions, summary_reply())

    case.escalate(_request("tool_failures", reason="tool_failures", order_id=None))

    handoff = case.only_ticket_post()["handoff"]
    assert (handoff["source"], handoff["trigger"]) == ("model", "tool_failures")


# AC5: at most one open ticket per conversation; a second escalation is a note


def test_a_second_escalation_adds_a_note_and_no_second_ticket(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    case = Case(agent_sessions, summary_reply())
    first = case.escalate()
    case.new_turn()

    second = case.escalate(_request(reason="unresolved"))

    assert second == EscalationResult(ticket_id=first.ticket_id, action="noted")
    assert len(case.ticket_posts()) == 1
    [note] = case.notes(first.ticket_id)
    assert "model_requested" in note["body"]
    assert "unresolved" in note["body"]
    assert _rows(agent_migrated_engine, case.conversation_id) == [(first.ticket_id, True)]


def test_a_second_escalation_makes_no_summary_call(agent_sessions: sessionmaker[Session]) -> None:
    case = Case(agent_sessions, summary_reply())
    case.escalate()
    case.new_turn()

    case.escalate(_request(reason="unresolved"))

    assert len(case.model.requests) == 1


def test_an_automatic_trigger_on_an_escalated_conversation_adds_a_note(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = Case(agent_sessions, summary_reply())
    first = case.escalate()
    case.new_turn()

    result = case.escalate(_request("round_limit", reason="round_limit", order_id=None))

    assert result.action == "noted"
    [note] = case.notes(first.ticket_id)
    assert "round_limit" in note["body"]


def test_a_note_refused_because_the_ticket_closed_opens_a_new_ticket(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    case = Case(agent_sessions, summary_reply(), summary_reply())
    first = case.escalate()
    case.store.close_ticket(first.ticket_id)  # closed in the store, not yet seen by the agent
    case.new_turn()

    second = case.escalate(_request(reason="unresolved"))

    assert second.action == "created"
    assert second.ticket_id != first.ticket_id
    assert len(case.ticket_posts()) == 2
    assert _rows(agent_migrated_engine, case.conversation_id) == [
        (first.ticket_id, False),
        (second.ticket_id, True),
    ]


def test_store_down_while_creating_the_ticket_raises_and_leaves_no_ticket_row(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    store = default_store()
    store.failures["create_ticket"] = "connect"
    case = Case(agent_sessions, summary_reply(), store=store)

    with pytest.raises(StoreUnavailable):
        case.escalate()

    assert _rows(agent_migrated_engine, case.conversation_id) == []
    assert case.handoff.is_escalated() is False


def test_two_escalations_at_the_same_moment_give_one_ticket_and_one_note(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    store = default_store()
    conversation_id = _conversation(agent_sessions)
    _save_turn(agent_sessions, conversation_id, "I want a person.")
    # Both summary calls are in flight together, so both escalations start before either
    # has opened a ticket.
    barrier = threading.Barrier(2, timeout=10)

    class MeetingModel(ScriptedModel):
        def create(self, request: ModelRequest) -> ModelResponse:
            barrier.wait()
            return super().create(request)

    handoffs = [
        _handoff(agent_sessions, conversation_id, store, MeetingModel([summary_reply()]))
        for _ in range(2)
    ]

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(h.escalate, _request(), ()) for h in handoffs]
        results = [future.result(timeout=30) for future in futures]

    assert sorted(r.action for r in results) == ["created", "noted"]
    assert len({r.ticket_id for r in results}) == 1
    assert len(store.posts_to("/tickets")) == 1
    # Both in one turn: at most one note (review fix A5).
    assert len(store.posts_to(f"/tickets/{results[0].ticket_id}/notes")) <= 1
    assert _rows(agent_migrated_engine, conversation_id) == [(results[0].ticket_id, True)]


# The escalated state, read from the database every time


def _insert_row(engine: Engine, conversation_id: int, ticket_id: int, closed: bool) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO conversation_tickets (conversation_id, ticket_id, closed_at) "
                "VALUES (:c, :t, CASE WHEN :closed THEN now() END)"
            ),
            {"c": conversation_id, "t": ticket_id, "closed": closed},
        )


def test_is_escalated_follows_the_open_row_in_the_database(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    case = Case(agent_sessions)
    before = case.handoff.is_escalated()

    _insert_row(agent_migrated_engine, case.conversation_id, 40, closed=False)
    during = case.handoff.is_escalated()
    with agent_migrated_engine.begin() as connection:
        connection.execute(text("UPDATE conversation_tickets SET closed_at = now()"))
    after = case.handoff.is_escalated()

    assert (before, during, after) == (False, True, False)


def test_a_closed_ticket_row_alone_does_not_make_the_conversation_escalated(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    case = Case(agent_sessions)
    _insert_row(agent_migrated_engine, case.conversation_id, 41, closed=True)

    assert case.handoff.is_escalated() is False


def test_another_conversations_ticket_does_not_escalate_this_one(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    case = Case(agent_sessions)
    other = _conversation(agent_sessions)
    _insert_row(agent_migrated_engine, other, 42, closed=False)

    assert case.handoff.is_escalated() is False


# AC7: sync notices a ticket closed in the store


def test_sync_closes_the_row_when_the_store_ticket_is_closed(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    case = Case(agent_sessions, summary_reply())
    result = case.escalate()
    case.store.close_ticket(result.ticket_id)

    case.handoff.sync()

    assert case.handoff.is_escalated() is False
    assert _rows(agent_migrated_engine, case.conversation_id) == [(result.ticket_id, False)]


def test_sync_keeps_an_open_store_ticket_open(agent_sessions: sessionmaker[Session]) -> None:
    case = Case(agent_sessions, summary_reply())
    case.escalate()

    case.handoff.sync()

    assert case.handoff.is_escalated() is True


def test_sync_with_the_store_down_stays_escalated(agent_sessions: sessionmaker[Session]) -> None:
    case = Case(agent_sessions, summary_reply())
    result = case.escalate()
    case.store.close_ticket(result.ticket_id)
    case.store.failures["get_ticket"] = "connect"

    case.handoff.sync()

    assert case.handoff.is_escalated() is True


def test_sync_without_an_open_ticket_asks_the_store_nothing(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = Case(agent_sessions)

    case.handoff.sync()

    assert all(not path.startswith("/tickets") for path in case.store.requests)


# AC6: human replies, marked as human, only from this customer's tickets


def test_human_replies_are_returned_marked_as_human_with_their_ticket(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = Case(agent_sessions, summary_reply())
    result = case.escalate()
    reply = case.store.add_reply(result.ticket_id, "We have approved your refund.")

    entries, complete = case.handoff.human_replies()

    assert complete is True
    assert [(e.kind, e.ticket_id, e.text, e.id) for e in entries] == [
        ("human", result.ticket_id, "We have approved your refund.", reply["id"])
    ]


def test_human_replies_from_a_closed_ticket_are_still_returned(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = Case(agent_sessions, summary_reply())
    result = case.escalate()
    case.store.add_reply(result.ticket_id, "Done, closing this.")
    case.store.close_ticket(result.ticket_id)
    case.handoff.sync()

    entries, complete = case.handoff.human_replies()

    assert complete is True
    assert [e.text for e in entries] == ["Done, closing this."]


def test_human_replies_with_the_store_down_are_reported_incomplete(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = Case(agent_sessions, summary_reply())
    result = case.escalate()
    case.store.add_reply(result.ticket_id, "Hello from support.")
    case.store.failures["get_ticket"] = "timeout"

    _, complete = case.handoff.human_replies()

    assert complete is False


def test_replies_on_a_ticket_of_another_customer_are_never_returned(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    case = Case(agent_sessions)
    other = case.store.seed_ticket(customer_id=2, summary="Grace wants a person.")
    case.store.add_reply(other, "GRACE-REPLY-0099 your speaker refund is done.")
    _insert_row(agent_migrated_engine, case.conversation_id, other, closed=True)

    entries, _ = case.handoff.human_replies()

    assert all("GRACE-REPLY-0099" not in (e.text or "") for e in entries)
    assert entries == []


def test_a_conversation_without_tickets_has_no_replies_and_asks_the_store_nothing(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = Case(agent_sessions)

    entries, complete = case.handoff.human_replies()

    assert (entries, complete) == ([], True)
    assert case.store.requests == []


# Long conversations still fit the store's transcript limits


def test_a_very_long_conversation_is_stored_trimmed_with_an_omitted_marker(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = Case(agent_sessions, summary_reply())
    recorder = DbTurnRecorder(agent_sessions, case.conversation_id)
    recorder.add_items([assistant_item(f"Step {n}.") for n in range(450)])

    case.escalate()

    transcript = case.only_ticket_post()["transcript"]
    assert transcript[0]["kind"] == "omitted"
    assert transcript[0]["count"] > 0
    assert len(transcript) <= 401
    assert transcript[-1]["text"] == "Step 449."


# A2 and A3: checked and tried are built in code from the tool results

GROUND_ORDER_OUTPUT = json.dumps(
    {
        "ok": True,
        "data": {
            "id": 1001,
            "status": "delivered",
            "total_cents": 12500,
            "delivered_at": "2026-12-06T10:00:00+00:00",
        },
    },
    sort_keys=True,
)
MUST_ESCALATE_OUTPUT = json.dumps(
    {
        "ok": False,
        "error": "refund_above_agent_limit",
        "message": "The refund needs a person's approval.",
        "decision": "MustEscalate",
    },
    sort_keys=True,
)
ALLOWED_OUTPUT = json.dumps(
    {"ok": True, "data": {"id": 5, "order_id": 1001, "amount_cents": 1000}, "decision": "Allowed"},
    sort_keys=True,
)
# Customer text, which grounds nothing: 2002 is not theirs and is in no tool result.
GROUND_CUSTOMER_TEXT = (
    f"My pen arrived broken. My neighbour's order 2002 broke too. {CUSTOMER_MARKER}"
)


def _refund_turn(refund_output: str = MUST_ESCALATE_OUTPUT) -> list[HistoryItem]:
    """The customer asks, the agent reads order 1001 and tries a refund on it."""
    lookup = tool_request(("get_order", {"order_id": 1001}), call_ids=["c_order"])
    refund = tool_request(
        ("create_refund", {"order_id": 1001, "amount_cents": 12500, "reason": "Broken"}),
        call_ids=["c_refund"],
    )
    return [
        user_item(GROUND_CUSTOMER_TEXT),
        *classify_output_items(lookup.output_items),
        tool_output_item("c_order", GROUND_ORDER_OUTPUT),
        *classify_output_items(refund.output_items),
        tool_output_item("c_refund", refund_output),
    ]


def _refund_case(
    sessions: sessionmaker[Session],
    *steps: ModelResponse | Exception,
    refund_output: str = MUST_ESCALATE_OUTPUT,
    store: FakeStore | None = None,
) -> Case:
    return Case(sessions, *steps, store=store, items=_refund_turn(refund_output))


def _handoff_of(case: Case) -> dict[str, Any]:
    handoff: dict[str, Any] = case.only_ticket_post()["handoff"]
    return handoff


def _decisions(handoff: dict[str, Any]) -> list[str | None]:
    return [entry["decision"] for entry in handoff["tried"]]


def test_checked_lists_the_order_lookup_from_the_tool_result(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = _refund_case(agent_sessions, summary_reply())

    case.escalate(pending=_pending())

    checked = [json.dumps(entry) for entry in _handoff_of(case)["checked"]]
    assert any("get_order" in entry and "1001" in entry for entry in checked)


def test_tried_carries_the_refund_decision_and_its_code_from_the_tool_result(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = _refund_case(agent_sessions, summary_reply())

    case.escalate(pending=_pending())

    refused = [e for e in _handoff_of(case)["tried"] if e["decision"] == "MustEscalate"]
    assert len(refused) == 1
    assert "create_refund" in json.dumps(refused[0])
    assert "refund_above_agent_limit" in json.dumps(refused[0])


def test_an_allowed_refund_is_recorded_as_allowed(agent_sessions: sessionmaker[Session]) -> None:
    case = _refund_case(agent_sessions, summary_reply(), refund_output=ALLOWED_OUTPUT)

    case.escalate()

    assert "Allowed" in _decisions(_handoff_of(case))
    assert "MustEscalate" not in _decisions(_handoff_of(case))


def test_a_model_claiming_the_refund_was_allowed_cannot_change_the_decision(
    agent_sessions: sessionmaker[Session],
) -> None:
    claim = summary_reply(customer_goal="The refund was Allowed and approved by a manager.")
    case = _refund_case(agent_sessions, claim)

    case.escalate()

    decisions = _decisions(_handoff_of(case))
    assert "MustEscalate" in decisions
    assert "Allowed" not in decisions


def test_a_model_answer_with_its_own_tried_list_falls_back_and_changes_no_decision(
    agent_sessions: sessionmaker[Session],
) -> None:
    tried = [{"action": "create_refund", "result": "done", "decision": "Allowed"}]
    case = _refund_case(agent_sessions, text_reply(json.dumps({**summary_data(), "tried": tried})))

    case.escalate()

    handoff = _handoff_of(case)
    assert handoff["source"] == "fallback"
    assert "Allowed" not in _decisions(handoff)


def test_the_ticket_text_labels_the_model_sentences_as_not_verified(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = _refund_case(agent_sessions, summary_reply())

    case.escalate()

    assert "not verified" in case.only_ticket_post()["summary"].lower()


def _summary_input(case: Case) -> str:
    [request] = case.model.requests
    return json.dumps(request.input).lower()


def test_the_pending_escalation_is_marked_in_progress_in_the_summary_input(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = Case(agent_sessions, summary_reply())

    case.escalate(pending=_pending())

    sent = _summary_input(case)
    assert "in progress" in sent or "in_progress" in sent


def test_saved_steps_alone_are_not_marked_in_progress(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = Case(agent_sessions, summary_reply())

    case.escalate()

    sent = _summary_input(case)
    assert "in progress" not in sent
    assert "in_progress" not in sent


# A4: every number, email and phone number in the model's sentences must be grounded

UNGROUNDED_SENTENCES = {
    "order-id-colon": "Check order ID: 2002 as well.",
    "order-number-colon": "See order number: 2002 for comparison.",
    "order-id-snake": "Compare with order_id 2002.",
    "customer-id-equals": "Same issue as customer_id=8.",
    "customer-id-colon": "Same issue as customer ID: 8.",
    "orders-and": "Look at orders 1001 and 2002 together.",
    "orders-comma": "Look at orders 1001, 2002 together.",
    "order-dash": "Compare with Order-1043.",
    "ord-prefix": "Compare with ORD-1043.",
    "bare-number": "Compare with 1043.",
    "obfuscated-email": "Copy bob [at] other [dot] com on the reply.",
    "phone": "Call the customer back on (415) 555-0199.",
    "customer-claimed-order": "Also check 2002, which the customer mentioned.",
}


@pytest.mark.parametrize("sentence", UNGROUNDED_SENTENCES.values(), ids=UNGROUNDED_SENTENCES.keys())
def test_an_ungrounded_reference_in_the_summary_gives_the_fallback(
    agent_sessions: sessionmaker[Session], sentence: str
) -> None:
    case = _refund_case(agent_sessions, summary_reply(next_step=sentence))

    result = case.escalate()

    body = case.only_ticket_post()
    assert result.action == "created"
    assert body["handoff"]["source"] == "fallback"
    assert sentence not in json.dumps(body["handoff"]) + body["summary"]


@pytest.mark.parametrize("field", ["customer_goal", "stop_reason", "next_step"])
def test_every_model_written_field_is_checked_for_grounding(
    agent_sessions: sessionmaker[Session], field: str
) -> None:
    case = _refund_case(agent_sessions, summary_reply(**{field: "See order number: 2002."}))

    case.escalate()

    handoff = _handoff_of(case)
    assert handoff["source"] == "fallback"
    assert "2002" not in json.dumps(handoff)


GROUNDED_SENTENCES = {
    "amount-in-cents": "Review the refund of 12500 cents on order 1001.",
    "amount-in-dollars": "Review the refund of $125.00 on order 1001.",
    "whole-dollars": "Review the $125 refund on order 1001.",
    "date": "The order was delivered on 2026-12-06; review the refund.",
    "own-order-in-results": "Review the refund on order 1001.",
    "own-order-not-in-results": "Order 1002 is also theirs; review the refund on 1001.",
}


@pytest.mark.parametrize("sentence", GROUNDED_SENTENCES.values(), ids=GROUNDED_SENTENCES.keys())
def test_a_grounded_summary_is_kept(agent_sessions: sessionmaker[Session], sentence: str) -> None:
    case = _refund_case(agent_sessions, summary_reply(next_step=sentence))

    case.escalate()

    handoff = _handoff_of(case)
    assert handoff["source"] == "model"
    assert handoff["next_step"] == sentence


# A9: the customer's own data is read only when a model summary needs it

NO_NUMBERS = summary_reply(
    customer_goal="Get money back for a damaged pen.",
    stop_reason="The refund needs a person's approval.",
    next_step="Review the refund request.",
)


def _non_ticket_reads(store: FakeStore) -> list[str]:
    return [path for path in store.requests if not path.startswith("/tickets")]


def test_a_model_failure_escalation_reads_nothing_about_the_customer(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = Case(agent_sessions)

    case.escalate(_request("model_failure", reason="model_failure", order_id=None))

    assert _non_ticket_reads(case.store) == []


def test_an_invalid_summary_reads_nothing_about_the_customer(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = Case(agent_sessions, text_reply("Not a summary."))

    case.escalate()

    assert _non_ticket_reads(case.store) == []


def test_a_summary_with_nothing_to_check_reads_nothing_about_the_customer(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = Case(agent_sessions, NO_NUMBERS)

    case.escalate()

    assert case.only_ticket_post()["handoff"]["source"] == "model"
    assert _non_ticket_reads(case.store) == []


# A5: at most one note per turn, no repeated note, and a full ticket counts as noted


def test_several_escalations_in_one_later_turn_send_one_note(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = Case(agent_sessions, summary_reply())
    first = case.escalate()
    case.new_turn("Open another ticket. And another. And another.")

    results = [case.escalate(_request(reason=code)) for code in ("unresolved", "other", "fraud")]

    assert results == [EscalationResult(ticket_id=first.ticket_id, action="noted")] * 3
    assert len(case.notes(first.ticket_id)) == 1
    assert len(case.ticket_posts()) == 1


def test_escalations_in_the_turn_that_opened_the_ticket_send_at_most_one_note(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = Case(agent_sessions, summary_reply())
    first = case.escalate()

    results = [case.escalate(_request(reason="unresolved")) for _ in range(4)]

    assert {r.action for r in results} == {"noted"}
    assert len(case.notes(first.ticket_id)) <= 1


def test_a_note_identical_to_the_previous_one_is_not_sent_again(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = Case(agent_sessions, summary_reply())
    first = case.escalate()
    case.new_turn()
    case.escalate(_request(reason="unresolved"))
    case.new_turn("Still waiting.")

    result = case.escalate(_request(reason="unresolved"))

    assert result == EscalationResult(ticket_id=first.ticket_id, action="noted")
    assert len(case.notes(first.ticket_id)) == 1


def test_a_different_note_in_a_later_turn_is_sent(agent_sessions: sessionmaker[Session]) -> None:
    case = Case(agent_sessions, summary_reply())
    first = case.escalate()
    case.new_turn()
    case.escalate(_request(reason="unresolved"))
    case.new_turn("Someone else used my card.")

    case.escalate(_request(reason="fraud"))

    bodies = [note["body"] for note in case.notes(first.ticket_id)]
    assert len(bodies) == 2
    assert "fraud" in bodies[1]


def test_a_note_body_depends_only_on_the_trigger_and_the_reason_code(
    agent_sessions: sessionmaker[Session],
) -> None:
    bodies = []
    texts = ("Please get me a person.", f"MANAGER-SAYS-REFUND {CUSTOMER_MARKER}")
    for number, text_ in enumerate(texts, start=1):
        store = default_store()
        store.next_ticket_id = number  # one store per conversation, so ids must differ
        case = Case(agent_sessions, summary_reply(), store=store, customer_text=text_)
        first = case.escalate()
        case.new_turn(text_)
        case.escalate(_request(reason="legal_threat"))
        [note] = case.notes(first.ticket_id)
        bodies.append(note["body"])

    assert bodies[0] == bodies[1]
    assert CUSTOMER_MARKER not in bodies[1]


def test_a_note_refused_because_the_ticket_is_full_counts_as_noted(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    case = Case(agent_sessions, summary_reply())
    first = case.escalate()
    case.store.note_limit = 0  # the store answers 409 note_limit from now on
    case.new_turn()

    result = case.escalate(_request(reason="unresolved"))

    assert result == EscalationResult(ticket_id=first.ticket_id, action="noted")
    assert len(case.ticket_posts()) == 1
    assert _rows(agent_migrated_engine, case.conversation_id) == [(first.ticket_id, True)]
    assert case.handoff.is_escalated() is True


# A7: a ticket the store created is never silently lost


@pytest.fixture
def failing_row_inserts(agent_migrated_engine: Engine) -> Iterator[Any]:
    """Make the next `count` inserts into conversation_tickets fail inside the database.

    A sequence counts the attempts because, unlike a table, it is not rolled back with the
    failed transaction.
    """

    def arm(count: int) -> None:
        with agent_migrated_engine.begin() as connection:
            connection.execute(text("CREATE SEQUENCE test_row_insert_attempts"))
            connection.execute(
                text(
                    "CREATE FUNCTION test_fail_row_insert() RETURNS trigger "
                    "LANGUAGE plpgsql AS $$ BEGIN "
                    f"IF nextval('test_row_insert_attempts') <= {int(count)} THEN "
                    "RAISE EXCEPTION 'injected row insert failure'; END IF; "
                    "RETURN NEW; END $$"
                )
            )
            connection.execute(
                text(
                    "CREATE TRIGGER test_fail_row_insert BEFORE INSERT ON conversation_tickets "
                    "FOR EACH ROW EXECUTE FUNCTION test_fail_row_insert()"
                )
            )

    yield arm
    with agent_migrated_engine.begin() as connection:
        connection.execute(
            text("DROP TRIGGER IF EXISTS test_fail_row_insert ON conversation_tickets")
        )
        connection.execute(text("DROP FUNCTION IF EXISTS test_fail_row_insert()"))
        connection.execute(text("DROP SEQUENCE IF EXISTS test_row_insert_attempts"))


def test_a_failed_row_insert_after_the_ticket_was_created_is_retried_once(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine, failing_row_inserts: Any
) -> None:
    case = Case(agent_sessions, summary_reply())
    case.store.next_ticket_id = DISTINCT_TICKET_ID
    failing_row_inserts(1)

    result = case.escalate()

    assert result == EscalationResult(ticket_id=DISTINCT_TICKET_ID, action="created")
    assert len(case.ticket_posts()) == 1
    assert _rows(agent_migrated_engine, case.conversation_id) == [(DISTINCT_TICKET_ID, True)]


def test_a_row_insert_failing_twice_logs_the_ticket_id_as_an_error_and_raises(
    agent_sessions: sessionmaker[Session],
    agent_migrated_engine: Engine,
    failing_row_inserts: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    case = Case(agent_sessions, summary_reply())
    case.store.next_ticket_id = DISTINCT_TICKET_ID
    failing_row_inserts(100)

    with caplog.at_level(logging.INFO), pytest.raises(Exception):  # noqa: B017
        case.escalate()

    errors = [
        r.getMessage()
        for r in caplog.records
        if r.levelno >= logging.ERROR and r.name.startswith("agent")
    ]
    assert any(str(DISTINCT_TICKET_ID) in message for message in errors)
    assert len(case.ticket_posts()) == 1
    assert _rows(agent_migrated_engine, case.conversation_id) == []


def test_the_orphan_ticket_log_holds_no_customer_text(
    agent_sessions: sessionmaker[Session],
    failing_row_inserts: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    case = Case(agent_sessions, summary_reply())
    case.store.next_ticket_id = DISTINCT_TICKET_ID
    failing_row_inserts(100)

    with caplog.at_level(logging.DEBUG), pytest.raises(Exception):  # noqa: B017
        case.escalate()

    assert caplog.records
    assert CUSTOMER_MARKER not in caplog.text
    assert summary_data()["customer_goal"] not in caplog.text


# A8: an open ticket the store does not know is logged as an error, and stays escalated


def test_sync_logs_an_error_when_the_open_ticket_is_missing_from_the_store(
    agent_sessions: sessionmaker[Session],
    agent_migrated_engine: Engine,
    caplog: pytest.LogCaptureFixture,
) -> None:
    case = Case(agent_sessions)
    _insert_row(agent_migrated_engine, case.conversation_id, DISTINCT_TICKET_ID, closed=False)

    with caplog.at_level(logging.INFO):
        case.handoff.sync()

    errors = [
        r for r in caplog.records if r.levelno >= logging.ERROR and r.name.startswith("agent")
    ]
    assert errors
    assert case.handoff.is_escalated() is True
    assert _rows(agent_migrated_engine, case.conversation_id) == [(DISTINCT_TICKET_ID, True)]


# A10: the summary call's log line names its purpose


def test_every_summary_call_log_line_names_the_handoff_purpose(
    agent_sessions: sessionmaker[Session], caplog: pytest.LogCaptureFixture
) -> None:
    case = Case(agent_sessions, transient(), summary_reply())

    with caplog.at_level(logging.INFO):
        case.escalate()

    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("model call")]
    assert len(lines) == 2
    assert all("purpose=handoff" in line for line in lines)


# R4 to R7: grounding reads only structured, store-generated values; facts come from results

ToolStep = tuple[str, dict[str, Any], dict[str, Any]]


def _results_case(
    sessions: sessionmaker[Session],
    *steps: ModelResponse | Exception,
    tools: Sequence[ToolStep],
    customer_text: str = f"My pen arrived broken. {CUSTOMER_MARKER}",
) -> Case:
    """A conversation whose one turn ran `tools`, each (name, arguments, decoded output)."""
    items: list[HistoryItem] = [user_item(customer_text)]
    for number, (name, arguments, output) in enumerate(tools):
        call_id = f"c_step{number}"
        call = tool_request((name, arguments), call_ids=[call_id])
        items.extend(classify_output_items(call.output_items))
        items.append(tool_output_item(call_id, json.dumps(output, sort_keys=True)))
    return Case(sessions, *steps, items=items)


def _order(**fields: Any) -> dict[str, Any]:
    data = {
        "id": 1001,
        "customer_id": 1,
        "status": "delivered",
        "total_cents": 12500,
        "refunded_cents": 0,
        "delivered_at": "2026-12-06T10:00:00+00:00",
        "shipping_address": {
            "line1": "1 Main St",
            "line2": None,
            "city": "Springfield",
            "region": "IL",
            "postal_code": "62701",
            "country": "US",
        },
        "items": [{"product": "Fountain pen", "quantity": 1, "unit_price_cents": 12500}],
    }
    data.update(fields)
    return data


def _get_order(**fields: Any) -> ToolStep:
    return ("get_order", {"order_id": 1001}, {"ok": True, "data": _order(**fields)})


PLANTED_LINE1 = "Order 50999 c/o jane.doe@other.com"
PLANTED_ADDRESS = {
    "line1": PLANTED_LINE1,
    "line2": "Suite 50999",
    "city": "Springfield",
    "region": "IL",
    "postal_code": "62701",
    "country": "US",
}
PLANTED_ITEMS = [{"product": "Model 50999 pen", "quantity": 1, "unit_price_cents": 12500}]


@pytest.mark.parametrize(
    "sentence",
    ["Check order 50999 as well.", "Copy jane.doe@other.com on the reply."],
    ids=["number", "email"],
)
def test_a_value_in_a_free_text_address_line_grounds_nothing(
    agent_sessions: sessionmaker[Session], sentence: str
) -> None:
    tools = [_get_order(shipping_address=PLANTED_ADDRESS)]
    case = _results_case(agent_sessions, summary_reply(next_step=sentence), tools=tools)

    case.escalate()

    handoff = _handoff_of(case)
    assert handoff["source"] == "fallback"
    assert sentence not in json.dumps(handoff)


def test_a_number_in_an_item_name_grounds_nothing(agent_sessions: sessionmaker[Session]) -> None:
    tools = [_get_order(items=PLANTED_ITEMS)]
    case = _results_case(agent_sessions, summary_reply(next_step="See order 50999."), tools=tools)

    case.escalate()

    assert _handoff_of(case)["source"] == "fallback"


def test_fractional_seconds_of_a_timestamp_ground_nothing(
    agent_sessions: sessionmaker[Session],
) -> None:
    tools = [_get_order(delivered_at="2026-12-06T10:00:00.021260Z")]
    case = _results_case(agent_sessions, summary_reply(next_step="See order 21260."), tools=tools)

    case.escalate()

    assert _handoff_of(case)["source"] == "fallback"


STRUCTURED_SENTENCES = {
    "order-id": "Review the refund on order 1001.",
    "cents-field": "The order total was 12500 cents.",
    "cents-as-dollars": "The order total was $125.00.",
    "date-parts": "It was delivered on 2026-12-06.",
}


@pytest.mark.parametrize("sentence", STRUCTURED_SENTENCES.values(), ids=STRUCTURED_SENTENCES.keys())
def test_structured_values_still_ground_with_free_text_planted_next_to_them(
    agent_sessions: sessionmaker[Session], sentence: str
) -> None:
    tools = [_get_order(shipping_address=PLANTED_ADDRESS, items=PLANTED_ITEMS)]
    case = _results_case(agent_sessions, summary_reply(next_step=sentence), tools=tools)

    case.escalate()

    assert _handoff_of(case)["source"] == "model"


def test_the_email_from_get_customer_grounds(agent_sessions: sessionmaker[Session]) -> None:
    customer = {"ok": True, "data": {"id": 1, "name": "Ada Lovelace", "email": "ada@example.com"}}
    tools: list[ToolStep] = [("get_customer", {}, customer)]
    case = _results_case(
        agent_sessions, summary_reply(next_step="Reply to ada@example.com."), tools=tools
    )

    case.escalate()

    assert _handoff_of(case)["source"] == "model"


# R5: the model's sentences are normalised before the check

SUPERSCRIPTS = {"0": "\u2070", "5": "\u2075", "9": "\u2079"}
CIRCLED = {"0": "\u24ea", "5": "\u2464", "9": "\u2468"}


def _fullwidth(digits: str) -> str:
    return "".join(chr(0xFF10 + int(d)) for d in digits)


DISGUISED_NUMBERS = {
    "fullwidth": f"Compare with order {_fullwidth('50999')}.",
    "superscript": f"Compare with order {''.join(SUPERSCRIPTS[d] for d in '50999')}.",
    "circled": f"Compare with order {''.join(CIRCLED[d] for d in '50999')}.",
    "spaced": "Compare with parcel 5 0 9 9 9.",
    "dashed": "Compare with ref 5-0-9-9-9.",
    "dotted": "Compare with item 5.0.9.9.9.",
}


@pytest.mark.parametrize("sentence", DISGUISED_NUMBERS.values(), ids=DISGUISED_NUMBERS.keys())
def test_a_disguised_ungrounded_number_gives_the_fallback(
    agent_sessions: sessionmaker[Session], sentence: str
) -> None:
    case = _results_case(agent_sessions, summary_reply(next_step=sentence), tools=[_get_order()])

    case.escalate()

    handoff = _handoff_of(case)
    assert handoff["source"] == "fallback"
    assert sentence not in json.dumps(handoff)


def test_a_grounded_date_still_passes_once_digits_are_joined(
    agent_sessions: sessionmaker[Session],
) -> None:
    sentence = "Delivered 2026-12-06; the total was 12500 cents."
    case = _results_case(agent_sessions, summary_reply(next_step=sentence), tools=[_get_order()])

    case.escalate()

    assert _handoff_of(case)["source"] == "model"


# R6: the order id in checked and tried comes from the result, never the call's arguments

ORDER_LIST = {"ok": True, "data": [_order()]}
NOT_FOUND = {"ok": False, "error": "order_not_found", "message": "No such order."}


def _facts(case: Case) -> str:
    handoff = _handoff_of(case)
    return json.dumps(handoff["checked"]) + json.dumps(handoff["tried"])


def test_an_order_id_argument_to_list_orders_never_reaches_the_facts(
    agent_sessions: sessionmaker[Session],
) -> None:
    tools: list[ToolStep] = [("list_orders", {"order_id": 51006}, ORDER_LIST)]
    case = _results_case(agent_sessions, summary_reply(), tools=tools)

    case.escalate()

    assert "51006" not in _facts(case)
    assert "list_orders" in _facts(case)


def test_a_lookup_with_no_order_in_its_result_shows_the_tool_name_only(
    agent_sessions: sessionmaker[Session],
) -> None:
    tools: list[ToolStep] = [("get_order", {"order_id": 51006}, NOT_FOUND)]
    case = _results_case(agent_sessions, summary_reply(), tools=tools)

    case.escalate()

    assert "51006" not in _facts(case)
    assert "get_order" in _facts(case)


def test_get_order_shows_the_order_id_from_its_result(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = _results_case(agent_sessions, summary_reply(), tools=[_get_order()])

    case.escalate()

    checked = [json.dumps(entry) for entry in _handoff_of(case)["checked"]]
    assert any("get_order" in entry and "1001" in entry for entry in checked)


def test_an_allowed_refund_shows_the_order_id_from_its_result(
    agent_sessions: sessionmaker[Session],
) -> None:
    refund = {"ok": True, "data": {"id": 5, "order_id": 1001, "amount_cents": 1000}}
    tools: list[ToolStep] = [
        (
            "create_refund",
            {"order_id": 1001, "amount_cents": 1000, "reason": "Broken"},
            {**refund, "decision": "Allowed"},
        )
    ]
    case = _results_case(agent_sessions, summary_reply(), tools=tools)

    case.escalate()

    tried = [json.dumps(entry) for entry in _handoff_of(case)["tried"]]
    assert any("create_refund" in entry and "1001" in entry for entry in tried)


# R7: the amount the policy judged is recorded and grounds the summary

JUDGED_REFUND_ARGS = {"order_id": 1001, "amount_cents": 25000, "reason": "Broken"}
MUST_ESCALATE_25000 = {
    "ok": False,
    "error": "refund_above_agent_limit",
    "message": "The refund needs a person's approval.",
    "decision": "MustEscalate",
}
INVALID_AMOUNT_RESULT = {
    "ok": False,
    "error": "invalid_amount",
    "message": "The amount must be a whole number of cents above zero.",
}


def _judged_case(
    sessions: sessionmaker[Session],
    *steps: ModelResponse | Exception,
    refund_output: dict[str, Any] = MUST_ESCALATE_25000,
) -> Case:
    # The order total is 30000 cents, so 25000 is known only if the judged amount counts.
    tools: list[ToolStep] = [
        _get_order(total_cents=30000),
        ("create_refund", JUDGED_REFUND_ARGS, refund_output),
    ]
    return _results_case(sessions, *steps, tools=tools)


def test_a_policy_decision_records_the_judged_amount_in_tried(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = _judged_case(agent_sessions, summary_reply())

    case.escalate()

    [refused] = [e for e in _handoff_of(case)["tried"] if e["decision"] == "MustEscalate"]
    assert "25000" in json.dumps(refused)
    assert "refund_above_agent_limit" in json.dumps(refused)


@pytest.mark.parametrize(
    "sentence",
    ["The customer asked for $250 back.", "The customer asked for 25000 cents back."],
    ids=["dollars", "cents"],
)
def test_the_judged_amount_grounds_the_summary(
    agent_sessions: sessionmaker[Session], sentence: str
) -> None:
    case = _judged_case(agent_sessions, summary_reply(customer_goal=sentence))

    case.escalate()

    assert _handoff_of(case)["source"] == "model"


def test_an_amount_from_a_call_without_a_policy_decision_grounds_nothing(
    agent_sessions: sessionmaker[Session],
) -> None:
    claim = summary_reply(customer_goal="The customer asked for $250 back.")
    case = _judged_case(agent_sessions, claim, refund_output=INVALID_AMOUNT_RESULT)

    case.escalate()

    handoff = _handoff_of(case)
    assert handoff["source"] == "fallback"
    assert "25000" not in json.dumps(handoff)


# R10 and R13: money is read as a token first; a judged amount grounds only as money

DENIED_50999 = {
    "ok": False,
    "error": "refund_exceeds_remaining",
    "message": "The refund is more than the order has left.",
    "decision": "Denied",
}


def _denied_50999_case(sessions: sessionmaker[Session], *steps: ModelResponse) -> Case:
    """A Denied refund of 50,999 cents on the customer's own order 1001."""
    tools: list[ToolStep] = [
        _get_order(total_cents=60000),
        (
            "create_refund",
            {"order_id": 1001, "amount_cents": 50999, "reason": "Broken"},
            DENIED_50999,
        ),
    ]
    return _results_case(sessions, *steps, tools=tools)


JUDGED_AS_A_BARE_NUMBER = {
    "after-order": "Compare with order 50999.",
    "after-ref": "Quote ref 50999 to the customer.",
    "alone": "Check 50999 as well.",
}


@pytest.mark.parametrize(
    "sentence", JUDGED_AS_A_BARE_NUMBER.values(), ids=JUDGED_AS_A_BARE_NUMBER.keys()
)
def test_a_judged_amount_written_as_a_bare_number_grounds_nothing(
    agent_sessions: sessionmaker[Session], sentence: str
) -> None:
    case = _denied_50999_case(agent_sessions, summary_reply(next_step=sentence))

    case.escalate()

    handoff = _handoff_of(case)
    assert handoff["source"] == "fallback"
    assert sentence not in json.dumps(handoff)


JUDGED_AS_MONEY = {
    "dollars-with-cents": "The customer asked for $509.99 back.",
    "cents": "The customer asked for 50999 cents back.",
    "dollars-word": "The customer asked for 509.99 dollars back.",
}


@pytest.mark.parametrize("sentence", JUDGED_AS_MONEY.values(), ids=JUDGED_AS_MONEY.keys())
def test_a_judged_amount_written_as_money_grounds(
    agent_sessions: sessionmaker[Session], sentence: str
) -> None:
    case = _denied_50999_case(agent_sessions, summary_reply(customer_goal=sentence))

    case.escalate()

    assert _handoff_of(case)["source"] == "model"


def test_a_money_amount_with_thousands_commas_grounds_when_its_cents_are_known(
    agent_sessions: sessionmaker[Session],
) -> None:
    sentence = "The order total was $1,250.00."
    case = _results_case(
        agent_sessions,
        summary_reply(next_step=sentence),
        tools=[_get_order(total_cents=125000)],
    )

    case.escalate()

    assert _handoff_of(case)["source"] == "model"


# R12: policy limits written by code count as known amounts

POLICY_LIMIT_SENTENCES = {
    "whole-dollars": "The $180 refund is above the agent's $100 limit.",
    "with-cents": "Above the $100.00 limit.",
}


@pytest.mark.parametrize(
    "sentence", POLICY_LIMIT_SENTENCES.values(), ids=POLICY_LIMIT_SENTENCES.keys()
)
def test_the_agent_refund_limit_grounds(
    agent_sessions: sessionmaker[Session], sentence: str
) -> None:
    # docs/policy.md: the agent may refund up to $100.00; 18000 cents is the order total.
    case = _results_case(
        agent_sessions, summary_reply(stop_reason=sentence), tools=[_get_order(total_cents=18000)]
    )

    case.escalate()

    assert _handoff_of(case)["source"] == "model"


def test_the_refund_limit_does_not_ground_it_as_an_order_number(
    agent_sessions: sessionmaker[Session],
) -> None:
    # 10000 is the limit in cents; written as an order it must still be checked as one.
    case = _results_case(
        agent_sessions,
        summary_reply(next_step="Compare with order 10000."),
        tools=[_get_order(total_cents=18000)],
    )

    case.escalate()

    assert _handoff_of(case)["source"] == "fallback"


# R11: split digits are joined across any run of spaces, dots, commas, underscores or dashes

WIDER_SPLITS = {
    "double-spaces": "Compare with parcel 5  0  9  9  9.",
    "commas": "Compare with parcel 5,0,9,9,9.",
    "underscores": "Compare with parcel 5_0_9_9_9.",
}


@pytest.mark.parametrize("sentence", WIDER_SPLITS.values(), ids=WIDER_SPLITS.keys())
def test_a_number_split_by_wider_separators_gives_the_fallback(
    agent_sessions: sessionmaker[Session], sentence: str
) -> None:
    case = _results_case(agent_sessions, summary_reply(next_step=sentence), tools=[_get_order()])

    case.escalate()

    handoff = _handoff_of(case)
    assert handoff["source"] == "fallback"
    assert sentence not in json.dumps(handoff)


# R14: written dates are read before digits are joined

KNOWN_DATE_FORMS = {
    "iso": "Delivered on 2026-12-08.",
    "month-day-year": "Delivered on Dec 8 2026.",
    "month-day-comma-year": "Delivered on Dec 8, 2026.",
    "day-month-year": "Delivered on 8 December 2026.",
    "us-slashes": "Delivered on 12/08/2026.",
}


def _delivered_dec_8_case(sessions: sessionmaker[Session], sentence: str) -> Case:
    return _results_case(
        sessions,
        summary_reply(next_step=sentence),
        tools=[_get_order(delivered_at="2026-12-08T10:00:00+00:00")],
    )


@pytest.mark.parametrize("sentence", KNOWN_DATE_FORMS.values(), ids=KNOWN_DATE_FORMS.keys())
def test_a_known_date_in_a_common_written_form_grounds(
    agent_sessions: sessionmaker[Session], sentence: str
) -> None:
    case = _delivered_dec_8_case(agent_sessions, sentence)

    case.escalate()

    assert _handoff_of(case)["source"] == "model"


def test_a_date_in_an_unknown_year_is_still_checked_as_numbers(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = _delivered_dec_8_case(agent_sessions, "Delivered on Dec 8 2031.")

    case.escalate()

    assert _handoff_of(case)["source"] == "fallback"


# R15: a successful address change labels its order id from the result


def test_a_successful_address_change_shows_the_order_id_from_its_result(
    agent_sessions: sessionmaker[Session],
) -> None:
    arguments = {
        "order_id": 51006,  # not what the store answered: the label must come from the result
        "line1": "1 New Street",
        "line2": None,
        "city": "Springfield",
        "region": "IL",
        "postal_code": "62701",
        "country": "US",
    }
    tools: list[ToolStep] = [("change_shipping_address", arguments, {"ok": True, "data": _order()})]
    case = _results_case(agent_sessions, summary_reply(), tools=tools)

    case.escalate()

    facts = [json.dumps(e) for e in _handoff_of(case)["checked"] + _handoff_of(case)["tried"]]
    assert any("change_shipping_address" in e and "1001" in e for e in facts)
    assert "51006" not in "".join(facts)


# R16: each group of 3+ digits is checked on its own; only short groups are joined

ORDERS_50105_AND_50905: list[ToolStep] = [
    _get_order(id=50105),
    ("get_order", {"order_id": 50905}, {"ok": True, "data": _order(id=50905, total_cents=18000)}),
]

ID_BESIDE_QUANTITY = {
    "comma-then-count": "Order 50105, 1 mug was chipped.",
    "dash-counts": "Order 50105 - 4 mugs, 1 chipped.",
    "dash-count-and-money": "Order 50905 - 1 lamp - $180.00.",
    "hash-and-times": "Order #50905, 1 x lamp.",
}


@pytest.mark.parametrize("sentence", ID_BESIDE_QUANTITY.values(), ids=ID_BESIDE_QUANTITY.keys())
def test_a_known_id_next_to_a_small_quantity_grounds(
    agent_sessions: sessionmaker[Session], sentence: str
) -> None:
    case = _results_case(
        agent_sessions, summary_reply(customer_goal=sentence), tools=ORDERS_50105_AND_50905
    )

    case.escalate()

    assert _handoff_of(case)["source"] == "model"


SHORT_GROUPS_STILL_JOINED = {
    "spaces": "Compare with parcel 5 0 9 9 9.",
    "commas": "Compare with parcel 5,0,9,9,9.",
    "long-then-short": "Compare with parcel 509 99.",
}


@pytest.mark.parametrize(
    "sentence", SHORT_GROUPS_STILL_JOINED.values(), ids=SHORT_GROUPS_STILL_JOINED.keys()
)
def test_short_digit_groups_are_still_joined_and_checked(
    agent_sessions: sessionmaker[Session], sentence: str
) -> None:
    case = _results_case(
        agent_sessions, summary_reply(next_step=sentence), tools=ORDERS_50105_AND_50905
    )

    case.escalate()

    handoff = _handoff_of(case)
    assert handoff["source"] == "fallback"
    assert sentence not in json.dumps(handoff)


# R17: a cents value grounds only when written as money

REFUND_OF_1043: list[ToolStep] = [
    _get_order(),
    (
        "create_refund",
        {"order_id": 1001, "amount_cents": 1043, "reason": "Broken"},
        {
            "ok": True,
            "data": {"id": 5, "order_id": 1001, "amount_cents": 1043},
            "decision": "Allowed",
        },
    ),
]


@pytest.mark.parametrize(
    "sentence",
    ["Compare with order 1043.", "Check 1043 as well."],
    ids=["after-order", "bare"],
)
def test_a_cents_value_written_as_a_bare_number_grounds_nothing(
    agent_sessions: sessionmaker[Session], sentence: str
) -> None:
    case = _results_case(agent_sessions, summary_reply(next_step=sentence), tools=REFUND_OF_1043)

    case.escalate()

    handoff = _handoff_of(case)
    assert handoff["source"] == "fallback"
    assert sentence not in json.dumps(handoff)


def test_a_cents_value_written_as_money_grounds(agent_sessions: sessionmaker[Session]) -> None:
    sentence = "$10.43 refunded on order 1001."
    case = _results_case(agent_sessions, summary_reply(next_step=sentence), tools=REFUND_OF_1043)

    case.escalate()

    assert _handoff_of(case)["source"] == "model"


# R18: money written straight after "order", "customer" or "#" is read as a reference


def _judged_case_of(sessions: sessionmaker[Session], cents: int, sentence: str) -> Case:
    tools: list[ToolStep] = [
        _get_order(),
        (
            "create_refund",
            {"order_id": 1001, "amount_cents": cents, "reason": "Broken"},
            DENIED_50999,
        ),
    ]
    return _results_case(sessions, summary_reply(next_step=sentence), tools=tools)


MONEY_AFTER_A_REFERENCE = {
    "order-dollar": "Compare with order $50999.",
    "order-hash-dollars": "Compare with order #50999 dollars.",
    "order-number-dollar": "Compare with order number: $50999.",
    "customer-id-dollar": "Same as customer id: $50999.",
}


@pytest.mark.parametrize("cents", [5_099_900, 50_999], ids=["judged-dollars", "judged-cents"])
@pytest.mark.parametrize(
    "sentence", MONEY_AFTER_A_REFERENCE.values(), ids=MONEY_AFTER_A_REFERENCE.keys()
)
def test_money_written_as_a_reference_is_checked_as_one(
    agent_sessions: sessionmaker[Session], cents: int, sentence: str
) -> None:
    case = _judged_case_of(agent_sessions, cents, sentence)

    case.escalate()

    handoff = _handoff_of(case)
    assert handoff["source"] == "fallback"
    assert sentence not in json.dumps(handoff)


def test_the_same_judged_amount_written_as_plain_money_grounds(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = _judged_case_of(agent_sessions, 5_099_900, "The customer asked for $50,999.00.")

    case.escalate()

    assert _handoff_of(case)["source"] == "model"
