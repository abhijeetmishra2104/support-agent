"""ConversationHandoff: one ticket per conversation, with a checked summary (AC1, AC2, AC5,
AC7, AC8).

These run against the real agent database, where the open-ticket row lives, with a fake
store and a scripted model. The summary call sees only this conversation; its answer must
pass the schema and the other-customer check, or the ticket gets the code-written fallback.
A second escalation adds a note instead of a ticket, and the database itself allows at most
one open ticket row per conversation.
"""

import json
import threading
from collections.abc import Sequence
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

REASON = "refund_above_agent_limit"
ORDER_OUTPUT = json.dumps({"ok": True, "data": {"id": 1001, "status": "delivered"}})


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
    arguments = json.dumps({"reason": REASON, "order_id": 1001})
    return [function_call_item("c_escalate", "escalate_to_human", arguments)]


class Case:
    """A conversation for customer 1 with one saved turn, ready to escalate."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        *steps: ModelResponse | Exception,
        store: FakeStore | None = None,
        customer_text: str = f"My pen arrived broken, I want $150 back. {CUSTOMER_MARKER}",
    ) -> None:
        self.sessions = sessions
        self.store = store if store is not None else default_store()
        self.model = ScriptedModel(steps)
        self.conversation_id = _conversation(sessions)
        _save_turn(sessions, self.conversation_id, customer_text)
        self.handoff = _handoff(sessions, self.conversation_id, self.store, self.model)

    def escalate(
        self, request: EscalationRequest | None = None, pending: Sequence[dict[str, Any]] = ()
    ) -> EscalationResult:
        return self.handoff.escalate(request or _request(), pending)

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
    "other-order-id": {"order_id": 1007},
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


def test_when_the_check_cannot_read_the_customers_orders_an_order_reference_falls_back(
    agent_sessions: sessionmaker[Session],
) -> None:
    store = default_store()
    store.failures["list_orders"] = "connect"
    case = Case(agent_sessions, summary_reply(), store=store)

    result = case.escalate()

    assert result.action == "created"
    assert case.only_ticket_post()["handoff"]["source"] == "fallback"


def test_a_reason_naming_another_customers_order_is_replaced_by_the_trigger(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = Case(agent_sessions, summary_reply())

    case.escalate(_request(reason="also asked about order 1007"))

    assert case.only_ticket_post()["reason"] == "model_requested"


def test_a_clean_reason_is_kept(agent_sessions: sessionmaker[Session]) -> None:
    case = Case(agent_sessions, summary_reply())

    case.escalate(_request(reason="customer asked for a human"))

    assert case.only_ticket_post()["reason"] == "customer asked for a human"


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

    second = case.escalate(_request(reason="customer asked again"))

    assert second == EscalationResult(ticket_id=first.ticket_id, action="noted")
    assert len(case.ticket_posts()) == 1
    assert case.store.posts_to(f"/tickets/{first.ticket_id}/notes") == [
        {"body": "Escalated again (model_requested): customer asked again"}
    ]
    assert _rows(agent_migrated_engine, case.conversation_id) == [(first.ticket_id, True)]


def test_a_second_escalation_makes_no_summary_call(agent_sessions: sessionmaker[Session]) -> None:
    case = Case(agent_sessions, summary_reply())
    case.escalate()

    case.escalate(_request(reason="customer asked again"))

    assert len(case.model.requests) == 1


def test_an_automatic_trigger_on_an_escalated_conversation_adds_a_note(
    agent_sessions: sessionmaker[Session],
) -> None:
    case = Case(agent_sessions, summary_reply())
    first = case.escalate()

    result = case.escalate(_request("round_limit", reason="round_limit", order_id=None))

    assert result.action == "noted"
    [note] = case.store.posts_to(f"/tickets/{first.ticket_id}/notes")
    assert note["body"].startswith("Escalated again (round_limit)")


def test_a_note_refused_because_the_ticket_closed_opens_a_new_ticket(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    case = Case(agent_sessions, summary_reply(), summary_reply())
    first = case.escalate()
    case.store.close_ticket(first.ticket_id)  # closed in the store, not yet seen by the agent

    second = case.escalate(_request(reason="customer asked again"))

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
    assert len(store.posts_to(f"/tickets/{results[0].ticket_id}/notes")) == 1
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
