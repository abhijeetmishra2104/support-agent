"""A write and an escalation in the same conversation never overlap (review fix A6).

A write tool checks that the conversation is not escalated, then writes. Without a lock, an
escalation could open a ticket between the check and the write, and the agent would change
an order a person already has. The write tool therefore holds the conversation row lock
(SELECT ... FOR UPDATE) from its check to the end of its store write, the same lock an
escalation holds while it opens the ticket, so one always waits for the other.

Real agent database, real ConversationHandoff, fake store. The store holds one request at a
gate so the other side can be started while the first is still in progress.
"""

import json
import threading
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import httpx2
import pytest
from sqlalchemy.orm import Session, sessionmaker

from agent.conversations import DbTurnRecorder, create_conversation
from agent.llm import user_item
from agent.tools import run_tool
from agent.tools.base import EscalationRequest, EscalationResult, ToolContext, ToolResult
from tests.agent_fakes import (
    FAKE_NOW,
    FakeStore,
    RecordingSleep,
    ScriptedModel,
    StepClock,
    default_store,
    store_client,
)

if TYPE_CHECKING:
    from agent.handoff import ConversationHandoff

REFUND = {"order_id": 1001, "amount_cents": 1000, "reason": "Arrived damaged"}
REFUND_PATH = "/orders/1001/refunds"
# How long the other side is given to get past the lock if nothing stops it.
OVERLAP_WINDOW_S = 1.0
GATE_TIMEOUT_S = 15.0
# An automatic trigger that makes no summary call, so no model is needed.
ESCALATION = EscalationRequest(trigger="model_failure", reason="model_failure", order_id=None)


class GatedStore:
    """A FakeStore whose first POST to one path waits at a gate until released."""

    def __init__(self, store: FakeStore, gated_path: str) -> None:
        self.store = store
        self.gated_path = gated_path
        self.arrived = threading.Event()
        self.release = threading.Event()
        self.transport = httpx2.MockTransport(self._handle)

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        if (request.method, request.url.path) == ("POST", self.gated_path) and not (
            self.arrived.is_set()
        ):
            self.arrived.set()
            assert self.release.wait(GATE_TIMEOUT_S), "the gate was never released"
        return self.store.transport.handle_request(request)


def _conversation(sessions: sessionmaker[Session]) -> int:
    with sessions.begin() as session:
        conversation_id: int = create_conversation(session, 1).id
    DbTurnRecorder(sessions, conversation_id).add_items([user_item("Refund my pen, please.")])
    return conversation_id


def _handoff(
    sessions: sessionmaker[Session], conversation_id: int, gated: GatedStore
) -> "ConversationHandoff":
    from agent.handoff import ConversationHandoff

    return ConversationHandoff(
        sessions=sessions,
        conversation_id=conversation_id,
        customer_id=1,
        store=store_client(gated.transport),
        model=ScriptedModel([]),
        sleep=RecordingSleep(),
        clock=StepClock(),
    )


def _refund(handoff: "ConversationHandoff", gated: GatedStore) -> ToolResult:
    context = ToolContext(
        customer_id=1, store=store_client(gated.transport), now=lambda: FAKE_NOW, escalator=handoff
    )
    return run_tool("create_refund", json.dumps(REFUND), context)


@pytest.fixture
def pool() -> Iterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor(max_workers=2) as executor:
        yield executor


def _wait_for(event: threading.Event) -> None:
    assert event.wait(GATE_TIMEOUT_S), "the gated request never reached the store"


def test_an_escalation_waits_while_a_refund_is_being_written(
    agent_sessions: sessionmaker[Session], pool: ThreadPoolExecutor
) -> None:
    gated = GatedStore(default_store(), REFUND_PATH)
    conversation_id = _conversation(agent_sessions)
    refund_side = _handoff(agent_sessions, conversation_id, gated)
    escalate_side = _handoff(agent_sessions, conversation_id, gated)

    refund: Future[ToolResult] = pool.submit(_refund, refund_side, gated)
    _wait_for(gated.arrived)  # the refund is past its check and inside its store write
    escalation: Future[EscalationResult] = pool.submit(escalate_side.escalate, ESCALATION, ())
    overlapped = not _still_running(escalation)
    tickets_during_write = len(gated.store.posts_to("/tickets"))
    gated.release.set()

    assert refund.result(timeout=GATE_TIMEOUT_S).ok is True
    assert escalation.result(timeout=GATE_TIMEOUT_S).action == "created"
    assert not overlapped
    assert tickets_during_write == 0


def test_a_refund_waiting_for_an_escalation_then_answers_case_with_human(
    agent_sessions: sessionmaker[Session], pool: ThreadPoolExecutor
) -> None:
    from agent.tools.base import CASE_WITH_HUMAN

    gated = GatedStore(default_store(), "/tickets")
    conversation_id = _conversation(agent_sessions)
    escalate_side = _handoff(agent_sessions, conversation_id, gated)
    refund_side = _handoff(agent_sessions, conversation_id, gated)

    escalation: Future[EscalationResult] = pool.submit(escalate_side.escalate, ESCALATION, ())
    _wait_for(gated.arrived)  # the escalation holds the lock and is opening the ticket
    refund: Future[ToolResult] = pool.submit(_refund, refund_side, gated)
    overlapped = not _still_running(refund)
    refunds_during_escalation = len(gated.store.posts_to(REFUND_PATH))
    gated.release.set()

    assert escalation.result(timeout=GATE_TIMEOUT_S).action == "created"
    assert refund.result(timeout=GATE_TIMEOUT_S) == CASE_WITH_HUMAN
    assert not overlapped
    assert refunds_during_escalation == 0
    assert gated.store.posts_to(REFUND_PATH) == []


def test_a_refund_with_no_escalation_running_is_written(
    agent_sessions: sessionmaker[Session],
) -> None:
    store = default_store()
    gated = GatedStore(store, "/never-gated")
    conversation_id = _conversation(agent_sessions)

    result = _refund(_handoff(agent_sessions, conversation_id, gated), gated)

    assert result.ok is True
    assert len(store.posts_to(REFUND_PATH)) == 1


def _still_running(future: "Future[Any]") -> bool:
    """True if `future` is still blocked after the overlap window."""
    try:
        future.result(timeout=OVERLAP_WINDOW_S)
    except TimeoutError:
        return True
    return False
