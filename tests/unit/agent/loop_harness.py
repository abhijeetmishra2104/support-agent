"""A one-conversation loop harness for the escalation-in-code tests (feature 15).

The same pattern as the Harness in test_loop_escalation.py: a scripted model, a fake store,
an in-memory recorder and a fake escalator, kept across turns as one conversation's are.
The tool clock is fixed at FAKE_NOW, so "delivered 40 days ago" means the same thing on
every run.

Agent modules are imported inside functions, as in tests/agent_fakes.py, so a missing name
fails the tests that use it rather than the import of this helper.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from tests.agent_fakes import (
    FAKE_NOW,
    REFUND_REQUEST,
    FakeEscalator,
    FakeStore,
    InMemoryRecorder,
    RecordingSleep,
    ScriptedModel,
    StepClock,
    customer_body,
    order_body,
    refund_body,
    tool_context,
)

if TYPE_CHECKING:
    from agent.llm import ModelRequest, ModelResponse
    from agent.loop import ReplyEvent, TurnEvent
    from agent.tools.base import MemoryAccess, MemoryNote

INSTRUCTIONS = "You are the store's support agent. Today is 2026-12-11."

# Customer 1's orders, by what the policy makes of a refund on each.
LARGE_ORDER = 1001  # $300.00, delivered 5 days ago: a refund above $100 must escalate
SHIPPED_ORDER = 1002  # $249.99, shipped: no refund, no address change
SMALL_ORDER = 1003  # $45.00, delivered 5 days ago: never covered by the split rule
OLD_ORDER = 1004  # $250.00, delivered 40 days ago: outside the refund window
CANCELLED_ORDER = 1005  # $300.00, cancelled: refunds denied
OTHER_CUSTOMERS_ORDER = 1007  # customer 2's $80.00 order


def policy_store(*, two_recent_agent_refunds: bool = False) -> FakeStore:
    """Customer 1 with the orders above, and customer 2 with one order. With
    `two_recent_agent_refunds`, customer 1 already had two agent refunds in the last 30
    days, so a third must escalate."""
    refunds = (
        [
            refund_body(1, SMALL_ORDER, 500, approved_by="agent", days_ago=2),
            refund_body(2, SMALL_ORDER, 500, approved_by="agent", days_ago=9),
        ]
        if two_recent_agent_refunds
        else []
    )
    store = FakeStore(
        customers=[
            customer_body(1, "Ada Lovelace", "ada@example.com"),
            customer_body(2, "Grace Hopper", "grace@example.com"),
        ],
        orders=[
            order_body(LARGE_ORDER, 1, product="Espresso machine", total_cents=30_000),
            order_body(
                SHIPPED_ORDER, 1, product="Headphones", total_cents=24_999, status="shipped"
            ),
            order_body(
                SMALL_ORDER,
                1,
                product="Fountain pen",
                total_cents=4500,
                refunded_cents=1000 if two_recent_agent_refunds else 0,
            ),
            order_body(
                OLD_ORDER, 1, product="Desk lamp", total_cents=25_000, delivered_days_ago=40
            ),
            order_body(CANCELLED_ORDER, 1, product="Sofa", total_cents=30_000, status="cancelled"),
            order_body(OTHER_CUSTOMERS_ORDER, 2, product="Speaker", total_cents=8000),
        ],
        refunds=refunds,
    )
    return store


def refund(order_id: int, amount_cents: int, reason: str = "Arrived damaged") -> dict[str, Any]:
    return {"order_id": order_id, "amount_cents": amount_cents, "reason": reason}


class Harness:
    """Turns of one conversation for customer 1."""

    def __init__(
        self,
        *steps: ModelResponse | Exception,
        escalator: FakeEscalator | None = None,
        store: FakeStore | None = None,
        memory: MemoryAccess | None = None,
        refund_answers: Sequence[ModelResponse | Exception] = (),
    ) -> None:
        self.memory = memory
        self.model = ScriptedModel(steps, refund_answers=refund_answers)
        self.store = store if store is not None else policy_store()
        self.escalator = escalator if escalator is not None else FakeEscalator()
        self.recorder = InMemoryRecorder()
        self.sleep = RecordingSleep()

    def run(
        self,
        user_text: str,
        history: Sequence[dict[str, Any]] = (),
        *,
        context_items: Sequence[dict[str, Any]] = (),
        context_notes: Sequence[MemoryNote] = (),
        context_tokens: int = 0,
    ) -> list[TurnEvent]:
        """`context_tokens` 0 leaves the keyword out, so the loop's own default applies."""
        from agent.loop import run_turn

        context = tool_context(
            1,
            self.store.transport,
            now=FAKE_NOW,
            escalator=self.escalator,
            memory=self.memory,
        )
        turn = functools.partial(
            run_turn,
            model=self.model,
            tool_context=context,
            instructions=INSTRUCTIONS,
            history=list(history),
            user_text=user_text,
            recorder=self.recorder,
            sleep=self.sleep,
            clock=StepClock(),
            context_items=context_items,
            context_notes=context_notes,
        )
        return list(turn(context_tokens=context_tokens) if context_tokens else turn())

    def history(self) -> list[dict[str, Any]]:
        """What the next turn loads: every saved item, in order."""
        return [item.item for item in self.recorder.items]

    def next_turn(self, user_text: str, *steps: ModelResponse | Exception) -> list[TurnEvent]:
        history = self.history()
        self.model.extend(steps)
        return self.run(user_text, history)

    def triggers(self) -> list[str]:
        return [request.trigger for request in self.escalator.requests]

    def calls(self) -> int:
        return len(self.model.requests)

    def refund_requests(self) -> list[ModelRequest]:
        """The calls that asked the model to read a refund request."""
        return [
            r for r in self.model.requests if (r.text_format or {}).get("name") == REFUND_REQUEST
        ]

    def recorded_text(self) -> str:
        return json.dumps([item.item for item in self.recorder.items])

    def refund_posts(self) -> list[Any]:
        return [w for w in self.store.writes if w.path.endswith("/refunds")]


def handed_off() -> str:
    """The reply after a failure handoff (model_failure, tool_failures, round_limit)."""
    from agent.loop import HANDED_OFF_MESSAGE

    return HANDED_OFF_MESSAGE


def policy_handed_off() -> str:
    """The reply when code opens the ticket because policy requires a person (feature 18)."""
    from agent.loop import POLICY_HANDOFF_MESSAGE

    return POLICY_HANDOFF_MESSAGE


def human_handed_off() -> str:
    """The reply when code opens the ticket because the customer asked for a person."""
    from agent.loop import HUMAN_REQUEST_HANDOFF_MESSAGE

    return HUMAN_REQUEST_HANDOFF_MESSAGE


def tool_failure_message() -> str:
    from agent.loop import TOOL_FAILURE_MESSAGE

    return TOOL_FAILURE_MESSAGE


def last_reply(events: Sequence[TurnEvent]) -> ReplyEvent:
    from agent.loop import ReplyEvent

    last = events[-1]
    assert isinstance(last, ReplyEvent), events
    return last


def results(events: Sequence[TurnEvent]) -> list[tuple[str, str, str | None]]:
    from agent.loop import ToolResultEvent

    return [(e.call_id, e.name, e.error) for e in events if isinstance(e, ToolResultEvent)]


class EscalatedOutsideWrites(FakeEscalator):
    """Not escalated while a write tool checks, escalated whenever anything else asks: as if
    another conversation's ticket was opened between the refund and the loop's check."""

    def __init__(self) -> None:
        super().__init__()
        self._in_guard = False

    @contextmanager
    def write_guard(self) -> Iterator[bool]:
        self._in_guard = True
        try:
            with super().write_guard() as escalated:
                yield escalated
        finally:
            self._in_guard = False

    def is_escalated(self) -> bool:
        self.is_escalated_calls += 1
        return not self._in_guard


class CheckFailsAfterWrites(FakeEscalator):
    """The escalated-state check works for the write tools, then fails for every later
    caller: the database goes away after the refund was refused."""

    def __init__(self) -> None:
        super().__init__()
        self._writes_done = False

    @contextmanager
    def write_guard(self) -> Iterator[bool]:
        with super().write_guard() as escalated:
            yield escalated
        self._writes_done = True

    def is_escalated(self) -> bool:
        if self._writes_done:
            raise RuntimeError("database gone on 10.0.0.5")
        return super().is_escalated()
