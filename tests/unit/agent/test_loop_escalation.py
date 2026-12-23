"""Automatic escalation in the loop (AC3), and escalation inside a turn blocking writes (AC4).

The agent escalates on its own when the same tool fails twice in a conversation, when the
loop reaches its round limit, and when the model API fails after retries. A failure here
means a `store_unavailable` or `tool_failed` result only: policy decisions, bad arguments,
"case with a human" and escalate_to_human itself never count. The customer is told a person
will follow up only when a ticket was really created or noted.

The escalator is a fake, so these tests see exactly what the loop asked for; the real one
is tested against a database in tests/integration/agent/test_conversation_handoff.py.
"""

import json
import logging
from collections.abc import Sequence
from typing import Any, get_args

import pytest

from agent.llm import HistoryItem, ModelResponse, assistant_item
from agent.loop import (
    FAILURE_MESSAGE,
    LIMIT_MESSAGE,
    MAX_TOOL_ROUNDS,
    ReplyEvent,
    ToolCallEvent,
    ToolResultEvent,
    TurnEvent,
    run_turn,
)
from agent.tools.store_client import StoreUnavailable
from tests.agent_fakes import (
    FakeEscalator,
    FakeStore,
    InMemoryRecorder,
    RecordingSleep,
    RouteName,
    ScriptedModel,
    StepClock,
    customer_body,
    order_body,
    permanent,
    text_reply,
    tool_context,
    tool_request,
    transient,
)

INSTRUCTIONS = "You are the store's support agent. Today is 2026-12-11."
QUESTION = "Please refund $10 on order 1001."
REFUND = {"order_id": 1001, "amount_cents": 1000, "reason": "Arrived damaged"}
BIG_REFUND = {"order_id": 1003, "amount_cents": 15_000, "reason": "Arrived damaged"}
SHIPPED_ADDRESS_CHANGE = {
    "order_id": 1002,
    "line1": "1 New Street",
    "line2": None,
    "city": "Springfield",
    "region": "IL",
    "postal_code": "62701",
    "country": "US",
}
ESCALATE = {"reason_code": "customer_requested_human", "order_id": None}
NOT_RUN = {"ok": False, "error": "not_run", "message": "The tool call was not run."}


def _store() -> FakeStore:
    """Customer 1 with a $45 delivered order, a shipped order and a $300 delivered order."""
    return FakeStore(
        customers=[customer_body(1, "Ada Lovelace", "ada@example.com")],
        orders=[
            order_body(1001, 1, product="Fountain pen", total_cents=4500),
            order_body(1002, 1, product="Headphones", total_cents=24_999, status="shipped"),
            order_body(1003, 1, product="Desk lamp", total_cents=30_000),
        ],
    )


class Harness:
    """A turn with a scripted model, a fake store, an in-memory recorder and a fake escalator.

    The store, recorder and escalator are kept across turns, as one conversation's are.
    """

    def __init__(
        self,
        *steps: ModelResponse | Exception,
        escalator: FakeEscalator | None = None,
        failing: Sequence[RouteName] = (),
    ) -> None:
        self.model = ScriptedModel(steps)
        self.store = _store()
        for route in failing:
            self.store.failures[route] = "connect"
        self.escalator = escalator if escalator is not None else FakeEscalator()
        self.recorder = InMemoryRecorder()
        self.sleep = RecordingSleep()

    def run(
        self, user_text: str = QUESTION, history: Sequence[dict[str, Any]] = ()
    ) -> list[TurnEvent]:
        context = tool_context(1, self.store.transport, escalator=self.escalator)
        return list(
            run_turn(
                model=self.model,
                tool_context=context,
                instructions=INSTRUCTIONS,
                history=list(history),
                user_text=user_text,
                recorder=self.recorder,
                sleep=self.sleep,
                clock=StepClock(),
            )
        )

    def history(self) -> list[dict[str, Any]]:
        """What the next turn loads: every saved item, in order."""
        return [item.item for item in self.recorder.items]

    def next_turn(
        self, *steps: ModelResponse | Exception, user_text: str = "And now?"
    ) -> list[TurnEvent]:
        history = self.history()
        self.model.extend(steps)
        return self.run(user_text, history)

    def triggers(self) -> list[str]:
        return [request.trigger for request in self.escalator.requests]


def _handed_off() -> str:
    from agent.loop import HANDED_OFF_MESSAGE

    return HANDED_OFF_MESSAGE


def _policy_handed_off() -> str:
    from agent.loop import POLICY_HANDOFF_MESSAGE

    return POLICY_HANDOFF_MESSAGE


def _reply(events: Sequence[TurnEvent]) -> ReplyEvent:
    last = events[-1]
    assert isinstance(last, ReplyEvent)
    return last


def _saved_outputs(items: Sequence[HistoryItem]) -> dict[str, dict[str, Any]]:
    return {
        item.item["call_id"]: json.loads(item.item["output"])
        for item in items
        if item.kind == "tool_result"
    }


def _results(events: Sequence[TurnEvent]) -> list[tuple[str, str | None]]:
    return [(e.call_id, e.error) for e in events if isinstance(e, ToolResultEvent)]


def _refund_twice_then_lookup() -> list[ModelResponse]:
    return [
        tool_request(("create_refund", REFUND), call_ids=["c1"]),
        tool_request(
            ("create_refund", REFUND), ("get_order", {"order_id": 1002}), call_ids=["c2", "c3"]
        ),
    ]


# The outcome and the messages


def test_tool_failures_is_an_outcome() -> None:
    from agent.loop import Outcome

    assert set(get_args(Outcome)) == {"answered", "tool_limit", "model_failure", "tool_failures"}


def test_hand_off_message_says_a_person_will_follow_up() -> None:
    message = _handed_off().lower()

    assert "person" in message
    assert "follow up" in message


def test_messages_used_when_no_ticket_exists_promise_no_follow_up() -> None:
    from agent.loop import TOOL_FAILURE_MESSAGE

    for message in (TOOL_FAILURE_MESSAGE, LIMIT_MESSAGE, FAILURE_MESSAGE):
        assert "follow up" not in message.lower()
        assert "person" not in message.lower()
    assert "try again" in TOOL_FAILURE_MESSAGE.lower()


# Two failures of the same tool


def test_same_tool_failing_twice_in_one_turn_escalates_and_hands_off() -> None:
    harness = Harness(*_refund_twice_then_lookup(), failing=["create_refund"])

    events = harness.run()

    assert harness.triggers() == ["tool_failures"]
    assert _reply(events) == ReplyEvent(_handed_off(), "tool_failures")
    assert _results(events)[:2] == [("c1", "store_unavailable"), ("c2", "store_unavailable")]
    assert len(harness.model.requests) == 2


def test_the_rest_of_the_round_is_not_run_after_the_second_failure() -> None:
    harness = Harness(*_refund_twice_then_lookup(), failing=["create_refund"])

    harness.run()

    assert "/orders/1002" not in harness.store.requests
    assert _saved_outputs(harness.recorder.items)["c3"] == NOT_RUN


def test_the_hand_off_reply_is_saved_as_the_last_item() -> None:
    harness = Harness(*_refund_twice_then_lookup(), failing=["create_refund"])

    harness.run()

    assert harness.recorder.items[-1] == assistant_item(_handed_off())


def test_the_failing_round_is_saved_before_escalating() -> None:
    saved_at_escalation: list[str] = []
    harness = Harness(*_refund_twice_then_lookup(), failing=["create_refund"])
    harness.escalator.on_escalate = lambda: saved_at_escalation.extend(
        item.item.get("call_id", "")
        for item in harness.recorder.items
        if item.kind == "tool_result"
    )

    harness.run()

    assert saved_at_escalation == ["c1", "c2", "c3"]


def test_same_tool_failing_in_two_turns_escalates_on_the_second() -> None:
    harness = Harness(
        tool_request(("create_refund", REFUND), call_ids=["c1"]),
        text_reply("Sorry, I can't do that right now."),
        failing=["create_refund"],
    )
    first = harness.run()

    second = harness.next_turn(tool_request(("create_refund", REFUND), call_ids=["c2"]))

    assert _reply(first).outcome == "answered"
    assert harness.triggers() == ["tool_failures"]
    assert _reply(second) == ReplyEvent(_handed_off(), "tool_failures")


def test_a_read_tool_failing_twice_also_escalates() -> None:
    harness = Harness(
        tool_request(("get_order", {"order_id": 1001})),
        tool_request(("get_order", {"order_id": 1002})),
        failing=["get_order"],
    )

    events = harness.run("Where are my orders?")

    assert harness.triggers() == ["tool_failures"]
    assert _reply(events).outcome == "tool_failures"


def test_tool_failed_results_count_as_failures() -> None:
    # A broken escalated-state check fails closed as tool_failed for the write tools.
    escalator = FakeEscalator(is_escalated_error=RuntimeError("database gone"))
    harness = Harness(
        tool_request(("create_refund", REFUND)),
        tool_request(("create_refund", REFUND)),
        escalator=escalator,
    )

    events = harness.run()

    assert [error for _, error in _results(events)] == ["tool_failed", "tool_failed"]
    assert harness.triggers() == ["tool_failures"]
    assert harness.store.writes == []


def test_two_different_tools_failing_once_each_do_not_escalate() -> None:
    harness = Harness(
        tool_request(("get_order", {"order_id": 1001}), ("list_orders", {})),
        text_reply("I can't check right now."),
        failing=["get_order", "list_orders"],
    )

    events = harness.run()

    assert harness.triggers() == []
    assert _reply(events) == ReplyEvent("I can't check right now.", "answered")


NOT_FAILURES: dict[str, tuple[tuple[str, dict[str, Any] | str], str]] = {
    "denied": (
        ("change_shipping_address", SHIPPED_ADDRESS_CHANGE),
        "address_change_after_shipping",
    ),
    "invalid-arguments": (("create_refund", '{"order_id": "1001"}'), "invalid_arguments"),
    "order-not-found": (("get_order", {"order_id": 999_999}), "order_not_found"),
    "unknown-tool": (("cancel_order", {"order_id": 1001}), "unknown_tool"),
}


@pytest.mark.parametrize(("call", "error"), NOT_FAILURES.values(), ids=NOT_FAILURES.keys())
def test_results_that_are_not_tool_failures_never_escalate(
    call: tuple[str, dict[str, Any] | str], error: str
) -> None:
    harness = Harness(tool_request(call), tool_request(call), text_reply("Here is what I found."))

    events = harness.run()

    assert [e for _, e in _results(events)] == [error, error]
    assert harness.triggers() == []
    assert _reply(events).outcome == "answered"


def test_a_must_escalate_result_escalates_for_policy_never_as_a_tool_failure() -> None:
    # Feature 15: a MustEscalate opens a policy ticket and ends the turn. It still never
    # counts toward the two-failures rule.
    harness = Harness(tool_request(("create_refund", BIG_REFUND)), text_reply("never reached"))

    events = harness.run()

    assert [e for _, e in _results(events)] == ["refund_above_agent_limit"]
    assert harness.triggers() == ["policy_requires_escalation"]
    assert _reply(events) == ReplyEvent(_policy_handed_off(), "answered")


def test_must_escalate_results_in_two_turns_are_never_counted_as_tool_failures() -> None:
    # The policy escalation fails both times, so no ticket is open and both turns try
    # again for policy; neither is ever a tool_failures escalation.
    from agent.loop import TOOL_FAILURE_MESSAGE

    harness = Harness(
        tool_request(("create_refund", BIG_REFUND)),
        escalator=FakeEscalator(escalate_error=StoreUnavailable("down")),
    )
    first = harness.run()

    second = harness.next_turn(tool_request(("create_refund", BIG_REFUND)))

    assert harness.triggers() == ["policy_requires_escalation", "policy_requires_escalation"]
    assert _reply(first) == ReplyEvent(TOOL_FAILURE_MESSAGE, "answered")
    assert _reply(second) == ReplyEvent(TOOL_FAILURE_MESSAGE, "answered")
    assert harness.store.writes == []


def test_case_with_human_results_never_escalate_again() -> None:
    harness = Harness(
        tool_request(("create_refund", REFUND)),
        tool_request(("create_refund", REFUND)),
        text_reply("A person is reviewing your case."),
        escalator=FakeEscalator(escalated=True),
    )

    events = harness.run()

    assert [e for _, e in _results(events)] == ["case_with_human", "case_with_human"]
    assert harness.escalator.requests == []
    assert _reply(events).outcome == "answered"


def test_escalate_to_human_failing_twice_does_not_escalate_on_its_own() -> None:
    escalator = FakeEscalator(escalate_error=StoreUnavailable("down"))
    harness = Harness(
        tool_request(("escalate_to_human", ESCALATE)),
        tool_request(("escalate_to_human", ESCALATE)),
        text_reply("I couldn't pass this on right now; please try again later."),
        escalator=escalator,
    )

    events = harness.run("I want a person.")

    assert [e for _, e in _results(events)] == ["store_unavailable", "store_unavailable"]
    assert harness.triggers() == ["model_requested", "model_requested"]
    assert _reply(events).outcome == "answered"


def test_a_third_failure_of_the_same_tool_adds_no_further_escalation() -> None:
    harness = Harness(
        tool_request(("get_order", {"order_id": 1001})),
        tool_request(("get_order", {"order_id": 1001})),
        failing=["get_order"],
    )
    harness.run("Where is order 1001?")

    later = harness.next_turn(
        tool_request(("get_order", {"order_id": 1001})), text_reply("Still can't check.")
    )

    assert harness.triggers() == ["tool_failures"]
    assert _reply(later) == ReplyEvent("Still can't check.", "answered")


# Failure counts rebuilt from the saved history


def _call(call_id: str, name: str) -> dict[str, Any]:
    return {"type": "function_call", "call_id": call_id, "name": name, "arguments": "{}"}


def _output(call_id: str, error: str | None, decision: str | None = None) -> dict[str, Any]:
    if error is None:
        payload: dict[str, Any] = {"ok": True, "data": {}}
    else:
        payload = {"ok": False, "error": error, "message": "x"}
    if decision is not None:
        payload["decision"] = decision
    return {"type": "function_call_output", "call_id": call_id, "output": json.dumps(payload)}


def test_failure_counts_count_store_unavailable_and_tool_failed_per_tool() -> None:
    from agent.loop import failure_counts

    history = [
        {"role": "user", "content": "hi"},
        _call("a", "get_order"),
        _output("a", "store_unavailable"),
        _call("b", "create_refund"),
        _output("b", "tool_failed"),
        _call("c", "get_order"),
        _output("c", "tool_failed"),
        _call("d", "list_orders"),
        _output("d", None),
    ]

    counts = failure_counts(history)

    assert counts["get_order"] == 2
    assert counts["create_refund"] == 1
    assert counts["list_orders"] == 0


def test_failure_counts_ignore_decisions_bad_arguments_and_escalations() -> None:
    from agent.loop import failure_counts

    history = [
        _call("a", "create_refund"),
        _output("a", "refund_above_agent_limit", decision="MustEscalate"),
        _call("b", "change_shipping_address"),
        _output("b", "address_change_after_shipping", decision="Denied"),
        _call("c", "create_refund"),
        _output("c", "invalid_arguments"),
        _call("d", "create_refund"),
        _output("d", "case_with_human"),
        _call("e", "escalate_to_human"),
        _output("e", "store_unavailable"),
        _call("f", "get_order"),
        _output("f", "not_run"),
    ]

    assert sum(failure_counts(history).values()) == 0


def test_failure_counts_of_an_empty_history_are_empty() -> None:
    from agent.loop import failure_counts

    assert sum(failure_counts([]).values()) == 0


# The round limit


def _endless(count: int) -> list[ModelResponse]:
    return [tool_request(("list_orders", {}), call_ids=[f"call_{n}"]) for n in range(count)]


def test_reaching_the_round_limit_escalates_and_hands_off() -> None:
    harness = Harness(*_endless(MAX_TOOL_ROUNDS + 1))

    events = harness.run("Keep checking.")

    assert harness.triggers() == ["round_limit"]
    assert _reply(events) == ReplyEvent(_handed_off(), "tool_limit")
    assert sum(isinstance(e, ToolCallEvent) for e in events) == MAX_TOOL_ROUNDS
    assert len(harness.model.requests) == MAX_TOOL_ROUNDS + 1


def test_text_on_the_last_round_does_not_escalate() -> None:
    harness = Harness(*_endless(MAX_TOOL_ROUNDS), text_reply("Found it."))

    events = harness.run("Keep checking.")

    assert harness.triggers() == []
    assert _reply(events) == ReplyEvent("Found it.", "answered")


# Model API failure after retries


@pytest.mark.parametrize(
    "steps",
    [[transient(), transient(), transient()], [permanent("AuthenticationError")]],
    ids=["three-transient", "permanent"],
)
def test_model_failure_after_retries_escalates_and_hands_off(steps: list[Exception]) -> None:
    harness = Harness(*steps)

    events = harness.run()

    assert harness.triggers() == ["model_failure"]
    assert events == [ReplyEvent(_handed_off(), "model_failure")]
    assert harness.recorder.items[-1] == assistant_item(_handed_off())


def test_model_failure_after_a_tool_round_escalates() -> None:
    harness = Harness(tool_request(("list_orders", {})), transient(), transient(), transient())

    events = harness.run()

    assert harness.triggers() == ["model_failure"]
    assert _reply(events) == ReplyEvent(_handed_off(), "model_failure")


@pytest.mark.parametrize("text", ["", "  \n "], ids=["empty", "whitespace"])
def test_an_empty_answer_is_not_an_api_failure_and_does_not_escalate(text: str) -> None:
    harness = Harness(text_reply(text))

    events = harness.run()

    assert harness.triggers() == []
    assert events == [ReplyEvent(FAILURE_MESSAGE, "model_failure")]


# The escalation itself fails: no ticket, so no promise of a follow-up


def test_store_down_while_escalating_after_tool_failures_says_try_later() -> None:
    from agent.loop import TOOL_FAILURE_MESSAGE

    harness = Harness(
        *_refund_twice_then_lookup(),
        escalator=FakeEscalator(escalate_error=StoreUnavailable("down")),
        failing=["create_refund"],
    )

    events = harness.run()

    assert harness.triggers() == ["tool_failures"]
    assert _reply(events) == ReplyEvent(TOOL_FAILURE_MESSAGE, "tool_failures")
    assert harness.recorder.items[-1] == assistant_item(TOOL_FAILURE_MESSAGE)


def test_store_down_while_escalating_at_the_round_limit_keeps_the_limit_message() -> None:
    harness = Harness(
        *_endless(MAX_TOOL_ROUNDS + 1),
        escalator=FakeEscalator(escalate_error=StoreUnavailable("down")),
    )

    events = harness.run()

    assert _reply(events) == ReplyEvent(LIMIT_MESSAGE, "tool_limit")


def test_store_down_while_escalating_after_a_model_failure_keeps_the_failure_message() -> None:
    harness = Harness(
        transient(),
        transient(),
        transient(),
        escalator=FakeEscalator(escalate_error=StoreUnavailable("down")),
    )

    events = harness.run()

    assert events == [ReplyEvent(FAILURE_MESSAGE, "model_failure")]


def test_an_unexpected_error_while_escalating_is_logged_and_the_turn_still_answers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    harness = Harness(
        transient(),
        transient(),
        transient(),
        escalator=FakeEscalator(escalate_error=RuntimeError("disk full on 10.0.0.5")),
    )

    with caplog.at_level(logging.WARNING):
        events = harness.run()

    assert events == [ReplyEvent(FAILURE_MESSAGE, "model_failure")]
    assert any(r.name.startswith("agent") and r.levelno >= logging.WARNING for r in caplog.records)


# The current round reaches the escalator, and an escalation blocks later writes


def test_escalate_to_human_gets_the_rounds_unsaved_items() -> None:
    harness = Harness(
        tool_request(
            ("get_order", {"order_id": 1001}),
            ("escalate_to_human", ESCALATE),
            call_ids=["c1", "c2"],
        ),
        text_reply("A person will review this."),
    )

    harness.run("I want a person.")

    [pending] = harness.escalator.pendings
    calls = {i["call_id"] for i in pending if i.get("type") == "function_call"}
    outputs = {i["call_id"] for i in pending if i.get("type") == "function_call_output"}
    assert calls == {"c1", "c2"}
    assert outputs == {"c1"}


def test_escalating_in_round_two_blocks_a_refund_in_round_three() -> None:
    harness = Harness(
        tool_request(("get_order", {"order_id": 1001})),
        tool_request(
            ("escalate_to_human", {"reason_code": "customer_requested_human", "order_id": 1001})
        ),
        tool_request(("create_refund", REFUND), call_ids=["c3"]),
        text_reply("A person is reviewing your case."),
    )

    events = harness.run()

    assert ("c3", "case_with_human") in _results(events)
    assert [w.path for w in harness.store.writes] == []
    assert _reply(events).outcome == "answered"


def test_an_automatic_trigger_on_an_escalated_conversation_still_reaches_the_escalator() -> None:
    # The escalator adds a note to the open ticket rather than opening a second one, and
    # the reply still says a person will follow up.
    escalator = FakeEscalator(escalated=True)
    harness = Harness(*_endless(MAX_TOOL_ROUNDS + 1), escalator=escalator)

    events = harness.run()

    assert harness.triggers() == ["round_limit"]
    assert _reply(events) == ReplyEvent(_handed_off(), "tool_limit")
