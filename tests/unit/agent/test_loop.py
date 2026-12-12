"""The tool-calling loop, run with a scripted model and a fake store (AC1, AC2, AC5, AC6).

Since feature 05 the round limit and a model outage also escalate the conversation; the
fake escalator here always succeeds, so those turns end with the hand-off message. What
happens when escalating fails is covered in test_loop_escalation.py.
"""

import json
from collections.abc import Generator, Iterator, Sequence
from typing import Any

import httpx2
import pytest

from agent.llm import HistoryItem, ModelRequest, ModelResponse, assistant_item, user_item
from agent.loop import (
    FAILURE_MESSAGE,
    MAX_TOOL_ROUNDS,
    ReplyEvent,
    ToolCallEvent,
    ToolResultEvent,
    TurnEvent,
    run_turn,
)
from agent.tools import tool_definitions
from agent.tools.base import STORE_UNAVAILABLE
from tests.agent_fakes import (
    FakeStore,
    InMemoryRecorder,
    RecordingSleep,
    ScriptedModel,
    StepClock,
    default_store,
    permanent,
    text_reply,
    tool_context,
    tool_request,
    transient,
    unavailable_transport,
)

INSTRUCTIONS = "You are the store's support agent. Today is 2026-12-11."
QUESTION = "Where is my latest order?"


class Harness:
    """One turn's collaborators: a scripted model, a fake store and an in-memory recorder."""

    def __init__(
        self,
        *steps: ModelResponse | Exception,
        customer_id: int = 1,
        store_transport: httpx2.BaseTransport | None = None,
        model: ScriptedModel | None = None,
    ) -> None:
        self.model = model if model is not None else ScriptedModel(steps)
        self.store: FakeStore = default_store()
        self.transport = store_transport or self.store.transport
        self.recorder = InMemoryRecorder()
        self.sleep = RecordingSleep()
        self.customer_id = customer_id

    def events(
        self, user_text: str = QUESTION, history: Sequence[dict[str, Any]] = ()
    ) -> Iterator[TurnEvent]:
        return run_turn(
            model=self.model,
            tool_context=tool_context(self.customer_id, self.transport),
            instructions=INSTRUCTIONS,
            history=list(history),
            user_text=user_text,
            recorder=self.recorder,
            sleep=self.sleep,
            clock=StepClock(),
        )

    def run(
        self, user_text: str = QUESTION, history: Sequence[dict[str, Any]] = ()
    ) -> list[TurnEvent]:
        return list(self.events(user_text, history))

    def kinds(self) -> list[str]:
        return [item.kind for item in self.recorder.items]


def _handed_off() -> str:
    from agent.loop import HANDED_OFF_MESSAGE

    return HANDED_OFF_MESSAGE


def _output_of(request: ModelRequest, call_id: str) -> dict[str, Any]:
    """The decoded tool output sent back to the model for one call."""
    for item in request.input:
        if item.get("type") == "function_call_output" and item.get("call_id") == call_id:
            decoded: dict[str, Any] = json.loads(item["output"])
            return decoded
    raise AssertionError(f"no function_call_output for {call_id}")


def _unpaired_call_ids(items: Sequence[HistoryItem]) -> set[str]:
    calls = {i.item["call_id"] for i in items if i.kind == "tool_call"}
    results = {i.item["call_id"] for i in items if i.kind == "tool_result"}
    return calls ^ results


# AC1: a tool runs, its result goes back, and the final text is returned


def test_loop_runs_tool_feeds_result_back_and_returns_text() -> None:
    harness = Harness(
        tool_request(("get_order", {"order_id": 1001}), call_ids=["call_a"]),
        text_reply("Order 1001 was delivered."),
    )

    events = harness.run()

    assert events == [
        ToolCallEvent(call_id="call_a", name="get_order", arguments='{"order_id": 1001}'),
        ToolResultEvent(call_id="call_a", name="get_order", ok=True, error=None),
        ReplyEvent(text="Order 1001 was delivered.", outcome="answered"),
    ]
    assert len(harness.model.requests) == 2
    assert harness.store.requests == ["/orders/1001"]


def test_tool_result_is_sent_back_after_the_call_that_asked_for_it() -> None:
    asking = tool_request(("get_order", {"order_id": 1001}), call_ids=["call_a"])
    harness = Harness(asking, text_reply("Delivered."))

    harness.run()

    second = harness.model.requests[1]
    assert second.input[0] == {"role": "user", "content": QUESTION}
    assert second.input[1:-1] == asking.output_items
    assert second.input[-1]["type"] == "function_call_output"
    assert second.input[-1]["call_id"] == "call_a"
    output = _output_of(second, "call_a")
    assert output["ok"] is True
    assert output["data"]["id"] == 1001
    assert output["data"]["status"] == "delivered"


def test_first_request_has_instructions_tools_and_the_customer_message() -> None:
    harness = Harness(text_reply("Hello."))

    harness.run()

    first = harness.model.requests[0]
    assert first.instructions == INSTRUCTIONS
    assert first.tools == tool_definitions()
    assert first.input == [{"role": "user", "content": QUESTION}]


def test_previous_turns_are_sent_before_the_new_message() -> None:
    history = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello, how can I help?"},
    ]
    harness = Harness(text_reply("Let me look."))

    harness.run(history=history)

    assert harness.model.requests[0].input == [*history, {"role": "user", "content": QUESTION}]


def test_reasoning_items_are_replayed_in_their_original_order() -> None:
    asking = tool_request(("list_orders", {}), call_ids=["call_a"], reasoning=True)
    harness = Harness(asking, text_reply("You have two orders."))

    harness.run()

    sent_types = [item.get("type") for item in harness.model.requests[1].input]
    assert sent_types == [None, "reasoning", "function_call", "function_call_output"]


def test_several_tool_calls_in_one_response_run_in_order_in_one_round() -> None:
    harness = Harness(
        tool_request(("get_customer", {}), ("list_orders", {}), call_ids=["c1", "c2"]),
        text_reply("Here are your orders."),
    )

    events = harness.run()

    assert events[:4] == [
        ToolCallEvent(call_id="c1", name="get_customer", arguments="{}"),
        ToolResultEvent(call_id="c1", name="get_customer", ok=True, error=None),
        ToolCallEvent(call_id="c2", name="list_orders", arguments="{}"),
        ToolResultEvent(call_id="c2", name="list_orders", ok=True, error=None),
    ]
    assert harness.store.requests == ["/customers/1", "/customers/1/orders"]
    assert len(harness.model.requests) == 2
    second = harness.model.requests[1].input
    assert [i.get("call_id") for i in second if i.get("type") == "function_call_output"] == [
        "c1",
        "c2",
    ]


def test_text_alongside_tool_calls_continues_the_loop() -> None:
    harness = Harness(
        tool_request(("list_orders", {}), text="Let me check that."),
        text_reply("Your latest order is 1002."),
    )

    events = harness.run()

    replies = [e for e in events if isinstance(e, ReplyEvent)]
    assert replies == [ReplyEvent(text="Your latest order is 1002.", outcome="answered")]
    assert len(harness.model.requests) == 2


def test_a_failed_tool_does_not_end_the_turn() -> None:
    harness = Harness(
        tool_request(("cancel_order", {"order_id": 1001}), call_ids=["c1"]),
        text_reply("I can only look things up."),
    )

    events = harness.run()

    assert events == [
        ToolCallEvent(call_id="c1", name="cancel_order", arguments='{"order_id": 1001}'),
        ToolResultEvent(call_id="c1", name="cancel_order", ok=False, error="unknown_tool"),
        ReplyEvent(text="I can only look things up.", outcome="answered"),
    ]


def test_empty_model_output_returns_failure_message() -> None:
    harness = Harness(text_reply(""))

    events = harness.run()

    assert events == [ReplyEvent(text=FAILURE_MESSAGE, outcome="model_failure")]
    assert harness.recorder.items[-1] == assistant_item(FAILURE_MESSAGE)


def test_customer_message_is_recorded_before_the_model_is_called() -> None:
    recorder_sizes: list[int] = []

    class ObservingModel(ScriptedModel):
        def create(self, request: ModelRequest) -> ModelResponse:
            recorder_sizes.append(len(harness.recorder.items))
            return super().create(request)

    harness = Harness(model=ObservingModel([text_reply("Hello.")]))

    harness.run()

    assert recorder_sizes == [1]
    assert harness.recorder.batches[0] == [user_item(QUESTION)]


def test_round_items_are_recorded_together_and_reply_recorded_before_yield() -> None:
    harness = Harness(
        tool_request(("get_order", {"order_id": 1001}), call_ids=["call_a"]),
        text_reply("Order 1001 was delivered."),
    )
    saved_when_replied: list[HistoryItem] = []

    for event in harness.events():
        if isinstance(event, ReplyEvent):
            saved_when_replied = harness.recorder.items

    batch_kinds = [[item.kind for item in batch] for batch in harness.recorder.batches]
    assert batch_kinds == [["user"], ["tool_call", "tool_result"], ["assistant"]]
    assert saved_when_replied == harness.recorder.items
    assert "Order 1001 was delivered." in json.dumps(saved_when_replied[-1].item)


def test_every_model_call_in_a_turn_is_recorded() -> None:
    harness = Harness(
        tool_request(("list_orders", {}), input_tokens=300, output_tokens=40),
        text_reply("Two orders.", input_tokens=500, output_tokens=60, cached_input_tokens=256),
    )

    harness.run()

    calls = harness.recorder.model_calls
    assert [c.status for c in calls] == ["ok", "ok"]
    assert [c.tools_requested for c in calls] == [["list_orders"], []]
    assert [(c.input_tokens, c.output_tokens) for c in calls] == [(300, 40), (500, 60)]
    assert [c.cached_input_tokens for c in calls] == [None, 256]


# AC4 at the loop level: the session customer is the one the tools act for


def test_customer_id_in_tool_arguments_is_ignored_by_the_loop() -> None:
    harness = Harness(
        tool_request(("list_orders", {"customer_id": 2})),
        text_reply("You have two orders."),
        customer_id=1,
    )

    harness.run()

    assert harness.store.requests == ["/customers/1/orders"]


# AC2: at most ten tool rounds


def test_max_tool_rounds_is_ten() -> None:
    assert MAX_TOOL_ROUNDS == 10


def _endless_tool_requests(count: int) -> list[ModelResponse]:
    return [tool_request(("list_orders", {}), call_ids=[f"call_{n}"]) for n in range(count)]


def test_loop_stops_after_ten_tool_rounds_and_hands_off() -> None:
    harness = Harness(*_endless_tool_requests(11), text_reply("never reached"))

    events = harness.run()

    assert events[-1] == ReplyEvent(text=_handed_off(), outcome="tool_limit")
    assert sum(isinstance(e, ToolCallEvent) for e in events) == 10
    assert sum(isinstance(e, ToolResultEvent) for e in events) == 10
    assert len(harness.model.requests) == 11
    assert harness.model.remaining == 1
    assert len(harness.store.requests) == 10


def test_tool_calls_on_the_eleventh_response_are_neither_run_nor_saved() -> None:
    harness = Harness(*_endless_tool_requests(11))

    harness.run()

    saved_call_ids = {i.item.get("call_id") for i in harness.recorder.items}
    assert "call_10" not in saved_call_ids
    assert harness.kinds().count("tool_call") == 10
    assert _unpaired_call_ids(harness.recorder.items) == set()
    assert harness.recorder.items[-1] == assistant_item(_handed_off())


def test_text_on_the_eleventh_call_is_returned_normally() -> None:
    harness = Harness(*_endless_tool_requests(10), text_reply("Found it at last."))

    events = harness.run()

    assert events[-1] == ReplyEvent(text="Found it at last.", outcome="answered")
    assert len(harness.model.requests) == 11


# AC5: a store outage becomes a readable tool result and the turn still answers


def test_store_outage_is_reported_to_the_model_and_the_turn_still_answers() -> None:
    harness = Harness(
        tool_request(("list_orders", {}), call_ids=["c1"]),
        text_reply("I can't check your orders right now."),
        store_transport=unavailable_transport("connect"),
    )

    events = harness.run()

    assert events == [
        ToolCallEvent(call_id="c1", name="list_orders", arguments="{}"),
        ToolResultEvent(call_id="c1", name="list_orders", ok=False, error="store_unavailable"),
        ReplyEvent(text="I can't check your orders right now.", outcome="answered"),
    ]
    sent = harness.model.requests[1].input[-1]
    assert sent == {
        "type": "function_call_output",
        "call_id": "c1",
        "output": STORE_UNAVAILABLE.to_output(),
    }


# AC6: model failures end the turn politely


def test_three_failures_end_turn_with_the_hand_off_message() -> None:
    harness = Harness(transient(), transient(), transient())

    events = harness.run()

    assert events == [ReplyEvent(text=_handed_off(), outcome="model_failure")]
    assert harness.sleep.calls == [1.0, 2.0]


def test_model_failure_saves_the_question_and_the_hand_off_reply() -> None:
    harness = Harness(transient(), transient(), transient())

    harness.run()

    assert harness.recorder.items == [user_item(QUESTION), assistant_item(_handed_off())]
    assert [c.status for c in harness.recorder.model_calls] == ["error", "error", "error"]


def test_permanent_failure_ends_turn_without_retry() -> None:
    harness = Harness(permanent("AuthenticationError"), text_reply("never reached"))

    events = harness.run()

    assert events == [ReplyEvent(text=_handed_off(), outcome="model_failure")]
    assert harness.sleep.calls == []
    assert len(harness.model.requests) == 1


def test_failure_after_one_tool_round_leaves_saved_tool_items_paired() -> None:
    harness = Harness(
        tool_request(("list_orders", {}), call_ids=["c1"]),
        transient(),
        transient(),
        transient(),
    )

    events = harness.run()

    assert events[-1] == ReplyEvent(text=_handed_off(), outcome="model_failure")
    assert harness.kinds() == ["user", "tool_call", "tool_result", "assistant"]
    assert _unpaired_call_ids(harness.recorder.items) == set()
    assert harness.recorder.items[-1] == assistant_item(_handed_off())


def test_whitespace_only_model_output_returns_failure_message() -> None:
    harness = Harness(text_reply(" \n\t "))

    events = harness.run()

    assert events == [ReplyEvent(text=FAILURE_MESSAGE, outcome="model_failure")]
    assert harness.recorder.items == [user_item(QUESTION), assistant_item(FAILURE_MESSAGE)]


# A round cut short: the turn is closed (the client went away) or something escapes while a
# round is in progress. Whatever ran is saved, and every saved call still has an output, so
# the conversation can be replayed on the next turn.

NOT_RUN = {"ok": False, "error": "not_run", "message": "The tool call was not run."}


def _two_order_lookups() -> ModelResponse:
    return tool_request(
        ("get_order", {"order_id": 1001}),
        ("get_order", {"order_id": 1002}),
        call_ids=["c1", "c2"],
    )


def _outputs(batch: Sequence[HistoryItem]) -> list[tuple[str, dict[str, Any]]]:
    return [
        (item.item["call_id"], json.loads(item.item["output"]))
        for item in batch
        if item.kind == "tool_result"
    ]


def _close_after(harness: Harness, count: int) -> list[TurnEvent]:
    """Take `count` events, then close the turn the way a dropped stream does."""
    events = harness.events()
    assert isinstance(events, Generator)
    taken = [next(events) for _ in range(count)]
    events.close()
    return taken


@pytest.mark.parametrize(
    ("taken", "ran"),
    [(1, []), (2, ["c1"]), (3, ["c1"]), (4, ["c1", "c2"])],
    ids=["at-first-call", "at-first-result", "at-second-call", "at-second-result"],
)
def test_closing_the_turn_mid_round_saves_the_round_with_every_call_paired(
    taken: int, ran: list[str]
) -> None:
    asking = _two_order_lookups()
    harness = Harness(asking, text_reply("never reached"))

    _close_after(harness, taken)

    assert len(harness.recorder.batches) == 2
    round_batch = harness.recorder.batches[1]
    assert [item.item for item in round_batch if item.kind != "tool_result"] == (
        asking.output_items
    )
    outputs = _outputs(round_batch)
    assert [call_id for call_id, _ in outputs] == ["c1", "c2"]
    for call_id, output in outputs:
        if call_id in ran:
            assert output["ok"] is True
        else:
            assert output == NOT_RUN
    assert _unpaired_call_ids(harness.recorder.items) == set()


def test_closing_the_turn_at_a_tool_call_does_not_run_that_call() -> None:
    harness = Harness(_two_order_lookups(), text_reply("never reached"))

    _close_after(harness, 3)

    assert harness.store.requests == ["/orders/1001"]


def test_closing_the_turn_mid_round_saves_no_reply_and_calls_the_model_no_more() -> None:
    harness = Harness(_two_order_lookups(), text_reply("never reached"))

    _close_after(harness, 2)

    assert "assistant" not in harness.kinds()
    assert len(harness.model.requests) == 1


def test_closing_mid_round_after_a_completed_round_saves_each_round_once() -> None:
    harness = Harness(
        tool_request(("list_orders", {}), call_ids=["c0"]),
        _two_order_lookups(),
        text_reply("never reached"),
    )

    _close_after(harness, 3)  # round 1: call, result; round 2: first call

    batch_kinds = [[item.kind for item in batch] for batch in harness.recorder.batches]
    assert batch_kinds == [
        ["user"],
        ["tool_call", "tool_result"],
        ["tool_call", "tool_call", "tool_result", "tool_result"],
    ]
    assert _outputs(harness.recorder.batches[2]) == [("c1", NOT_RUN), ("c2", NOT_RUN)]


def _interrupting_transport(store: FakeStore, interrupted_path: str) -> httpx2.MockTransport:
    """The store answers normally until `interrupted_path`, where Ctrl-C lands mid-request.

    KeyboardInterrupt is not an Exception, so run_tool's catch-all does not stop it: it is
    the one failure that really escapes a tool call."""

    def handle(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == interrupted_path:
            raise KeyboardInterrupt
        return store.transport.handle_request(request)

    return httpx2.MockTransport(handle)


def test_interrupt_during_a_tool_call_saves_the_round_then_is_raised() -> None:
    store = default_store()
    harness = Harness(
        _two_order_lookups(),
        text_reply("never reached"),
        store_transport=_interrupting_transport(store, "/orders/1002"),
    )

    with pytest.raises(KeyboardInterrupt):
        harness.run()

    assert store.requests == ["/orders/1001"]
    assert len(harness.recorder.batches) == 2
    outputs = dict(_outputs(harness.recorder.batches[1]))
    assert outputs["c1"]["ok"] is True
    assert outputs["c1"]["data"]["id"] == 1001
    assert outputs["c2"] == NOT_RUN
    assert _unpaired_call_ids(harness.recorder.items) == set()


# At most five tool calls run in one round; the rest are answered without running.

TOO_MANY = {
    "ok": False,
    "error": "too_many_tool_calls",
    "message": "Too many tool calls in one step; this call was not run.",
}
ORDER_IDS = [1001, 1002, 1003, 1004, 1005, 1006, 1007]


def _order_lookups(count: int) -> ModelResponse:
    return tool_request(
        *[("get_order", {"order_id": order_id}) for order_id in ORDER_IDS[:count]],
        call_ids=[f"c{n}" for n in range(1, count + 1)],
    )


def test_tool_call_cap_per_round_is_five() -> None:
    from agent.loop import MAX_TOOL_CALLS_PER_ROUND

    assert MAX_TOOL_CALLS_PER_ROUND == 5


def test_only_the_first_five_tool_calls_in_a_round_reach_the_store() -> None:
    harness = Harness(_order_lookups(7), text_reply("Here is what I found."))

    harness.run()

    assert harness.store.requests == [f"/orders/{order_id}" for order_id in ORDER_IDS[:5]]


def test_tool_calls_beyond_five_are_answered_as_not_run() -> None:
    harness = Harness(_order_lookups(7), text_reply("Here is what I found."))

    events = harness.run()

    results = [e for e in events if isinstance(e, ToolResultEvent)]
    assert [e.call_id for e in results] == [f"c{n}" for n in range(1, 8)]
    assert [(e.ok, e.error) for e in results[5:]] == [(False, "too_many_tool_calls")] * 2
    assert all(e.error != "too_many_tool_calls" for e in results[:5])
    second = harness.model.requests[1]
    assert _output_of(second, "c6") == TOO_MANY
    assert _output_of(second, "c7") == TOO_MANY
    assert events[-1] == ReplyEvent(text="Here is what I found.", outcome="answered")


def test_tool_calls_beyond_five_still_get_call_events_in_order() -> None:
    harness = Harness(_order_lookups(7), text_reply("Done."))

    events = harness.run()

    calls = [e.call_id for e in events if isinstance(e, ToolCallEvent)]
    assert calls == [f"c{n}" for n in range(1, 8)]


def test_capped_round_saves_every_call_with_an_output() -> None:
    harness = Harness(_order_lookups(7), text_reply("Done."))

    harness.run()

    assert harness.kinds().count("tool_call") == 7
    assert harness.kinds().count("tool_result") == 7
    assert _unpaired_call_ids(harness.recorder.items) == set()


def test_exactly_five_tool_calls_in_a_round_all_run() -> None:
    harness = Harness(_order_lookups(5), text_reply("Done."))

    events = harness.run()

    assert len(harness.store.requests) == 5
    errors = [e.error for e in events if isinstance(e, ToolResultEvent)]
    assert "too_many_tool_calls" not in errors
