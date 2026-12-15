"""The memory block in the loop (AC5, unit part).

The service hands the loop a leading context item (the memory block or past transcripts)
and the notes it holds. The block is sent first in every model request of the turn and is
never saved, so it cannot pile up in the stored history. The loop reports the notes it was
given as a `MemoriesEvent("context", ...)` first, and the notes a `search_memory` result
carries as a `MemoriesEvent("search", ...)` right after that result.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from agent.loop import (
    MemoriesEvent,
    ReplyEvent,
    ToolCallEvent,
    ToolResultEvent,
    TurnEvent,
    run_turn,
)
from agent.prompts import memory_block
from agent.tools.base import MemoryNote
from tests.agent_fakes import (
    FakeMemoryAccess,
    InMemoryRecorder,
    RecordingSleep,
    ScriptedModel,
    StepClock,
    default_store,
    memory_note,
    text_reply,
    tool_context,
    tool_request,
)

INSTRUCTIONS = "You are the store's support agent. Today is 2026-12-11."
QUESTION = "Can you send updates the usual way?"
EMAIL_NOTE = memory_note(12, "The customer prefers email.")
BERLIN_NOTE = memory_note(14, "The customer lives in Berlin.", "issue")


class Harness:
    def __init__(self, *steps: Any, memory: FakeMemoryAccess | None = None) -> None:
        self.model = ScriptedModel(steps)
        self.store = default_store()
        self.recorder = InMemoryRecorder()
        self.memory = memory

    def run(
        self,
        *,
        context_items: Sequence[dict[str, Any]] = (),
        context_notes: Sequence[MemoryNote] = (),
        history: Sequence[dict[str, Any]] = (),
    ) -> list[TurnEvent]:
        return list(
            run_turn(
                model=self.model,
                tool_context=tool_context(1, self.store.transport, memory=self.memory),
                instructions=INSTRUCTIONS,
                history=list(history),
                user_text=QUESTION,
                recorder=self.recorder,
                sleep=RecordingSleep(),
                clock=StepClock(),
                context_items=context_items,
                context_notes=context_notes,
            )
        )


def _block(*notes: MemoryNote) -> dict[str, Any]:
    return memory_block(list(notes))


# The context item


def test_the_context_item_is_sent_before_the_customer_message() -> None:
    block = _block(EMAIL_NOTE)
    harness = Harness(text_reply("I'll email you."))

    harness.run(context_items=[block], context_notes=[EMAIL_NOTE])

    assert harness.model.requests[0].input == [block, {"role": "user", "content": QUESTION}]


def test_the_context_item_comes_before_earlier_turns() -> None:
    block = _block(EMAIL_NOTE)
    history: list[dict[str, Any]] = [
        {"role": "user", "content": "Hello"},
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Hi.", "annotations": []}],
        },
    ]
    harness = Harness(text_reply("Done."))

    harness.run(context_items=[block], context_notes=[EMAIL_NOTE], history=history)

    assert harness.model.requests[0].input == [
        block,
        *history,
        {"role": "user", "content": QUESTION},
    ]


def test_every_request_of_the_turn_starts_with_the_context_item() -> None:
    block = _block(EMAIL_NOTE)
    harness = Harness(
        tool_request(("get_order", {"order_id": 1001}), call_ids=["c1"]),
        text_reply("Order 1001 was delivered."),
    )

    harness.run(context_items=[block], context_notes=[EMAIL_NOTE])

    assert [request.input[0] for request in harness.model.requests] == [block, block]


def test_the_context_item_is_never_recorded() -> None:
    block = _block(EMAIL_NOTE)
    harness = Harness(
        tool_request(("get_order", {"order_id": 1001}), call_ids=["c1"]),
        text_reply("Order 1001 was delivered."),
    )

    harness.run(context_items=[block], context_notes=[EMAIL_NOTE])

    saved = json.dumps([item.item for item in harness.recorder.items])
    assert "prefers email" not in saved
    assert block not in [item.item for item in harness.recorder.items]
    assert harness.recorder.items[0].item == {"role": "user", "content": QUESTION}


def test_the_context_item_is_not_in_the_instructions() -> None:
    harness = Harness(text_reply("Sure."))

    harness.run(context_items=[_block(EMAIL_NOTE)], context_notes=[EMAIL_NOTE])

    assert harness.model.requests[0].instructions == INSTRUCTIONS


def test_without_context_the_input_is_unchanged() -> None:
    harness = Harness(text_reply("Sure."))

    harness.run()

    assert harness.model.requests[0].input == [{"role": "user", "content": QUESTION}]


# Memories events


def test_context_notes_are_reported_first() -> None:
    harness = Harness(text_reply("I'll email you."))

    events = harness.run(
        context_items=[_block(EMAIL_NOTE, BERLIN_NOTE)], context_notes=[EMAIL_NOTE, BERLIN_NOTE]
    )

    assert events == [
        MemoriesEvent(source="context", memories=(EMAIL_NOTE, BERLIN_NOTE)),
        ReplyEvent(text="I'll email you.", outcome="answered"),
    ]


def test_no_memories_event_without_context_notes() -> None:
    harness = Harness(text_reply("Sure."))

    events = harness.run()

    assert events == [ReplyEvent(text="Sure.", outcome="answered")]


def test_a_search_result_with_notes_is_reported_right_after_the_tool_result() -> None:
    memory = FakeMemoryAccess([EMAIL_NOTE])
    harness = Harness(
        tool_request(("search_memory", {"query": "contact"}), call_ids=["s1"]),
        text_reply("You prefer email."),
        memory=memory,
    )

    events = harness.run()

    assert events == [
        ToolCallEvent(call_id="s1", name="search_memory", arguments='{"query": "contact"}'),
        ToolResultEvent(call_id="s1", name="search_memory", ok=True, error=None),
        MemoriesEvent(source="search", memories=(EMAIL_NOTE,)),
        ReplyEvent(text="You prefer email.", outcome="answered"),
    ]


def test_a_search_that_finds_nothing_reports_no_memories_event() -> None:
    harness = Harness(
        tool_request(("search_memory", {"query": "contact"}), call_ids=["s1"]),
        text_reply("I have no saved notes."),
        memory=FakeMemoryAccess(),
    )

    events = harness.run()

    assert not any(isinstance(event, MemoriesEvent) for event in events)


def test_context_and_search_events_both_appear_in_order() -> None:
    memory = FakeMemoryAccess([BERLIN_NOTE])
    harness = Harness(
        tool_request(("search_memory", {"query": "address"}), call_ids=["s1"]),
        text_reply("You live in Berlin."),
        memory=memory,
    )

    events = harness.run(context_items=[_block(EMAIL_NOTE)], context_notes=[EMAIL_NOTE])

    memories = [event for event in events if isinstance(event, MemoriesEvent)]
    assert memories == [
        MemoriesEvent(source="context", memories=(EMAIL_NOTE,)),
        MemoriesEvent(source="search", memories=(BERLIN_NOTE,)),
    ]
    assert events[0] == memories[0]


def test_the_search_result_sent_to_the_model_holds_the_notes_as_data() -> None:
    memory = FakeMemoryAccess([EMAIL_NOTE])
    harness = Harness(
        tool_request(("search_memory", {"query": "contact"}), call_ids=["s1"]),
        text_reply("You prefer email."),
        memory=memory,
    )

    harness.run()

    output_item = harness.model.requests[1].input[-1]
    assert output_item["type"] == "function_call_output"
    assert json.loads(output_item["output"]) == {
        "ok": True,
        "data": [
            {
                "id": 12,
                "type": "preference",
                "text": "The customer prefers email.",
                "saved_on": "2026-11-02",
            }
        ],
    }
