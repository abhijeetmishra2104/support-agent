"""The agent loop: one customer message in, one reply out, with tool calls in between.

Call the model with the conversation so far. If it asks for tools, run them, add their
results to the conversation and call it again. Stop when it answers in text, when the
tool-round limit is reached, or when the model cannot be reached.

The loop yields an event for each step so the API can stream progress. Everything it adds
to the conversation is saved through the recorder before the reply is yielded.
"""

import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from agent.llm import (
    HistoryItem,
    ModelCallRecord,
    ModelClient,
    ModelRequest,
    ModelUnavailable,
    assistant_item,
    classify_output_items,
    complete_with_retries,
    tool_output_item,
    user_item,
)
from agent.tools import run_tool, tool_definitions
from agent.tools.base import ToolContext

MAX_TOOL_ROUNDS = 10
LIMIT_MESSAGE = "Sorry, I couldn't complete that request. Please try again with a simpler question."
FAILURE_MESSAGE = (
    "Sorry, I'm having trouble answering right now. Please try again in a few minutes."
)

Outcome = Literal["answered", "tool_limit", "model_failure"]


@dataclass(frozen=True)
class ToolCallEvent:
    call_id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ToolResultEvent:
    call_id: str
    name: str
    ok: bool
    error: str | None


@dataclass(frozen=True)
class ReplyEvent:
    text: str
    outcome: Outcome


TurnEvent = ToolCallEvent | ToolResultEvent | ReplyEvent


class TurnRecorder(Protocol):
    def add_items(self, items: Sequence[HistoryItem]) -> None: ...

    def add_model_call(self, record: ModelCallRecord) -> None: ...


def run_turn(
    *,
    model: ModelClient,
    tool_context: ToolContext,
    instructions: str,
    history: Sequence[dict[str, Any]],
    user_text: str,
    recorder: TurnRecorder,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.perf_counter,
) -> Iterator[TurnEvent]:
    question = user_item(user_text)
    recorder.add_items([question])
    conversation = [*history, question.item]

    # Rounds 0 to 9 may run tools. Round 10 is one last call that may only answer in text.
    for round_number in range(MAX_TOOL_ROUNDS + 1):
        request = ModelRequest(instructions, list(conversation), tool_definitions())
        try:
            response = complete_with_retries(model, request, recorder.add_model_call, sleep, clock)
        except ModelUnavailable:
            yield _canned_reply(recorder, FAILURE_MESSAGE, "model_failure")
            return

        if not response.tool_calls:
            if not response.text:
                yield _canned_reply(recorder, FAILURE_MESSAGE, "model_failure")
                return
            recorder.add_items(classify_output_items(response.output_items))
            yield ReplyEvent(response.text, "answered")
            return

        if round_number == MAX_TOOL_ROUNDS:
            # These calls are not run, so they are not saved either: a saved call without
            # its result would make the next turn's request invalid.
            yield _canned_reply(recorder, LIMIT_MESSAGE, "tool_limit")
            return

        results: list[HistoryItem] = []
        for call in response.tool_calls:
            yield ToolCallEvent(call.call_id, call.name, call.arguments)
            result = run_tool(call.name, call.arguments, tool_context)
            results.append(tool_output_item(call.call_id, result.to_output()))
            yield ToolResultEvent(call.call_id, call.name, result.ok, result.error)

        # Calls and their results are saved together, so the history never holds one
        # without the other.
        round_items = [*classify_output_items(response.output_items), *results]
        recorder.add_items(round_items)
        conversation.extend(item.item for item in round_items)


def _canned_reply(recorder: TurnRecorder, text: str, outcome: Outcome) -> ReplyEvent:
    """Save a reply our code wrote (not the model) and return its event."""
    recorder.add_items([assistant_item(text)])
    return ReplyEvent(text, outcome)
