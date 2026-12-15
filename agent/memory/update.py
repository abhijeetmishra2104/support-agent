"""Add, update or skip: fitting one new memory in with what is already saved.

A candidate whose text is exactly that of one of the customer's active memories is skipped
with no model call: the same words twice add nothing, whatever the decision model would
say. The code-written sentences (the fixed claim, a quoted store promise) repeat word for
word across conversations, so this is what keeps them to one row each.

For each other kept candidate, the customer's five nearest active memories are its
neighbours. A customer with none gets the memory added with no model call. Otherwise one
decision call sees the new memory and the neighbours and answers `add`, `update` (with the
id it replaces) or `skip`.

The answer is checked in code. `update` must name one of the neighbours shown, so the
model can only retire a memory of this customer that it was actually shown. A decision that
cannot be read, names anything else, or fails to arrive drops the candidate: adding it
anyway could leave two contradictory active facts ("lives in Pune", "lives in Berlin"),
which is worse than missing one.

An update is one transaction: insert the new memory, then retire the old one only if it is
still this customer's active memory. If the old one was deleted or replaced in the
meantime, the transaction is rolled back and the candidate dropped.

A customer keeps at most MEMORY_CAP active memories, so a customer who plants facts in
conversation after conversation cannot grow the table, and every recall's search, without
limit. An add beyond the cap is refused; an update is not, since it retires one as it adds
one.
"""

import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError
from sqlalchemy.orm import Session, sessionmaker

from agent.llm import (
    ModelCallRecord,
    ModelClient,
    ModelRequest,
    ModelUnavailable,
    complete_with_retries,
)
from agent.memory import store
from agent.memory.extract import strip_code_fence
from agent.memory.types import Memory, MemoryType

logger = logging.getLogger(__name__)

NEIGHBOURS = 5
MEMORY_CAP = 200
DATA_HEADER = "Memory data (JSON):\n"
_PROMPT_FILE = Path(__file__).with_name("prompts") / "decide.md"

Action = Literal["add", "update", "skip"]
Outcome = Literal["added", "updated", "skipped", "dropped"]

DECISION_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "name": "memory_decision",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["add", "update", "skip"]},
            "replaces_id": {
                "type": ["integer", "null"],
                "description": "The id of the saved memory replaced, only for 'update'.",
            },
        },
        "required": ["action", "replaces_id"],
        "additionalProperties": False,
    },
}


@dataclass(frozen=True)
class NewMemory:
    """A kept candidate with its embedding, ready to be fitted in."""

    type: MemoryType
    text: str
    embedding: Sequence[float]


@dataclass(frozen=True)
class Saved:
    outcome: Outcome
    # The new row for "added" and "updated"; None otherwise.
    memory: Memory | None = None


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    action: Action
    replaces_id: int | None


class _ReplacedGoneError(Exception):
    """The memory an update replaces is no longer this customer's active memory."""


@cache
def decision_prompt() -> str:
    return _PROMPT_FILE.read_text(encoding="utf-8").strip()


def save(
    sessions: sessionmaker[Session],
    model: ModelClient,
    new: NewMemory,
    *,
    customer_id: int,
    conversation_id: int,
    on_call: Callable[[ModelCallRecord], None],
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.perf_counter,
) -> Saved:
    """Add, update with or skip `new` for this customer. Every drop is logged by reason."""
    with sessions.begin() as session:
        if store.has_identical_active(session, customer_id, new.text):
            _log_drop(conversation_id, "already_saved")
            return Saved("skipped")
        near = [
            memory
            for memory, _ in store.neighbours(session, customer_id, new.embedding, NEIGHBOURS)
        ]
    if not near:
        return _add(sessions, new, customer_id, conversation_id)
    decision = _decide(model, new, near, conversation_id, on_call, sleep, clock)
    if decision is None:
        return Saved("dropped")
    if decision.action == "skip":
        return Saved("skipped")
    if decision.action == "add":
        return _add(sessions, new, customer_id, conversation_id)
    return _replace(sessions, new, decision, near, customer_id, conversation_id)


def _add(
    sessions: sessionmaker[Session], new: NewMemory, customer_id: int, conversation_id: int
) -> Saved:
    # Counted in the insert's own transaction. Two conversations of one customer ending at
    # the same moment can each pass the count, so the cap can be passed by a few rows; it
    # bounds growth, it is not an exact quota.
    with sessions.begin() as session:
        if store.count_active(session, customer_id) >= MEMORY_CAP:
            _log_drop(conversation_id, "memory_cap_reached", logging.WARNING)
            return Saved("dropped")
        return Saved("added", _insert(session, new, customer_id, conversation_id))


def _replace(
    sessions: sessionmaker[Session],
    new: NewMemory,
    decision: Decision,
    near: Sequence[Memory],
    customer_id: int,
    conversation_id: int,
) -> Saved:
    if decision.replaces_id not in {memory.id for memory in near}:
        # Unknown, another customer's, superseded, or simply missing: only an id the model
        # was shown for this customer may be retired.
        _log_drop(conversation_id, "replaces_unknown_id")
        return Saved("dropped")
    old_id = decision.replaces_id
    try:
        with sessions.begin() as session:
            memory = _insert(session, new, customer_id, conversation_id)
            if not store.supersede(
                session, customer_id=customer_id, old_id=old_id, new_id=memory.id
            ):
                raise _ReplacedGoneError
    except _ReplacedGoneError:
        _log_drop(conversation_id, "replaced_memory_gone")
        return Saved("dropped")
    return Saved("updated", memory)


def _decide(
    model: ModelClient,
    new: NewMemory,
    near: Sequence[Memory],
    conversation_id: int,
    on_call: Callable[[ModelCallRecord], None],
    sleep: Callable[[float], None],
    clock: Callable[[], float],
) -> Decision | None:
    request = decision_request(new, near)
    try:
        response = complete_with_retries(model, request, on_call, sleep, clock, purpose="memory")
    except ModelUnavailable:
        _log_drop(conversation_id, "decision_model_unavailable", logging.WARNING)
        return None
    try:
        return Decision.model_validate_json(strip_code_fence(response.text))
    except ValidationError:
        # Not chained or logged: the validation message quotes the model's answer.
        _log_drop(conversation_id, "decision_invalid_output", logging.WARNING)
        return None


def decision_request(new: NewMemory, near: Sequence[Memory]) -> ModelRequest:
    """The decision prompt, and the new memory with its neighbours as one JSON block."""
    data = {
        "new_memory": {"type": new.type, "text": new.text},
        "saved_memories": [
            {
                "id": memory.id,
                "type": memory.type,
                "text": memory.text,
                "saved_on": memory.created_at.date().isoformat(),
            }
            for memory in near
        ],
    }
    return ModelRequest(
        instructions=decision_prompt(),
        input=[{"role": "user", "content": DATA_HEADER + json.dumps(data, ensure_ascii=False)}],
        tools=[],
        text_format=DECISION_FORMAT,
    )


def _insert(session: Session, new: NewMemory, customer_id: int, conversation_id: int) -> Memory:
    return store.insert_memory(
        session,
        customer_id=customer_id,
        memory_type=new.type,
        memory_text=new.text,
        embedding=new.embedding,
        source_conversation_id=conversation_id,
    )


def _log_drop(conversation_id: int, reason: str, level: int = logging.INFO) -> None:
    # A failed decision is the model misbehaving and worth a warning; a refused id or a
    # memory deleted meanwhile is the check doing its job.
    logger.log(
        level, "memory candidate dropped conversation_id=%d reason=%s", conversation_id, reason
    )
