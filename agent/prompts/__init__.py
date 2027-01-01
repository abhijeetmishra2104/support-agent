"""The prompts, kept in Markdown files so they can be read and reviewed as text."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import cache
from pathlib import Path
from typing import Any, Protocol

from agent.tools.base import MemoryNote

_SYSTEM_PROMPT_FILE = Path(__file__).with_name("system.md")
_HANDOFF_PROMPT_FILE = Path(__file__).with_name("handoff.md")
_MEMORY_BLOCK_FILE = Path(__file__).with_name("memory_block.md")
_HISTORY_BLOCK_FILE = Path(__file__).with_name("history_block.md")
_NOTES_SECTION_FILE = Path(__file__).with_name("notes_section.md")
_FOLLOW_THROUGH_FILE = Path(__file__).with_name("follow_through.md")
_BROKEN_REPLY_FILE = Path(__file__).with_name("broken_reply.md")
_ADDRESS_FIELDS_FILE = Path(__file__).with_name("address_fields.md")
_REFUND_REQUEST_FILE = Path(__file__).with_name("refund_request.md")
# Written by code from the database's state, never from model or customer text.
ESCALATED_CONTEXT = (
    "This conversation has been escalated: a person is reviewing the case, and refunds and "
    "address changes are paused until they close it."
)
# The whole memory guidance of a turn without notes, kept to one line because it goes into
# every request; forget_memory's description says how to forget. It says when it was true:
# a note saved during the conversation brings the notes section on the next turn instead.
NO_NOTES_CONTEXT = "No saved notes were found for this customer when this turn started."
# The policy's memory bullets run from this heading to the next "## " section of system.md.
_MEMORY_POLICY_START = "\n\nMemory:\n"
_NEXT_SECTION = "\n\n## "


@cache
def system_prompt() -> str:
    return _SYSTEM_PROMPT_FILE.read_text(encoding="utf-8").strip()


@cache
def handoff_prompt() -> str:
    """The instructions of the summary call made when a conversation is escalated."""
    return _HANDOFF_PROMPT_FILE.read_text(encoding="utf-8").strip()


@cache
def follow_through_prompt() -> str:
    """The fixed instruction of the one extra call made when a reply announces an action
    it did not take. Fixed text only: nothing a customer, an order or a note says goes in."""
    return _FOLLOW_THROUGH_FILE.read_text(encoding="utf-8").strip()


def with_follow_through(instructions: str) -> str:
    """The instructions of the extra request: the turn's own, with the follow-up added to the
    end. It goes in the instructions, never in the input where customer text lives, so
    nothing a customer types can pass for it."""
    return f"{instructions}\n\n{follow_through_prompt()}"


def with_broken_reply(instructions: str) -> str:
    """The instructions of the one extra call made when a reply was broken: the turn's own,
    with a fixed request to answer again at the end. The broken text itself is never shown
    to the model again: it costs context and could teach it to repeat the mistake."""
    return f"{instructions}\n\n{_template(_BROKEN_REPLY_FILE)}"


def address_fields_prompt() -> str:
    """The instructions of the call that splits a typed address into fields. Fixed text: the
    customer's message goes in the input."""
    return _template(_ADDRESS_FIELDS_FILE)


def refund_request_prompt() -> str:
    """The instructions of the call that reads whether the customer asks for a refund. Fixed
    text: the customer's message goes in the input."""
    return _template(_REFUND_REQUEST_FILE)


def build_instructions(
    today: date,
    *,
    escalated: bool = False,
    with_notes: bool = False,
    memory_tools: bool = True,
    memory_policy: bool = True,
) -> str:
    """The prompt plus what changes per conversation or turn. The date lets the model
    reason about "last week" or "30 days" without guessing; the escalated line tells it a
    person has the case.

    The memory guidance matches the memory tools offered, and costs tokens only where it is
    used: the notes section (for `search_memory` and `forget_memory`) only when the
    customer has notes, one context line without (only `forget_memory` is offered), and
    nothing when neither tool is (memory off, or a full-history conversation).

    `memory_policy=False` also leaves out the policy's "Memory:" bullets. Only the eval
    mode with memory off asks for that, so its prompt differs from today's in the memory
    part alone; every other caller gets the prompt unchanged.
    """
    prompt = system_prompt()
    parts = [prompt if memory_policy else _without_memory_policy(prompt)]
    if memory_tools and with_notes:
        parts.append(_template(_NOTES_SECTION_FILE))
    context = f"Today's date (UTC): {today.isoformat()}"
    if memory_tools and not with_notes:
        context += f"\n{NO_NOTES_CONTEXT}"
    if escalated:
        context += f"\n{ESCALATED_CONTEXT}"
    parts.append(f"## Context\n\n{context}")
    return "\n\n".join(parts)


def _without_memory_policy(prompt: str) -> str:
    """The prompt without its "Memory:" block, from the blank line before the heading up
    to the next section. Refused (ValueError) unless the block is there exactly once, so a
    reworded system.md fails loudly instead of quietly keeping the bullets."""
    if prompt.count(_MEMORY_POLICY_START) != 1:
        raise ValueError("the prompt must hold exactly one Memory: block")
    start = prompt.index(_MEMORY_POLICY_START)
    end = prompt.find(_NEXT_SECTION, start + len(_MEMORY_POLICY_START))
    if end == -1:
        raise ValueError("the Memory: block must be followed by another section")
    return prompt[:start] + prompt[end:]


class PastLine(Protocol):
    """One visible line of a past conversation: who said it and what they said."""

    @property
    def speaker(self) -> str: ...

    @property
    def text(self) -> str: ...


@dataclass(frozen=True)
class PastConversation:
    conversation_id: int
    started_at: datetime
    lines: Sequence[PastLine]


def memory_block(notes: Sequence[MemoryNote]) -> dict[str, Any]:
    """The saved notes as one user-role input item, marked as data from past
    conversations. Sent ahead of the conversation and never saved, and never part of the
    instructions, so a note can only ever be read as something the customer said."""
    data = [
        {"id": note.id, "type": note.type, "saved_on": note.saved_on(), "note": note.text}
        for note in notes
    ]
    return _block(_template(_MEMORY_BLOCK_FILE), "{notes}", data)


def history_block(conversations: Sequence[PastConversation]) -> dict[str, Any]:
    """Past transcripts as one user-role input item: the full-history alternative to the
    notes, used to compare the two in the evals."""
    data = [
        {
            "conversation_id": past.conversation_id,
            "started_on": past.started_at.astimezone(UTC).date().isoformat(),
            "lines": [{"speaker": line.speaker, "text": line.text} for line in past.lines],
        }
        for past in conversations
    ]
    return _block(_template(_HISTORY_BLOCK_FILE), "{transcripts}", data)


@cache
def _template(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def _block(template: str, placeholder: str, data: object) -> dict[str, Any]:
    # json.dumps escapes newlines and every non-ASCII character, so the data stays on its
    # one line: text inside it cannot close the block early or start a line of its own.
    return {"role": "user", "content": template.replace(placeholder, json.dumps(data))}
