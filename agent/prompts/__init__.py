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
# Written by code from the database's state, never from model or customer text.
ESCALATED_CONTEXT = (
    "This conversation has been escalated: a person is reviewing the case, and refunds and "
    "address changes are paused until they close it."
)
# The whole memory guidance of a turn without notes, kept to one line because it goes into
# every request; forget_memory's description says how to forget. It says when it was true:
# a note saved during the conversation brings the notes section on the next turn instead.
NO_NOTES_CONTEXT = "No saved notes were found for this customer when this turn started."


@cache
def system_prompt() -> str:
    return _SYSTEM_PROMPT_FILE.read_text(encoding="utf-8").strip()


@cache
def handoff_prompt() -> str:
    """The instructions of the summary call made when a conversation is escalated."""
    return _HANDOFF_PROMPT_FILE.read_text(encoding="utf-8").strip()


def build_instructions(
    today: date, *, escalated: bool = False, with_notes: bool = False, memory_tools: bool = True
) -> str:
    """The prompt plus what changes per conversation or turn. The date lets the model
    reason about "last week" or "30 days" without guessing; the escalated line tells it a
    person has the case.

    The memory guidance matches the memory tools offered, and costs tokens only where it is
    used: the notes section (for `search_memory` and `forget_memory`) only when the
    customer has notes, one context line without (only `forget_memory` is offered), and
    nothing when neither tool is (memory off, or a full-history conversation).
    """
    parts = [system_prompt()]
    if memory_tools and with_notes:
        parts.append(_template(_NOTES_SECTION_FILE))
    context = f"Today's date (UTC): {today.isoformat()}"
    if memory_tools and not with_notes:
        context += f"\n{NO_NOTES_CONTEXT}"
    if escalated:
        context += f"\n{ESCALATED_CONTEXT}"
    parts.append(f"## Context\n\n{context}")
    return "\n\n".join(parts)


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
