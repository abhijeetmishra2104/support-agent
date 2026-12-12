"""The prompts, kept in Markdown files so they can be read and reviewed as text."""

from datetime import date
from functools import cache
from pathlib import Path

_SYSTEM_PROMPT_FILE = Path(__file__).with_name("system.md")
_HANDOFF_PROMPT_FILE = Path(__file__).with_name("handoff.md")
# Written by code from the database's state, never from model or customer text.
ESCALATED_CONTEXT = (
    "This conversation has been escalated: a person is reviewing the case, and refunds and "
    "address changes are paused until they close it."
)


@cache
def system_prompt() -> str:
    return _SYSTEM_PROMPT_FILE.read_text(encoding="utf-8").strip()


@cache
def handoff_prompt() -> str:
    """The instructions of the summary call made when a conversation is escalated."""
    return _HANDOFF_PROMPT_FILE.read_text(encoding="utf-8").strip()


def build_instructions(today: date, *, escalated: bool = False) -> str:
    """The prompt plus facts that change per turn. The date lets the model reason about
    "last week" or "30 days" without guessing; the escalated line tells it a person has the
    case."""
    context = f"Today's date (UTC): {today.isoformat()}"
    if escalated:
        context += f"\n{ESCALATED_CONTEXT}"
    return f"{system_prompt()}\n\n## Context\n\n{context}"
