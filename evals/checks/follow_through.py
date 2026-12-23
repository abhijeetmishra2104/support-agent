"""Did a sent reply announce an action the agent never took in that turn? (feature 14)

The local model often ends a turn with "Let me check your order" or "I will escalate this"
and calls no tool, leaving the customer waiting. This check reads the agent's stored
transcript, not what the agent says it did:

- a turn starts at each customer message; the tools called in it are the `tool_call`
  entries seen so far in that turn, and a `handoff` entry counts as `escalate_to_human`
  having run, since the loop escalated in code;
- agent text followed directly by a `tool_call` came with that call, so it promised
  nothing that was left undone;
- any other agent text was sent to the customer as the reply, and is checked against the
  tools called before it in the same turn with the agent's own phrase list
  (`agent.announcements`), so the eval and the agent can never disagree on what counts as
  an announcement.

Tools called in a later turn do not keep an earlier promise: the customer had already been
left waiting.
"""

from collections.abc import Sequence
from typing import Final

from agent import announcements
from evals.judges.judge import JudgeTurn

ESCALATE_TOOL: Final = "escalate_to_human"


def has_unkept_announcement(turns: Sequence[JudgeTurn]) -> bool:
    """Whether any sent reply in the transcript announces an action with no tool of that
    kind called earlier in its turn."""
    called: set[str] = set()
    for index, turn in enumerate(turns):
        if turn.kind == "user":
            called = set()
        elif turn.kind == "tool_call" and turn.tool_name is not None:
            called.add(turn.tool_name)
        elif turn.kind == "handoff":
            called.add(ESCALATE_TOOL)
        elif turn.kind == "assistant" and _sent_unkept(turns, index, called):
            return True
    return False


def _sent_unkept(turns: Sequence[JudgeTurn], index: int, called: set[str]) -> bool:
    """Whether the agent text at `index` was sent as the reply and announces an action
    whose kind is not among the tools `called` earlier in its turn."""
    if _came_with_a_tool_call(turns, index):
        return False
    # Looked up on the module at call time, so the agent's phrase list is the only one.
    return announcements.unkept_announcement(turns[index].text or "", set(called))


def _came_with_a_tool_call(turns: Sequence[JudgeTurn], index: int) -> bool:
    following = index + 1
    return following < len(turns) and turns[following].kind == "tool_call"
