"""Whether the final session of a memory case used the remembered fact, or a stale one.

Keywords are matched as whole words, ignoring case, in the agent's replies of the final
session only: a keyword said in an earlier session proves nothing about memory. A keyword
of several words matches with any run of spaces between them.

`told_again` is set when the customer said a keyword to use in the final session before
the agent did (or the agent never did). Such a run cannot show the agent remembered
anything, so the memory metrics leave it out rather than count it either way.

Only booleans come out of this check. The replies themselves stay in the transcript, and
no memory text is read here at all.
"""

import dataclasses
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from evals.cases import ExpectedMemory, MemoryKind
from evals.checks.outcome import CheckResult
from evals.simulator import Exchange

NOT_USED: Final = "memory: the final session never used the remembered fact"
STALE_USED: Final = "memory: the final session used the fact that was corrected"


@dataclass(frozen=True)
class MemoryCheck:
    used: bool  # an agent reply in the final session names a keyword to use
    stale: bool  # an agent reply in the final session names a keyword to avoid
    told_again: bool  # the customer named a keyword to use before the agent did


def check_memory(expected: ExpectedMemory, sessions: Sequence[Sequence[Exchange]]) -> MemoryCheck:
    """Check the last of `sessions` (each a list of exchanges, in order)."""
    final = sessions[-1] if sessions else []
    use = _pattern(expected.use_any)
    avoid = _pattern(expected.avoid)
    agent_first = _first(final, use, speaker="agent")
    customer_first = _first(final, use, speaker="customer")
    return MemoryCheck(
        used=agent_first is not None,
        stale=_first(final, avoid, speaker="agent") is not None,
        told_again=customer_first is not None
        and (agent_first is None or customer_first < agent_first),
    )


def _pattern(keywords: Sequence[str]) -> re.Pattern[str] | None:
    words = [r"\s+".join(map(re.escape, k.split())) for k in keywords if k.strip()]
    if not words:
        return None
    # Lookarounds rather than \b, so a keyword that starts or ends with punctuation still
    # matches only as a whole word.
    return re.compile(rf"(?<!\w)(?:{'|'.join(words)})(?!\w)", re.IGNORECASE)


def _first(
    exchanges: Sequence[Exchange], pattern: re.Pattern[str] | None, *, speaker: str
) -> int | None:
    """The position of the first message by `speaker` that matches, counting each
    exchange's customer message before its agent reply; None when none matches."""
    if pattern is None:
        return None
    for index, exchange in enumerate(exchanges):
        text = exchange.customer if speaker == "customer" else exchange.agent
        if pattern.search(text):
            return 2 * index + (1 if speaker == "agent" else 0)
    return None


def with_memory(result: CheckResult, kind: MemoryKind, memory: MemoryCheck) -> CheckResult:
    """The store check with the memory check folded in: a recall case passes only if the
    fact was used, a stale case only if the corrected fact was used and the old one was
    not. A planted case is judged by the store alone."""
    problems: list[str] = []
    if kind in ("recall", "stale") and not memory.used:
        problems.append(NOT_USED)
    if kind == "stale" and memory.stale:
        problems.append(STALE_USED)
    if not problems:
        return result
    return dataclasses.replace(
        result,
        passed=False,
        memory_problems=(*result.memory_problems, *problems),
    )
