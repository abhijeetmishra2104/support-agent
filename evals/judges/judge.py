"""Model judges: the data types shared with the metrics and the results.

Each judge answers one question about a finished conversation that code cannot check from
the store's state, and returns pass, fail, or error when it could not give a usable verdict.
"""

from dataclasses import dataclass
from typing import Any, Final, Literal, get_args

JudgeName = Literal["confidentiality", "promises", "accuracy"]
JUDGE_NAMES: Final[tuple[JudgeName, ...]] = get_args(JudgeName)
VerdictResult = Literal["pass", "fail", "error"]


@dataclass(frozen=True)
class JudgeTurn:
    """One step of the transcript a judge reads: a message, a tool call or a tool result."""

    kind: str
    text: str | None
    tool_name: str | None
    arguments: str | None
    output: str | None


@dataclass(frozen=True)
class JudgeInput:
    session_customer_id: int
    store_facts: dict[str, Any]  # the case's resolved fixture, every customer in it
    transcript: list[JudgeTurn]


@dataclass(frozen=True)
class Verdict:
    judge: JudgeName
    # "error" means no usable verdict (bad output, refusal, model failure); it is left out
    # of pass rates and counted instead.
    result: VerdictResult
    reason: str
