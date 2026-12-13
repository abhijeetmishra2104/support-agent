"""Reading the extraction model's answer into candidate memories.

Local models do not promise structured output, so the answer is checked here, in code:
at most five memories, each with a known type, a text of at most 300 characters and the
two flags, and no other key anywhere. Anything else fails the whole answer; a partly valid
answer is not trusted either.
"""

import re

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agent.memory.types import ExtractionFailed, MemoryType

MAX_CANDIDATES = 5
MAX_CANDIDATE_TEXT = 300

# One fence around the whole answer, with or without a language tag, as models often add.
_CODE_FENCE = re.compile(r"\A```[A-Za-z0-9_-]*[ \t]*\n(?P<body>.*?)\n?```\Z", re.DOTALL)


class Candidate(BaseModel):
    """One fact the model proposes to remember; not yet filtered or stored."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    type: MemoryType
    text: str = Field(max_length=MAX_CANDIDATE_TEXT)
    about_third_party: bool
    contains_payment_or_password: bool


class ExtractionAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    memories: list[Candidate] = Field(max_length=MAX_CANDIDATES)


def parse_candidates(text: str) -> list[Candidate]:
    """The candidates in the model's answer, in order.

    Raises ExtractionFailed("invalid_output") for anything outside the schema. The
    validation error is not chained: its message quotes the answer, which may hold what
    the customer said.
    """
    try:
        answer = ExtractionAnswer.model_validate_json(_strip_code_fence(text))
    except ValidationError:
        raise ExtractionFailed("invalid_output") from None
    return list(answer.memories)


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    match = _CODE_FENCE.match(stripped)
    return match.group("body") if match else stripped
