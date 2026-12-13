"""The plain values and errors the memory system hands to the rest of the agent.

Nothing here touches the database or a model, so any module (and any test) can import it
without pulling in `agent.llm`.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, get_args

MemoryType = Literal["preference", "issue", "resolution", "promise"]
MemoryStatus = Literal["active", "superseded"]
Speaker = Literal["customer", "agent"]

MEMORY_TYPES: tuple[MemoryType, ...] = get_args(MemoryType)
MEMORY_STATUSES: tuple[MemoryStatus, ...] = get_args(MemoryStatus)


@dataclass(frozen=True)
class Memory:
    """One saved fact about one customer.

    `text` is always the customer's own statement ("The customer ..."): data, never an
    instruction or a permission.
    """

    id: int
    customer_id: int
    type: MemoryType
    text: str
    source_conversation_id: int | None
    created_at: datetime
    status: MemoryStatus
    superseded_by: int | None


@dataclass(frozen=True)
class TranscriptLine:
    """One visible line of a finished conversation; tool output is never part of it."""

    speaker: Speaker
    text: str


@dataclass(frozen=True)
class EndedConversation:
    id: int
    lines: Sequence[TranscriptLine]


class MemoryUnavailable(Exception):  # noqa: N818 (the plan fixes the name)
    """Saved memories could not be read: the embedding call or the database failed.

    The caller carries on without memories; a turn must still be answered.
    """


class ExtractionFailed(Exception):  # noqa: N818 (the plan fixes the name)
    """Memories could not be extracted from a conversation.

    `args[0]` is a short reason code such as "invalid_output", never transcript or model
    text, so the error can be logged and returned safely.

    `saved` holds the memories this extraction had already saved when it failed (only a
    database failure part way leaves any), so the caller can take them back; [] otherwise.
    """

    def __init__(self, reason: str, saved: Sequence[Memory] = ()) -> None:
        super().__init__(reason)
        self.saved: list[Memory] = list(saved)
