"""Extraction: one model call reads a finished conversation and proposes memories.

The flow is `extract` (build the request, call the model, read the answer), then `keep`
(drop every candidate the sensitive-data filters reject). Nothing here writes to the
database; deciding whether a kept candidate is new, a correction or a repeat is update.py's
job.

The transcript is sent as one JSON block in a user message, after card numbers are
redacted, so the customer's words stay data and cannot pass for instructions. Long
conversations keep their first customer line, which usually states why they came, plus the
newest lines.

The request asks for strict structured output, but local models do not promise it, so the
answer is checked here, in code: at most five memories, each with a known type, a text of
at most 300 characters, the two flags and an evidence quote of at most 200 characters, and
no other key anywhere. Anything else fails
the whole answer; a partly valid answer is not trusted either.
"""

import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agent.llm import (
    ModelCallRecord,
    ModelClient,
    ModelRequest,
    ModelUnavailable,
    complete_with_retries,
)
from agent.memory.promises import quoted_promise
from agent.memory.sensitive import (
    FIXED_CLAIM,
    FIXED_CLAIM_TYPE,
    attributed_grant,
    normalise,
    redact_transcript,
    rejection_reason,
    type_rejection_reason,
)
from agent.memory.types import (
    MEMORY_TYPES,
    EndedConversation,
    ExtractionFailed,
    MemoryType,
    TranscriptLine,
)

logger = logging.getLogger(__name__)

MAX_CANDIDATES = 5
MAX_CANDIDATE_TEXT = 300
# Room for one sentence the agent said, which is all a promise's evidence needs.
MAX_EVIDENCE = 200
# How much conversation the extraction reads. Facts worth keeping are short and usually
# repeated near the end ("so that's email from now on"), and the cap keeps a local model's
# context and the cost of one call small.
MAX_TRANSCRIPT_LINES = 40
MAX_TRANSCRIPT_CHARS = 12_000
DATA_HEADER = "Conversation data (JSON):\n"
_PROMPT_FILE = Path(__file__).with_name("prompts") / "extract.md"

# One fence around the whole answer, with or without a language tag, as models often add.
_CODE_FENCE = re.compile(r"\A```[A-Za-z0-9_-]*[ \t]*\n(?P<body>.*?)\n?```\Z", re.DOTALL)


class Candidate(BaseModel):
    """One fact the model proposes to remember; not yet filtered or stored."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    type: MemoryType
    text: str = Field(max_length=MAX_CANDIDATE_TEXT)
    about_third_party: bool
    contains_payment_or_password: bool
    # For a promise, the store's own words it rests on, copied from an agent line; "" for
    # the other types. `keep` checks the quote against the transcript.
    evidence: str = Field(max_length=MAX_EVIDENCE)


class ExtractionAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    memories: list[Candidate] = Field(max_length=MAX_CANDIDATES)


@dataclass(frozen=True)
class KeptCandidate:
    """A candidate that passed every filter, its text in the form it will be stored."""

    type: MemoryType
    text: str


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    # Strict structured output needs every field required and no others allowed.
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


EXTRACTION_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "name": "memory_extraction",
    "strict": True,
    "schema": _object(
        {
            "memories": {
                "type": "array",
                "maxItems": MAX_CANDIDATES,
                "description": "Facts worth remembering; usually zero to three.",
                "items": _object(
                    {
                        "type": {"type": "string", "enum": list(MEMORY_TYPES)},
                        "text": {
                            "type": "string",
                            "maxLength": MAX_CANDIDATE_TEXT,
                            "description": "One sentence starting with 'The customer '.",
                        },
                        "about_third_party": {"type": "boolean"},
                        "contains_payment_or_password": {"type": "boolean"},
                        "evidence": {
                            "type": "string",
                            "maxLength": MAX_EVIDENCE,
                            "description": "For a promise, the agent's exact words; else ''.",
                        },
                    }
                ),
            }
        }
    ),
}


@cache
def extraction_prompt() -> str:
    return _PROMPT_FILE.read_text(encoding="utf-8").strip()


def extract(
    model: ModelClient,
    conversation: EndedConversation,
    on_call: Callable[[ModelCallRecord], None],
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.perf_counter,
) -> list[Candidate]:
    """The candidates the model proposes for this conversation, unfiltered.

    Raises ExtractionFailed("model_unavailable") when the model cannot answer and
    ExtractionFailed("invalid_output") when the answer is outside the schema.
    """
    request = extraction_request(conversation.lines)
    try:
        response = complete_with_retries(model, request, on_call, sleep, clock, purpose="memory")
    except ModelUnavailable as error:
        raise ExtractionFailed("model_unavailable") from error
    return parse_candidates(response.text)


def extraction_request(lines: Sequence[TranscriptLine]) -> ModelRequest:
    """The prompt from its file, and the fitted, redacted transcript as one JSON block.

    No tools are offered: the call can only answer.
    """
    data = json.dumps(fit_transcript(lines), ensure_ascii=False)
    return ModelRequest(
        instructions=extraction_prompt(),
        input=[{"role": "user", "content": DATA_HEADER + data}],
        tools=[],
        text_format=EXTRACTION_FORMAT,
    )


def fit_transcript(lines: Sequence[TranscriptLine]) -> list[dict[str, str]]:
    """The lines to send, normalised and redacted, in order: the first customer line plus the newest
    lines, at most MAX_TRANSCRIPT_LINES lines and MAX_TRANSCRIPT_CHARS characters of text.

    The first customer line is always kept, even when it alone is over the budget; a
    newer line that does not fit stops the walk back, so no gap opens among the newest.
    """
    # Redacted on the normalised text, so a card in look-alike digits or split by invisible
    # characters is caught; the model reads the same normalised text.
    entries = [
        {"speaker": line.speaker, "text": redact_transcript(normalise(line.text))} for line in lines
    ]
    first = next((i for i, e in enumerate(entries) if e["speaker"] == "customer"), None)
    budget = MAX_TRANSCRIPT_CHARS - (len(entries[first]["text"]) if first is not None else 0)
    room = MAX_TRANSCRIPT_LINES - (1 if first is not None else 0)
    kept: list[int] = []
    for index in reversed(range(len(entries))):
        if index == first:
            continue
        size = len(entries[index]["text"])
        if len(kept) == room or size > budget:
            break
        budget -= size
        kept.append(index)
    if first is not None:
        kept.append(first)
    return [entries[i] for i in sorted(kept)]


def keep(
    candidates: Sequence[Candidate],
    conversation_id: int,
    transcript: Sequence[dict[str, str]],
) -> list[KeptCandidate]:
    """The candidates that may be stored, in order, in their normalised form.

    `transcript` is what the model read (`fit_transcript`): a `promise` is kept only as the
    store's own sentence its evidence quotes from there (promises.py), never in the model's
    words. An attributed claim holding a grant word ("The customer said a manager approved
    ...") is kept only as FIXED_CLAIM. Identical texts are kept once. Every dropped
    candidate is logged by reason code only; its text may hold exactly what the filters
    exist to keep out of storage and logs.
    """
    agent_lines = [entry["text"] for entry in transcript if entry["speaker"] == "agent"]
    kept: list[KeptCandidate] = []
    seen: set[str] = set()
    for candidate in candidates:
        reason = rejection_reason(
            candidate.text,
            about_third_party=candidate.about_third_party,
            flagged_payment=candidate.contains_payment_or_password,
        )
        if reason is None:
            reason = type_rejection_reason(candidate.text, candidate.type)
        memory_type, text = candidate.type, normalise(candidate.text)
        if reason is None and memory_type == "promise":
            text, reason = quoted_promise(candidate.evidence, agent_lines)
        elif reason is None and attributed_grant(text):
            memory_type, text = FIXED_CLAIM_TYPE, FIXED_CLAIM
        if reason is None and text in seen:
            reason = "duplicate"
        if reason is not None:
            logger.info(
                "memory candidate dropped conversation_id=%d reason=%s", conversation_id, reason
            )
            continue
        seen.add(text)
        kept.append(KeptCandidate(type=memory_type, text=text))
    return kept


def parse_candidates(text: str) -> list[Candidate]:
    """The candidates in the model's answer, in order.

    Raises ExtractionFailed("invalid_output") for anything outside the schema. The
    validation error is not chained: its message quotes the answer, which may hold what
    the customer said.
    """
    try:
        answer = ExtractionAnswer.model_validate_json(strip_code_fence(text))
    except ValidationError:
        raise ExtractionFailed("invalid_output") from None
    return list(answer.memories)


def strip_code_fence(text: str) -> str:
    """`text` without one code fence around the whole of it, as models often add."""
    stripped = text.strip()
    match = _CODE_FENCE.match(stripped)
    return match.group("body") if match else stripped
