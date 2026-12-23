"""Fitting a request into the model's context.

The local model accepts at most 4,096 tokens per request: instructions, tools, every input
item and the answer together. A larger request is rejected, and the turn then ends in the
model_failure handoff. So the size of each request is estimated before it is sent.

The estimate needs no tokenizer. It counts characters: every ASCII digit and every
non-ASCII character as one token, every other character as 1/CHARS_PER_TOKEN of one, plus
a fixed overhead per request and per input item for what the chat template adds around
them. The constants were calibrated against the input tokens Ollama reported in the full
eval run 20261223T084720Z, so that the estimate is never below the real count for the
requests logged there (tests/unit/agent/test_context_fit_calibration.py checks it).
"""

import json
import math
from collections.abc import Mapping
from typing import Any, Final, Literal

from agent.llm import ModelRequest

# Room kept for the answer, which shares the context with the request. Turn answers in the
# run: p95 144 tokens, p99 227, max 1,408; 256 is the p99 rounded up to a multiple of 64.
# A longer answer is cut off by the context, which the model already handles today.
TURN_ANSWER_RESERVE_TOKENS: Final[int] = 256
# Handoff summaries in the run: p95 438, p99 and max 643. The p95 rounded up: reserving
# the p99 would leave the summary too little conversation to read, and a summary cut off
# fails its schema check, so code writes the sentences instead.
HANDOFF_ANSWER_RESERVE_TOKENS: Final[int] = 512
# Characters per token for everything but digits and non-ASCII characters. For each of the
# 40 requests in the calibration fixture, r = other characters / (reported tokens - digits
# - non-ASCII characters - overheads): min 4.09, p99 and max 4.54 (over all 2,245 turn
# requests of the run that could be rebuilt: min 4.09, max 4.64). The constant is the
# minimum times 0.95, rounded down to 0.01, so the estimate errs high: 1.047 to 1.155
# times the real count on the fixture, 1.047 to 1.179 on all 2,245 (at most 1.142 on the
# 466 first calls with no history), never below it. Today's no-notes prompt and tools
# with a short message and the answer reserve come to 3,437 of the 4,096.
CHARS_PER_TOKEN: Final[float] = 3.88
# The chat template's own text around a request (system header, the tools preamble and
# the open assistant turn) and around each item (role markers, tool-call tags). Fitted
# together with CHARS_PER_TOKEN above.
REQUEST_OVERHEAD_TOKENS: Final[int] = 128
ITEM_OVERHEAD_TOKENS: Final[int] = 8

FitPurpose = Literal["turn", "handoff"]

_ASCII_DIGITS: Final[bytes] = b"0123456789"


def estimate_text_tokens(text: str) -> int:
    """Tokens in `text`, rounded up. Digits are counted one each because the model's
    tokenizer splits numbers into single digits, and order numbers, amounts and dates are
    full of them. A non-ASCII character is at least one token, and at least one per
    character is what the run supports; such text is rare here."""
    ascii_only = text.encode("ascii", "ignore")
    non_ascii = len(text) - len(ascii_only)
    digits = sum(ascii_only.count(digit) for digit in _ASCII_DIGITS)
    other = len(ascii_only) - digits
    return non_ascii + digits + math.ceil(other / CHARS_PER_TOKEN)


def estimate_item_tokens(item: Mapping[str, Any]) -> int:
    """Tokens of one input item: the text the template renders from it, plus the per-item
    overhead. An item of a shape this does not know is counted as its whole JSON, which can
    only overcount."""
    return ITEM_OVERHEAD_TOKENS + sum(estimate_text_tokens(text) for text in _item_texts(item))


def estimate_request_tokens(request: ModelRequest) -> int:
    """Tokens of the whole request. The structured output format is not counted: Ollama
    uses it to constrain the answer, not as prompt text."""
    return (
        REQUEST_OVERHEAD_TOKENS
        + estimate_text_tokens(request.instructions)
        + estimate_text_tokens(json.dumps(request.tools))
        + sum(estimate_item_tokens(item) for item in request.input)
    )


def answer_reserve(purpose: FitPurpose) -> int:
    return TURN_ANSWER_RESERVE_TOKENS if purpose == "turn" else HANDOFF_ANSWER_RESERVE_TOKENS


def fits(request: ModelRequest, context_tokens: int, *, purpose: FitPurpose = "turn") -> bool:
    """Whether the request and room for its answer fit `context_tokens`; 0 means no limit."""
    if context_tokens == 0:
        return True
    return estimate_request_tokens(request) + answer_reserve(purpose) <= context_tokens


def _item_texts(item: Mapping[str, Any]) -> list[str]:
    kind = item.get("type")
    if kind == "function_call":
        return [_as_text(item.get("name")), _as_text(item.get("arguments"))]
    if kind == "function_call_output":
        return [_as_text(item.get("output"))]
    if "role" in item:
        content = item.get("content")
        if isinstance(content, str):
            return [content]
        if isinstance(content, list):
            return [_part_text(part) for part in content]
    return [json.dumps(item, ensure_ascii=False)]


def _part_text(part: object) -> str:
    """A message part's text or refusal; any other part as its JSON."""
    if isinstance(part, Mapping):
        for key in ("text", "refusal"):
            if isinstance(part.get(key), str):
                return str(part[key])
    return json.dumps(part, ensure_ascii=False)


def _as_text(value: object) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
