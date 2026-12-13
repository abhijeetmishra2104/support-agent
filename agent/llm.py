"""The model client: the only module that imports the OpenAI SDK.

Everything else talks to the model through `ModelClient`, `ModelRequest` and `ModelResponse`,
so tests can swap in a scripted model and the rest of the agent never sees SDK types.

The Responses API is called statelessly (`store=False`): our database holds the history and
every call replays it. Retries are written here by hand, with the SDK's own retries turned
off, so each attempt is timed, logged and recorded as its own `model_calls` row.
"""

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, cast

import httpx2
import openai
from openai.types.responses import (
    Response,
    ResponseFunctionToolCall,
    ResponseInputParam,
    ResponseOutputItem,
    ResponseReasoningItem,
    ResponseTextConfigParam,
    ToolParam,
)
from openai.types.shared_params import Reasoning

from agent.config import ConfigError
from agent.tools import TOOLS

logger = logging.getLogger(__name__)

MODEL_TIMEOUT_SECONDS = 60.0
# The SDK's own default, passed explicitly: given no URL, the SDK reads OPENAI_BASE_URL from
# the environment itself, and compose sets that to an empty string when it is unset.
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
# One call and two retries; the sleep before retry n is BACKOFF_SECONDS[n - 1].
MAX_ATTEMPTS = 3
BACKOFF_SECONDS = (1.0, 2.0)
# Statuses worth retrying besides 429 and 5xx: a request timeout and a conflict both mean
# "try again", not "the request is wrong".
_TRANSIENT_STATUSES = frozenset({408, 409})

# Tool names come from the model, so they are untrusted text. Only names run_tool would
# accept are logged and recorded as written; anything else becomes UNKNOWN_TOOL_NAME, so a
# made-up name cannot forge log lines, drive a terminal or pollute cost reports.
_KNOWN_TOOL_NAMES = frozenset(tool.name for tool in TOOLS)
UNKNOWN_TOOL_NAME = "unknown"

MessageKind = Literal["user", "assistant", "tool_call", "tool_result", "reasoning", "other"]


# Both errors carry only the SDK exception's class name. The API's own error text can quote
# the request, which holds customer messages, so it never travels further than this file.
class TransientModelError(Exception):
    """A failure worth retrying: rate limit, timeout, connection or server error."""


class PermanentModelError(Exception):
    """A failure retrying cannot fix, such as a bad request or a rejected key."""


class ModelUnavailable(Exception):  # noqa: N818 (the plan fixes the name)
    """The model could not answer after the allowed attempts."""


@dataclass(frozen=True)
class ModelRequest:
    instructions: str
    input: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    # The Responses API `text.format`, such as a JSON schema for structured output. The eval
    # judges set it; agent turns leave it None, so their request has no `text` key at all.
    text_format: dict[str, Any] | None = None


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    arguments: str  # a JSON string, exactly as the model wrote it


@dataclass(frozen=True)
class ModelResponse:
    text: str
    tool_calls: list[ToolCall]
    # Every output item as plain JSON, in order, so the next call can replay it unchanged.
    output_items: list[dict[str, Any]]
    input_tokens: int | None
    output_tokens: int | None
    cached_input_tokens: int | None
    request_id: str | None


@dataclass(frozen=True)
class ModelCallRecord:
    """One attempt at a model call, as written to `model_calls`."""

    model: str
    attempt: int
    status: Literal["ok", "error"]
    error_type: str | None
    input_tokens: int | None
    output_tokens: int | None
    cached_input_tokens: int | None
    latency_ms: int
    tools_requested: list[str]
    request_id: str | None


@dataclass(frozen=True)
class HistoryItem:
    """One Responses API input item and the kind it is stored under."""

    kind: MessageKind
    item: dict[str, Any]


class ModelClient(Protocol):
    @property
    def model(self) -> str: ...

    def create(self, request: ModelRequest) -> ModelResponse:
        """Make exactly one attempt; retrying is the caller's job."""
        ...


class OpenAIModelClient:
    def __init__(
        self, client: openai.OpenAI, model: str, reasoning_effort: str | None = None
    ) -> None:
        self._client = client
        self._model = model
        self._reasoning = _reasoning_config(reasoning_effort)

    @property
    def model(self) -> str:
        return self._model

    def create(self, request: ModelRequest) -> ModelResponse:
        try:
            response = self._client.responses.create(
                model=self._model,
                instructions=request.instructions,
                # The items are built by the helpers below or replayed from a response, so
                # they match the SDK's typed dicts; the casts only satisfy the type checker.
                input=cast(ResponseInputParam, request.input),
                tools=cast(list[ToolParam], request.tools),
                store=False,
                # With store=False the API keeps no reasoning state; the encrypted copy is
                # what lets the next call carry the model's reasoning forward.
                include=["reasoning.encrypted_content"],
                text=_text_config(request.text_format),
                reasoning=self._reasoning,
            )
        # `from None` keeps the SDK exception, whose message can quote the request, out of
        # any traceback that reaches a log.
        except openai.APIConnectionError as error:  # includes APITimeoutError
            raise TransientModelError(type(error).__name__) from None
        except openai.APIStatusError as error:
            raise _status_error(error) from None
        except openai.APIError as error:
            # A response the SDK could not read. Retrying the same request is unlikely to help.
            raise PermanentModelError(type(error).__name__) from None
        return _parse_response(response)


def _reasoning_config(effort: str | None) -> Reasoning | openai.Omit:
    # Left out entirely when unset, so OpenAI calls keep the model's default. The effort's
    # shape was checked in agent.config; the server decides which values it accepts.
    if effort is None:
        return openai.omit
    return cast(Reasoning, {"effort": effort})


def _text_config(text_format: dict[str, Any] | None) -> ResponseTextConfigParam | openai.Omit:
    # `omit` leaves the key out of the body, unlike None, which would be sent as null.
    if text_format is None:
        return openai.omit
    return cast(ResponseTextConfigParam, {"format": text_format})


def _status_error(error: openai.APIStatusError) -> Exception:
    name = type(error).__name__
    transient = isinstance(error, openai.RateLimitError | openai.InternalServerError)
    if transient or error.status_code in _TRANSIENT_STATUSES:
        return TransientModelError(name)
    return PermanentModelError(name)


def _parse_response(response: Response) -> ModelResponse:
    usage = response.usage
    # The SDK does not validate responses, so a field the API left out is None, not an error.
    details = getattr(usage, "input_tokens_details", None)
    return ModelResponse(
        text=response.output_text,
        tool_calls=[
            ToolCall(call_id=item.call_id, name=item.name, arguments=item.arguments)
            for item in response.output
            if isinstance(item, ResponseFunctionToolCall)
        ],
        # by_alias writes API field names: the SDK renames `async` to `async_` in Python, and
        # the API rejects the Python name when the item is replayed.
        output_items=[
            item.model_dump(mode="json", exclude_none=True, by_alias=True)
            for item in response.output
            if _replayable(item)
        ],
        input_tokens=usage.input_tokens if usage else None,
        output_tokens=usage.output_tokens if usage else None,
        cached_input_tokens=getattr(details, "cached_tokens", None),
        request_id=response._request_id,
    )


def _replayable(item: ResponseOutputItem) -> bool:
    # A reasoning item without its encrypted content carries nothing the API can use, and
    # it may refuse the request. Once saved, it would be replayed on every later call, so
    # one bad response could break the conversation for good.
    return not isinstance(item, ResponseReasoningItem) or bool(item.encrypted_content)


def make_openai_model_client(
    api_key: str,
    model: str,
    transport: httpx2.BaseTransport | None = None,
    *,
    base_url: str | None = None,
    reasoning_effort: str | None = None,
) -> OpenAIModelClient:
    """Build the real client. `transport` lets tests answer HTTP requests themselves.

    `base_url` points the client at another server that speaks the Responses API, such as
    a local Ollama; None means the OpenAI API. `reasoning_effort`, when set, is sent with
    every request.
    """
    missing = [
        name for name, value in (("AGENT_MODEL", model), ("OPENAI_API_KEY", api_key)) if not value
    ]
    if missing:
        raise ConfigError(f"Set {' and '.join(missing)} before starting the agent.")
    http_client = openai.DefaultHttpx2Client(transport=transport) if transport else None
    client = openai.OpenAI(
        api_key=api_key,
        base_url=base_url or DEFAULT_OPENAI_BASE_URL,
        max_retries=0,  # complete_with_retries retries, so every attempt is recorded
        timeout=MODEL_TIMEOUT_SECONDS,
        http_client=http_client,
    )
    return OpenAIModelClient(client, model, reasoning_effort)


def complete_with_retries(
    model: ModelClient,
    request: ModelRequest,
    on_call: Callable[[ModelCallRecord], None],
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.perf_counter,
    *,
    purpose: str = "turn",
) -> ModelResponse:
    """Call the model, retrying transient failures with backoff.

    Every attempt, failed or not, is logged with `purpose` (what the call is for, such as
    "turn" or "handoff") and passed to `on_call`. Raises ModelUnavailable
    after MAX_ATTEMPTS transient failures or on the first permanent one; any other exception
    is raised as it is, without a retry.
    """
    for attempt in range(1, MAX_ATTEMPTS + 1):
        start = clock()
        try:
            response = model.create(request)
        except (TransientModelError, PermanentModelError) as error:
            error_type = str(error.args[0]) if error.args else type(error).__name__
            record = _error_record(model.model, attempt, error_type, clock() - start)
            _report(on_call, record, purpose)
            if isinstance(error, PermanentModelError) or attempt == MAX_ATTEMPTS:
                raise ModelUnavailable(error_type) from error
            sleep(BACKOFF_SECONDS[attempt - 1])
            continue
        except Exception as error:
            # Not a model outage but a bug or an error type we did not expect: recorded like
            # any attempt, then raised unchanged, because retrying would hide it.
            record = _error_record(model.model, attempt, type(error).__name__, clock() - start)
            _report(on_call, record, purpose)
            raise
        _report(on_call, _ok_record(model.model, attempt, response, clock() - start), purpose)
        return response
    raise AssertionError("unreachable: the last attempt returns or raises")


def _ok_record(
    model: str, attempt: int, response: ModelResponse, seconds: float
) -> ModelCallRecord:
    return ModelCallRecord(
        model=model,
        attempt=attempt,
        status="ok",
        error_type=None,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        cached_input_tokens=response.cached_input_tokens,
        latency_ms=_milliseconds(seconds),
        tools_requested=[_known_tool_name(call.name) for call in response.tool_calls],
        request_id=response.request_id,
    )


def _error_record(model: str, attempt: int, error_type: str, seconds: float) -> ModelCallRecord:
    return ModelCallRecord(
        model=model,
        attempt=attempt,
        status="error",
        error_type=error_type,
        input_tokens=None,
        output_tokens=None,
        cached_input_tokens=None,
        latency_ms=_milliseconds(seconds),
        tools_requested=[],
        request_id=None,
    )


def _known_tool_name(name: str) -> str:
    return name if name in _KNOWN_TOOL_NAMES else UNKNOWN_TOOL_NAME


def _milliseconds(seconds: float) -> int:
    return max(0, round(seconds * 1000))


def _report(
    on_call: Callable[[ModelCallRecord], None], record: ModelCallRecord, purpose: str
) -> None:
    # Logged before on_call, so the line exists even if saving the record fails. Counts and
    # names only: never message content.
    logger.info(
        "model call model=%s purpose=%s attempt=%d status=%s error=%s input_tokens=%s "
        "output_tokens=%s cached_input_tokens=%s latency_ms=%d tools=%s",
        record.model,
        purpose,
        record.attempt,
        record.status,
        record.error_type,
        record.input_tokens,
        record.output_tokens,
        record.cached_input_tokens,
        record.latency_ms,
        ",".join(record.tools_requested) or "-",
    )
    on_call(record)


# History items. Only these helpers and replayed model output build input items, so the
# shapes the API accepts are defined in one place.


def user_item(text: str) -> HistoryItem:
    return HistoryItem(kind="user", item={"role": "user", "content": text})


def assistant_item(text: str) -> HistoryItem:
    """A reply written by our code (failure or limit message), not by the model."""
    return HistoryItem(kind="assistant", item={"role": "assistant", "content": text})


def tool_output_item(call_id: str, output: str) -> HistoryItem:
    return HistoryItem(
        kind="tool_result",
        item={"type": "function_call_output", "call_id": call_id, "output": output},
    )


_OUTPUT_KINDS: dict[str, MessageKind] = {
    "message": "assistant",
    "function_call": "tool_call",
    "reasoning": "reasoning",
}


def classify_output_items(items: Sequence[dict[str, Any]]) -> list[HistoryItem]:
    return [
        HistoryItem(kind=_OUTPUT_KINDS.get(item.get("type", ""), "other"), item=item)
        for item in items
    ]
