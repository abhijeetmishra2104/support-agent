"""The OpenAI client wrapper, driven over a mock HTTP transport with canned Responses JSON.

No real API is called and this file does not import the SDK: the wrapper is built with an
injected transport, and the bodies below follow the Responses API's documented shape.
"""

import json
from collections.abc import Callable
from typing import Any

import httpx2
import pytest

from agent.llm import (
    MODEL_TIMEOUT_SECONDS,
    ModelRequest,
    ModelResponse,
    OpenAIModelClient,
    PermanentModelError,
    ToolCall,
    TransientModelError,
    make_openai_model_client,
)

API_KEY = "test-key-not-real"
MODEL = "fake-model"
# Text the API puts in its error bodies; it can quote request content, so it must not
# travel inside the errors the wrapper raises.
API_ERROR_DETAIL = "detail that may quote the request 5521"

GET_ORDER_TOOL: dict[str, Any] = {
    "type": "function",
    "name": "get_order",
    "description": "Look up one of the customer's orders.",
    "parameters": {
        "type": "object",
        "properties": {"order_id": {"type": "integer", "description": "The order number."}},
        "required": ["order_id"],
        "additionalProperties": False,
    },
    "strict": True,
}

REASONING_ITEM: dict[str, Any] = {
    "type": "reasoning",
    "id": "rs_1",
    "summary": [],
    "encrypted_content": "opaque-state",
}
FUNCTION_CALL_ITEM: dict[str, Any] = {
    "type": "function_call",
    "id": "fc_1",
    "call_id": "call_1",
    "name": "get_order",
    "arguments": '{"order_id": 1001}',
    "status": "completed",
    "async": False,
}
MESSAGE_ITEM: dict[str, Any] = {
    "type": "message",
    "id": "msg_1",
    "role": "assistant",
    "status": "completed",
    "content": [{"type": "output_text", "text": "Your order was delivered.", "annotations": []}],
}
USAGE: dict[str, Any] = {
    "input_tokens": 4321,
    "input_tokens_details": {"cached_tokens": 2048},
    "output_tokens": 765,
    "output_tokens_details": {"reasoning_tokens": 100},
    "total_tokens": 5086,
}

Handler = Callable[[httpx2.Request], httpx2.Response]


def _body(output: list[dict[str, Any]], usage: dict[str, Any] | None = USAGE) -> dict[str, Any]:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1765400000,
        "status": "completed",
        "model": MODEL,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "output": output,
        "usage": usage,
    }


class Recorder:
    """A transport handler that answers with one canned response and keeps every request."""

    def __init__(self, respond: Handler) -> None:
        self.requests: list[httpx2.Request] = []
        self._respond = respond

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self._respond(request)


def _ok(body: dict[str, Any], request_id: str = "req_abc123") -> Handler:
    return lambda _: httpx2.Response(200, json=body, headers={"x-request-id": request_id})


def _status(code: int) -> Handler:
    error = {"error": {"message": API_ERROR_DETAIL, "type": "error", "code": None}}
    return lambda _: httpx2.Response(code, json=error)


def _raise_connect(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("connection refused", request=request)


def _raise_timeout(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ReadTimeout("timed out", request=request)


def _client(handler: Recorder) -> OpenAIModelClient:
    return make_openai_model_client(API_KEY, MODEL, transport=httpx2.MockTransport(handler))


def _request() -> ModelRequest:
    return ModelRequest(
        instructions="You are the store's support agent.",
        input=[{"role": "user", "content": "Where is order 1001?"}],
        tools=[GET_ORDER_TOOL],
    )


def _call(respond: Handler) -> tuple[ModelResponse, Recorder]:
    recorder = Recorder(respond)
    return _client(recorder).create(_request()), recorder


def _sent_json(recorder: Recorder) -> dict[str, Any]:
    body: dict[str, Any] = json.loads(recorder.requests[0].content)
    return body


# The request


def test_request_goes_to_the_responses_endpoint() -> None:
    _, recorder = _call(_ok(_body([MESSAGE_ITEM])))

    request = recorder.requests[0]
    assert request.method == "POST"
    assert request.url.path.endswith("/responses")


def test_request_sends_model_instructions_input_and_store_false() -> None:
    _, recorder = _call(_ok(_body([MESSAGE_ITEM])))

    body = _sent_json(recorder)
    assert body["model"] == MODEL
    assert body["instructions"] == "You are the store's support agent."
    assert body["input"] == [{"role": "user", "content": "Where is order 1001?"}]
    assert body["store"] is False


def test_request_sends_tools_as_top_level_function_definitions() -> None:
    _, recorder = _call(_ok(_body([MESSAGE_ITEM])))

    assert _sent_json(recorder)["tools"] == [GET_ORDER_TOOL]


def test_request_asks_for_encrypted_reasoning_content() -> None:
    # With store=False the API keeps no reasoning state, so it must be returned encrypted
    # to be replayed on the next call.
    _, recorder = _call(_ok(_body([MESSAGE_ITEM])))

    assert _sent_json(recorder)["include"] == ["reasoning.encrypted_content"]


def test_request_replays_history_instead_of_using_server_state() -> None:
    _, recorder = _call(_ok(_body([MESSAGE_ITEM])))

    body = _sent_json(recorder)
    assert "previous_response_id" not in body
    assert "conversation" not in body
    assert not body.get("stream", False)


def test_request_carries_the_api_key_as_a_bearer_token() -> None:
    _, recorder = _call(_ok(_body([MESSAGE_ITEM])))

    assert recorder.requests[0].headers["authorization"] == f"Bearer {API_KEY}"


def test_request_uses_the_sixty_second_timeout() -> None:
    _, recorder = _call(_ok(_body([MESSAGE_ITEM])))

    assert MODEL_TIMEOUT_SECONDS == 60.0
    assert recorder.requests[0].extensions["timeout"]["read"] == MODEL_TIMEOUT_SECONDS


def test_client_reports_its_model_name() -> None:
    assert _client(Recorder(_ok(_body([])))).model == MODEL


# The response


def test_function_calls_are_parsed_into_tool_calls() -> None:
    response, _ = _call(_ok(_body([REASONING_ITEM, FUNCTION_CALL_ITEM])))

    assert response.tool_calls == [
        ToolCall(call_id="call_1", name="get_order", arguments='{"order_id": 1001}')
    ]
    assert response.text == ""


def test_message_text_is_read_from_the_output() -> None:
    response, _ = _call(_ok(_body([MESSAGE_ITEM])))

    assert response.text == "Your order was delivered."
    assert response.tool_calls == []


def test_every_output_item_is_kept_in_order_for_replay() -> None:
    response, _ = _call(_ok(_body([REASONING_ITEM, MESSAGE_ITEM, FUNCTION_CALL_ITEM])))

    assert [item["type"] for item in response.output_items] == [
        "reasoning",
        "message",
        "function_call",
    ]
    assert response.output_items[0]["encrypted_content"] == "opaque-state"


@pytest.mark.parametrize(
    "reasoning",
    [
        {"type": "reasoning", "id": "rs_2", "summary": []},
        {"type": "reasoning", "id": "rs_2", "summary": [], "encrypted_content": None},
    ],
    ids=["missing", "null"],
)
def test_reasoning_item_without_encrypted_content_is_not_kept_for_replay(
    reasoning: dict[str, Any],
) -> None:
    # Replaying it would make every later call in the conversation fail.
    response, _ = _call(_ok(_body([reasoning, MESSAGE_ITEM, FUNCTION_CALL_ITEM])))

    assert [item["type"] for item in response.output_items] == ["message", "function_call"]
    assert response.text == "Your order was delivered."
    assert [call.call_id for call in response.tool_calls] == ["call_1"]


def test_only_the_reasoning_items_without_encrypted_content_are_dropped() -> None:
    bare = {"type": "reasoning", "id": "rs_2", "summary": []}

    response, _ = _call(_ok(_body([REASONING_ITEM, bare, FUNCTION_CALL_ITEM])))

    assert [item.get("id") for item in response.output_items] == ["rs_1", "fc_1"]
    assert response.output_items[0]["encrypted_content"] == "opaque-state"


def test_replayed_function_call_uses_the_api_field_name_async() -> None:
    response, _ = _call(_ok(_body([FUNCTION_CALL_ITEM])))

    replayed = response.output_items[0]
    assert replayed["async"] is False
    assert "async_" not in replayed


def test_replayed_items_drop_null_fields() -> None:
    response, _ = _call(_ok(_body([FUNCTION_CALL_ITEM])))

    assert None not in response.output_items[0].values()


def test_replayed_items_are_plain_json() -> None:
    response, _ = _call(_ok(_body([REASONING_ITEM, MESSAGE_ITEM, FUNCTION_CALL_ITEM])))

    assert json.loads(json.dumps(response.output_items)) == response.output_items


def test_usage_tokens_including_cached_are_read() -> None:
    response, _ = _call(_ok(_body([MESSAGE_ITEM])))

    assert response.input_tokens == 4321
    assert response.output_tokens == 765
    assert response.cached_input_tokens == 2048


def test_missing_usage_gives_null_tokens() -> None:
    response, _ = _call(_ok(_body([MESSAGE_ITEM], usage=None)))

    assert response.input_tokens is None
    assert response.output_tokens is None
    assert response.cached_input_tokens is None


def test_usage_without_input_token_details_gives_null_cached_tokens() -> None:
    usage = {"input_tokens": 50, "output_tokens": 7, "total_tokens": 57}
    response, _ = _call(_ok(_body([MESSAGE_ITEM], usage=usage)))

    assert response.input_tokens == 50
    assert response.cached_input_tokens is None


def test_request_id_is_read_from_the_response_headers() -> None:
    response, _ = _call(_ok(_body([MESSAGE_ITEM]), request_id="req_xyz789"))

    assert response.request_id == "req_xyz789"


# Errors


@pytest.mark.parametrize(
    ("respond", "error_type"),
    [
        (_status(429), "RateLimitError"),
        (_status(500), "InternalServerError"),
        (_status(503), "InternalServerError"),
        (_raise_connect, "APIConnectionError"),
        (_raise_timeout, "APITimeoutError"),
    ],
    ids=["429", "500", "503", "connection", "timeout"],
)
def test_retryable_failures_raise_transient_error_named_by_type(
    respond: Handler, error_type: str
) -> None:
    with pytest.raises(TransientModelError) as raised:
        _call(respond)

    assert raised.value.args[0] == error_type


@pytest.mark.parametrize("status", [408, 409])
def test_timeout_and_conflict_statuses_are_transient(status: int) -> None:
    with pytest.raises(TransientModelError):
        _call(_status(status))


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_request_errors_are_permanent(status: int) -> None:
    with pytest.raises(PermanentModelError):
        _call(_status(status))


@pytest.mark.parametrize(
    "respond",
    [_status(429), _status(500), _raise_connect, _status(400)],
    ids=["429", "500", "connection", "400"],
)
def test_each_create_makes_exactly_one_http_request(respond: Handler) -> None:
    # Retries belong to complete_with_retries, so the SDK's own retries must be off.
    recorder = Recorder(respond)

    with pytest.raises((TransientModelError, PermanentModelError)):
        _client(recorder).create(_request())

    assert len(recorder.requests) == 1


@pytest.mark.parametrize("status", [400, 429, 500])
def test_model_errors_do_not_carry_the_api_error_message(status: int) -> None:
    with pytest.raises((TransientModelError, PermanentModelError)) as raised:
        _call(_status(status))

    assert API_ERROR_DETAIL not in str(raised.value)
    assert API_ERROR_DETAIL not in repr(raised.value.args)
