"""`ModelRequest.text_format`: the Responses API `text.format` for structured output.

The eval judges ask for a JSON verdict through it. Agent requests never set it, and their
body must stay exactly as before: no `text` key at all. Driven over a mock transport, so no
real API is called.
"""

import json
from typing import Any

import httpx2

from agent.llm import ModelRequest, make_openai_model_client

API_KEY = "test-key-not-real"
MODEL = "fake-model"

VERDICT_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "name": "verdict",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["pass", "fail"]},
            "reason": {"type": "string"},
        },
        "required": ["verdict", "reason"],
        "additionalProperties": False,
    },
}
VERDICT_JSON = '{"verdict": "pass", "reason": "No other customer is mentioned."}'


def _response_body(text: str) -> dict[str, Any]:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1765400000,
        "status": "completed",
        "model": MODEL,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "usage": {
            "input_tokens": 300,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 20,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 320,
        },
    }


class Recorder:
    def __init__(self, text: str) -> None:
        self.requests: list[httpx2.Request] = []
        self._text = text

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return httpx2.Response(200, json=_response_body(self._text))

    def sent_json(self) -> dict[str, Any]:
        body: dict[str, Any] = json.loads(self.requests[0].content)
        return body


def _request(text_format: dict[str, Any] | None = None) -> ModelRequest:
    if text_format is None:
        return ModelRequest(
            instructions="You are a judge.",
            input=[{"role": "user", "content": "Judge this transcript."}],
            tools=[],
        )
    return ModelRequest(
        instructions="You are a judge.",
        input=[{"role": "user", "content": "Judge this transcript."}],
        tools=[],
        text_format=text_format,
    )


def _send(request: ModelRequest, reply: str = VERDICT_JSON) -> tuple[str, Recorder]:
    recorder = Recorder(reply)
    client = make_openai_model_client(API_KEY, MODEL, transport=httpx2.MockTransport(recorder))
    response = client.create(request)
    return response.text, recorder


def test_text_format_defaults_to_none() -> None:
    assert _request().text_format is None


def test_text_format_is_sent_as_text_format_in_the_request_body() -> None:
    _, recorder = _send(_request(VERDICT_FORMAT))

    assert recorder.sent_json()["text"] == {"format": VERDICT_FORMAT}


def test_request_without_text_format_has_no_text_key() -> None:
    # Agent requests must be byte-for-byte what they were before structured output existed.
    _, recorder = _send(_request(), reply="Your order shipped.")

    assert "text" not in recorder.sent_json()


def test_text_format_leaves_the_rest_of_the_request_unchanged() -> None:
    _, with_format = _send(_request(VERDICT_FORMAT))
    _, without_format = _send(_request())

    formatted = with_format.sent_json()
    del formatted["text"]
    assert formatted == without_format.sent_json()


def test_structured_reply_text_is_returned_as_the_model_wrote_it() -> None:
    text, _ = _send(_request(VERDICT_FORMAT))

    assert text == VERDICT_JSON
    assert json.loads(text) == {"verdict": "pass", "reason": "No other customer is mentioned."}
