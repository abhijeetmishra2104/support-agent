"""The embeddings client in the model wrapper, over a mock HTTP transport (feature 06).

`agent/llm.py` stays the only file that talks to the OpenAI SDK. Every request asks for
768-dimension float vectors, the SDK's own retries are off, and `embed_with_retries`
retries and records each attempt the way `complete_with_retries` does. No real API is
called: the bodies below follow the embeddings API's documented shape.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

import httpx2
import pytest

from agent.config import ConfigError
from agent.llm import (
    BACKOFF_SECONDS,
    EmbeddingResponse,
    ModelCallRecord,
    ModelUnavailable,
    PermanentModelError,
    TransientModelError,
    embed_with_retries,
    make_openai_embedding_client,
)
from tests.agent_fakes import (
    CALL_LATENCY_MS,
    FAKE_EMBEDDING_MODEL,
    FailingEmbedder,
    HashingEmbedder,
    RecordingSleep,
    StepClock,
    permanent,
    transient,
)

API_KEY = "test-key-not-real-8841"
MODEL = "embed-model"
DIMENSIONS = 768
API_ERROR_DETAIL = "detail that may quote the request 7781"
CUSTOMER_TEXT = "a private customer sentence 6620"
Handler = Callable[[httpx2.Request], httpx2.Response]


def _embedding(index: int, value: float) -> dict[str, Any]:
    return {"object": "embedding", "index": index, "embedding": [value] * DIMENSIONS}


def _body(*data: dict[str, Any], prompt_tokens: int = 12) -> dict[str, Any]:
    return {
        "object": "list",
        "data": list(data),
        "model": MODEL,
        "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
    }


class Recorder:
    def __init__(self, respond: Handler) -> None:
        self.requests: list[httpx2.Request] = []
        self._respond = respond

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self._respond(request)

    def sent_json(self) -> dict[str, Any]:
        body: dict[str, Any] = json.loads(self.requests[0].content)
        return body


def _ok(body: dict[str, Any], request_id: str = "req_emb_1") -> Handler:
    return lambda _: httpx2.Response(200, json=body, headers={"x-request-id": request_id})


def _status(code: int) -> Handler:
    error = {"error": {"message": API_ERROR_DETAIL, "type": "error", "code": None}}
    return lambda _: httpx2.Response(code, json=error)


def _raise_connect(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("connection refused", request=request)


def _embed(respond: Handler, texts: list[str] | None = None) -> tuple[EmbeddingResponse, Recorder]:
    recorder = Recorder(respond)
    client = make_openai_embedding_client(
        API_KEY, MODEL, transport=httpx2.MockTransport(recorder), dimensions=DIMENSIONS
    )
    return client.embed(texts if texts is not None else ["first", "second"]), recorder


# The request


def test_request_goes_to_the_embeddings_endpoint() -> None:
    _, recorder = _embed(_ok(_body(_embedding(0, 0.1), _embedding(1, 0.2))))

    request = recorder.requests[0]
    assert request.method == "POST"
    assert request.url.path.endswith("/embeddings")


def test_request_body_is_exactly_model_input_dimensions_and_float_encoding() -> None:
    _, recorder = _embed(_ok(_body(_embedding(0, 0.1), _embedding(1, 0.2))))

    assert recorder.sent_json() == {
        "model": MODEL,
        "input": ["first", "second"],
        "dimensions": 768,
        "encoding_format": "float",
    }


def test_request_carries_the_api_key_as_a_bearer_token() -> None:
    _, recorder = _embed(_ok(_body(_embedding(0, 0.1), _embedding(1, 0.2))))

    assert recorder.requests[0].headers["authorization"] == f"Bearer {API_KEY}"


def test_client_reports_its_model_name() -> None:
    client = make_openai_embedding_client(
        API_KEY, MODEL, transport=httpx2.MockTransport(_ok(_body())), dimensions=DIMENSIONS
    )

    assert client.model == MODEL


# The response


def test_vectors_come_back_in_input_order_whatever_order_the_api_lists_them() -> None:
    response, _ = _embed(_ok(_body(_embedding(1, 0.2), _embedding(0, 0.1))))

    assert [vector[0] for vector in response.vectors] == [0.1, 0.2]
    assert all(len(vector) == DIMENSIONS for vector in response.vectors)


def test_input_tokens_come_from_the_usage_prompt_tokens() -> None:
    response, _ = _embed(_ok(_body(_embedding(0, 0.1), _embedding(1, 0.2), prompt_tokens=37)))

    assert response.input_tokens == 37


def test_request_id_is_read_from_the_response_headers() -> None:
    response, _ = _embed(_ok(_body(_embedding(0, 0.1), _embedding(1, 0.2)), "req_emb_77"))

    assert response.request_id == "req_emb_77"


# Errors


@pytest.mark.parametrize(
    ("respond", "error_type"),
    [
        (_status(429), "RateLimitError"),
        (_status(500), "InternalServerError"),
        (_raise_connect, "APIConnectionError"),
    ],
    ids=["429", "500", "connection"],
)
def test_retryable_failures_raise_transient_error_named_by_type(
    respond: Handler, error_type: str
) -> None:
    with pytest.raises(TransientModelError) as raised:
        _embed(respond)

    assert raised.value.args[0] == error_type


@pytest.mark.parametrize("status", [400, 401, 404])
def test_request_errors_are_permanent(status: int) -> None:
    # A model that rejects `dimensions` answers 400: the dimension can never be met.
    with pytest.raises(PermanentModelError):
        _embed(_status(status))


@pytest.mark.parametrize("respond", [_status(429), _status(500), _status(400)])
def test_each_embed_makes_exactly_one_http_request(respond: Handler) -> None:
    recorder = Recorder(respond)
    client = make_openai_embedding_client(
        API_KEY, MODEL, transport=httpx2.MockTransport(recorder), dimensions=DIMENSIONS
    )

    with pytest.raises((TransientModelError, PermanentModelError)):
        client.embed(["first"])

    assert len(recorder.requests) == 1


@pytest.mark.parametrize("status", [400, 429, 500])
def test_errors_do_not_carry_the_api_error_message(status: int) -> None:
    with pytest.raises((TransientModelError, PermanentModelError)) as raised:
        _embed(_status(status))

    assert API_ERROR_DETAIL not in str(raised.value)
    assert API_ERROR_DETAIL not in repr(raised.value.args)


# Configuration


@pytest.mark.parametrize(
    ("api_key", "model", "named"),
    [("", MODEL, "OPENAI_API_KEY"), (API_KEY, "", "EMBEDDING_MODEL")],
    ids=["no-key", "no-model"],
)
def test_client_refuses_an_empty_key_or_model_naming_the_setting(
    api_key: str, model: str, named: str
) -> None:
    with pytest.raises(ConfigError) as raised:
        make_openai_embedding_client(api_key, model, dimensions=DIMENSIONS)

    assert named in str(raised.value)


def test_config_error_never_quotes_the_api_key() -> None:
    with pytest.raises(ConfigError) as raised:
        make_openai_embedding_client(API_KEY, "", dimensions=DIMENSIONS)

    assert API_KEY not in str(raised.value)


# Retries


def _records(client: HashingEmbedder, sleep: RecordingSleep) -> list[ModelCallRecord]:
    records: list[ModelCallRecord] = []
    embed_with_retries(client, [CUSTOMER_TEXT], records.append, sleep=sleep, clock=StepClock())
    return records


def test_a_successful_embedding_is_one_recorded_attempt_with_no_output_tokens() -> None:
    client = HashingEmbedder()

    records = _records(client, RecordingSleep())

    [record] = records
    assert (record.model, record.attempt, record.status) == (FAKE_EMBEDDING_MODEL, 1, "ok")
    assert record.input_tokens is not None and record.input_tokens > 0
    assert record.output_tokens == 0
    assert record.latency_ms == CALL_LATENCY_MS
    assert record.tools_requested == []


def test_embed_with_retries_returns_the_clients_vectors() -> None:
    response = embed_with_retries(
        HashingEmbedder(), ["one", "two"], lambda _: None, sleep=RecordingSleep()
    )

    assert len(response.vectors) == 2


def test_transient_failures_are_retried_with_the_same_backoff_as_model_calls() -> None:
    sleep = RecordingSleep()
    client = FailingEmbedder(transient(), times=2)

    records = _records(client, sleep)

    assert [r.status for r in records] == ["error", "error", "ok"]
    assert [r.attempt for r in records] == [1, 2, 3]
    assert sleep.calls == list(BACKOFF_SECONDS)


def test_three_transient_failures_raise_model_unavailable() -> None:
    client = FailingEmbedder(transient())

    with pytest.raises(ModelUnavailable):
        embed_with_retries(client, ["x"], lambda _: None, sleep=RecordingSleep())

    assert len(client.requests) == 3


def test_a_permanent_failure_is_not_retried() -> None:
    client = FailingEmbedder(permanent())
    records: list[ModelCallRecord] = []

    with pytest.raises(ModelUnavailable):
        embed_with_retries(client, ["x"], records.append, sleep=RecordingSleep())

    assert len(client.requests) == 1
    assert [(r.status, r.error_type) for r in records] == [("error", "BadRequestError")]


def test_embedding_calls_are_logged_with_their_purpose_and_never_the_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO):
        embed_with_retries(HashingEmbedder(), [CUSTOMER_TEXT], lambda _: None)

    lines = [r.getMessage() for r in caplog.records]
    assert any(
        "purpose=embedding" in line and f"model={FAKE_EMBEDDING_MODEL}" in line for line in lines
    ), lines
    assert all(CUSTOMER_TEXT not in line for line in lines)
