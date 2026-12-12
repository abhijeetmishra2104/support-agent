"""Running the models locally through Ollama (feature 00).

The client still uses the OpenAI SDK. Two optional settings change: a base URL, so requests
go to a local server, and a reasoning effort, sent with every request so a local thinking
model can answer quickly. Unset, both leave OpenAI calls exactly as before. Requests are
answered by a mock transport; no real API is called.
"""

import json
import logging
import re
from pathlib import Path
from typing import Any

import httpx2
import pytest

from agent.llm import ModelRequest, OpenAIModelClient, complete_with_retries
from tests.agent_fakes import CALL_LATENCY_MS, RecordingSleep, StepClock

API_KEY = "test-key-not-real"
MODEL = "local-model"
OLLAMA_URL = "http://localhost:11434/v1"
DEFAULT_URL = "https://api.openai.com/v1/responses"
COMPOSE_FILE = Path(__file__).resolve().parents[3] / "docker-compose.yml"

RESPONSE: dict[str, Any] = {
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
            "content": [{"type": "output_text", "text": "Delivered.", "annotations": []}],
        }
    ],
    "usage": {
        "input_tokens": 4321,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 765,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 5086,
    },
}


class Recorder:
    """Answers every request with RESPONSE and keeps the requests."""

    def __init__(self) -> None:
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return httpx2.Response(200, json=RESPONSE, headers={"x-request-id": "req_local"})


def _request() -> ModelRequest:
    return ModelRequest(
        instructions="You are the store's support agent.",
        input=[{"role": "user", "content": "Where is order 1001?"}],
        tools=[],
    )


def _client(recorder: Recorder, **settings: Any) -> OpenAIModelClient:
    from agent.llm import make_openai_model_client

    return make_openai_model_client(
        API_KEY, MODEL, transport=httpx2.MockTransport(recorder), **settings
    )


def _send(**settings: Any) -> httpx2.Request:
    recorder = Recorder()
    _client(recorder, **settings).create(_request())
    [request] = recorder.requests
    return request


def _body(request: httpx2.Request) -> dict[str, Any]:
    body: dict[str, Any] = json.loads(request.content)
    return body


@pytest.fixture(autouse=True)
def no_base_url_in_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    # The SDK reads OPENAI_BASE_URL itself; these tests set the URL only through the client.
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)


# The base URL


def test_with_a_base_url_requests_go_to_that_server() -> None:
    request = _send(base_url=OLLAMA_URL)

    assert str(request.url) == f"{OLLAMA_URL}/responses"


def test_without_a_base_url_requests_go_to_the_openai_api() -> None:
    request = _send()

    assert str(request.url) == DEFAULT_URL


def test_a_base_url_of_none_means_the_openai_api() -> None:
    request = _send(base_url=None)

    assert str(request.url) == DEFAULT_URL


@pytest.mark.parametrize(
    "environment_url", ["", "http://elsewhere.test:9999/v1"], ids=["empty", "other-url"]
)
def test_a_base_url_of_none_ignores_the_sdks_own_environment_variable(
    monkeypatch: pytest.MonkeyPatch, environment_url: str
) -> None:
    # The SDK falls back to OPENAI_BASE_URL on its own; the agent's settings decide the
    # URL, so None must mean the OpenAI API whatever that variable holds.
    monkeypatch.setenv("OPENAI_BASE_URL", environment_url)

    request = _send(base_url=None)

    assert str(request.url) == DEFAULT_URL


# The reasoning effort


def test_with_a_reasoning_effort_the_request_carries_it() -> None:
    body = _body(_send(reasoning_effort="none"))

    assert body["reasoning"] == {"effort": "none"}


def test_without_a_reasoning_effort_the_request_has_no_reasoning_field() -> None:
    body = _body(_send())

    assert "reasoning" not in body


def test_a_reasoning_effort_of_none_value_sends_no_reasoning_field() -> None:
    body = _body(_send(reasoning_effort=None))

    assert "reasoning" not in body


def test_the_effort_is_sent_on_every_request_of_the_client() -> None:
    recorder = Recorder()
    client = _client(recorder, base_url=OLLAMA_URL, reasoning_effort="low")

    client.create(_request())
    client.create(_request())

    assert [_body(r)["reasoning"] for r in recorder.requests] == [{"effort": "low"}] * 2


def test_the_rest_of_the_request_is_unchanged_by_the_local_settings() -> None:
    plain = _body(_send())
    local = _body(_send(base_url=OLLAMA_URL, reasoning_effort="none"))

    assert {k: v for k, v in local.items() if k != "reasoning"} == plain


# The model call log line


def test_a_local_model_call_still_logs_model_tokens_and_latency(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _client(Recorder(), base_url=OLLAMA_URL, reasoning_effort="none")

    with caplog.at_level(logging.INFO):
        complete_with_retries(
            client, _request(), on_call=lambda _: None, sleep=RecordingSleep(), clock=StepClock()
        )

    [line] = [r.getMessage() for r in caplog.records if r.getMessage().startswith("model call")]
    assert f"model={MODEL}" in line
    assert "input_tokens=4321" in line
    assert "output_tokens=765" in line
    assert f"latency_ms={CALL_LATENCY_MS}" in line


# docker-compose.yml passes both settings to the agent container


def _service_environment(service: str) -> dict[str, str]:
    """The `environment` mapping of one compose service, read by indentation.

    A small reader instead of a YAML library, so the test needs no new dependency. It
    expects the file's own layout: services at two spaces, keys at four, variables at six.
    """
    lines = COMPOSE_FILE.read_text().splitlines()
    start = lines.index(f"  {service}:")
    environment: dict[str, str] = {}
    inside = False
    for line in lines[start + 1 :]:
        if re.match(r"^  \S", line):  # the next service
            break
        if line == "    environment:":
            inside = True
            continue
        if inside:
            if re.match(r"^    \S", line):  # the next key of this service
                break
            match = re.match(r"^      ([A-Z_][A-Z0-9_]*): (.*)$", line)
            if match:
                environment[match.group(1)] = match.group(2).strip()
    return environment


def test_compose_reader_finds_the_agents_existing_variables() -> None:
    environment = _service_environment("agent")

    assert environment["AGENT_MODEL"] == "${AGENT_MODEL:-}"
    assert environment["OPENAI_API_KEY"] == "${OPENAI_API_KEY:-}"


def test_compose_passes_the_agent_base_url_to_the_agent_container() -> None:
    environment = _service_environment("agent")

    assert environment.get("OPENAI_BASE_URL") == "${AGENT_OPENAI_BASE_URL:-}"


def test_compose_passes_the_reasoning_effort_to_the_agent_container() -> None:
    environment = _service_environment("agent")

    assert environment.get("MODEL_REASONING_EFFORT") == "${MODEL_REASONING_EFFORT:-}"
