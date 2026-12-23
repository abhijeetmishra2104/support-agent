"""The log line for an unhandled error names the route template, never the path sent.

An unexpected failure is answered 500 internal_error, and the agent logs one ERROR record on
`agent.errors` with the method and the route the router matched, such as
`/conversations/{conversation_id}/messages`. The path the client sent holds ids (a
conversation's, a customer's), so it appears in no record from the agent's loggers, as in
the request log line.

The service is the real one over the test database, with a scripted model that fails the
turn with an exception the loop does not handle.
"""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from tests.agent_fakes import FakeStore, ScriptedModel
from tests.agent_sessions import signed_in_as
from tests.integration.agent.conftest import AgentClientFactory

ERROR_LOGGER = "agent.errors"
MESSAGES_ROUTE = "/conversations/{conversation_id}/messages"
NOT_STREAMED = {"stream": "false"}


@pytest.fixture
def client(
    agent_client_factory: AgentClientFactory,
    fake_store: FakeStore,
    caplog: pytest.LogCaptureFixture,
) -> TestClient:
    """Server errors answered as 500, with every logger at DEBUG from here on. Set after
    the app is built, because building it configures the agent's loggers."""
    built = agent_client_factory(fake_store.transport, raise_server_exceptions=False)
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, logger="agent")
    return built


def _fail_a_turn(client: TestClient, scripted_model: ScriptedModel) -> int:
    response = signed_in_as(client, 1).post("/conversations", json={})
    assert response.status_code == 201, response.text
    conversation_id: int = response.json()["id"]
    scripted_model.extend([RuntimeError("an unexpected failure")])

    failed = client.post(
        f"/conversations/{conversation_id}/messages",
        params=NOT_STREAMED,
        json={"content": "Where is my order?"},
    )

    assert failed.status_code == 500
    assert failed.json()["code"] == "internal_error"
    return conversation_id


def _error_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name == ERROR_LOGGER and record.levelno >= logging.ERROR
    ]


def test_an_unhandled_error_is_logged_with_its_route_template(
    client: TestClient, caplog: pytest.LogCaptureFixture, scripted_model: ScriptedModel
) -> None:
    _fail_a_turn(client, scripted_model)

    records = _error_records(caplog)
    assert len(records) == 1
    message = records[0].getMessage()
    assert "POST" in message
    assert MESSAGES_ROUTE in message


def test_an_unhandled_error_never_logs_the_path_with_its_id(
    client: TestClient, caplog: pytest.LogCaptureFixture, scripted_model: ScriptedModel
) -> None:
    conversation_id = _fail_a_turn(client, scripted_model)

    assert _error_records(caplog), "the error was not logged at all"
    formatter = logging.Formatter("%(name)s %(levelname)s %(message)s")
    for record in caplog.records:
        if record.name.startswith("agent"):
            logged = f"{formatter.format(record)} {record.args!r}"
            assert f"/conversations/{conversation_id}" not in logged, logged
