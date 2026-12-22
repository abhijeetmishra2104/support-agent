"""`GET /conversations/{id}/usage`: per-model, per-purpose sums over a conversation's calls.

Since feature 05 the sums are grouped by model and by purpose ("turn" for the agent loop,
"handoff" for the summary call when escalating), so the cost of the handoff summary can be
reported on its own.

The eval runner prices the agent's side of a conversation from this route, so every
attempt counts, failed ones included, and tokens the API did not report count as 0.
Most rows are written straight into `model_calls`, so a test can use several model names
and exact token counts; one test drives a real turn to show the route sees what the agent
records.
"""

from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from tests.agent_fakes import CALL_LATENCY_MS, FAKE_MODEL, ScriptedModel, text_reply, transient
from tests.agent_sessions import signed_in_as

USAGE_FIELDS = {
    "model",
    "purpose",
    "calls",
    "failed_calls",
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "latency_ms",
}


def _start(client: TestClient, customer_id: int = 1) -> int:
    response = signed_in_as(client, customer_id).post("/conversations", json={})
    assert response.status_code == 201, response.text
    conversation_id: int = response.json()["id"]
    return conversation_id


def _usage(client: TestClient, conversation_id: int) -> dict[str, Any]:
    response = client.get(f"/conversations/{conversation_id}/usage")
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def _insert_call(
    engine: Engine,
    conversation_id: int,
    model: str,
    *,
    status: str = "ok",
    input_tokens: int | None = None,
    cached_input_tokens: int | None = None,
    output_tokens: int | None = None,
    latency_ms: int = 100,
    attempt: int = 1,
    purpose: str = "turn",
) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO model_calls (conversation_id, model, attempt, status, error_type,"
                " input_tokens, output_tokens, cached_input_tokens, latency_ms, purpose)"
                " VALUES (:conversation_id, :model, :attempt, :status, :error_type,"
                " :input_tokens, :output_tokens, :cached_input_tokens, :latency_ms, :purpose)"
            ),
            {
                "purpose": purpose,
                "conversation_id": conversation_id,
                "model": model,
                "attempt": attempt,
                "status": status,
                "error_type": "RateLimitError" if status == "error" else None,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cached_input_tokens": cached_input_tokens,
                "latency_ms": latency_ms,
            },
        )


def test_usage_sums_every_call_for_one_model(
    agent_client: TestClient, agent_migrated_engine: Engine
) -> None:
    conversation_id = _start(agent_client)
    _insert_call(
        agent_migrated_engine,
        conversation_id,
        "model-a",
        input_tokens=1200,
        cached_input_tokens=1024,
        output_tokens=45,
        latency_ms=300,
    )
    _insert_call(
        agent_migrated_engine,
        conversation_id,
        "model-a",
        input_tokens=1350,
        cached_input_tokens=512,
        output_tokens=80,
        latency_ms=450,
    )

    body = _usage(agent_client, conversation_id)

    assert body == {
        "conversation_id": conversation_id,
        "models": [
            {
                "model": "model-a",
                "purpose": "turn",
                "calls": 2,
                "failed_calls": 0,
                "input_tokens": 2550,
                "cached_input_tokens": 1536,
                "output_tokens": 125,
                "latency_ms": 750,
            }
        ],
    }


def test_failed_attempts_are_counted_with_null_tokens_as_zero(
    agent_client: TestClient, agent_migrated_engine: Engine
) -> None:
    conversation_id = _start(agent_client)
    _insert_call(agent_migrated_engine, conversation_id, "model-a", status="error", latency_ms=60)
    _insert_call(
        agent_migrated_engine,
        conversation_id,
        "model-a",
        status="error",
        latency_ms=70,
        attempt=2,
    )
    _insert_call(
        agent_migrated_engine,
        conversation_id,
        "model-a",
        input_tokens=500,
        cached_input_tokens=None,
        output_tokens=30,
        latency_ms=200,
        attempt=3,
    )

    (usage,) = _usage(agent_client, conversation_id)["models"]

    assert usage == {
        "model": "model-a",
        "purpose": "turn",
        "calls": 3,
        "failed_calls": 2,
        "input_tokens": 500,
        "cached_input_tokens": 0,
        "output_tokens": 30,
        "latency_ms": 330,
    }


def test_usage_is_grouped_per_model_and_sorted_by_model_name(
    agent_client: TestClient, agent_migrated_engine: Engine
) -> None:
    conversation_id = _start(agent_client)
    _insert_call(
        agent_migrated_engine,
        conversation_id,
        "zeta-model",
        input_tokens=10,
        cached_input_tokens=0,
        output_tokens=1,
        latency_ms=5,
    )
    _insert_call(
        agent_migrated_engine,
        conversation_id,
        "alpha-model",
        input_tokens=20,
        cached_input_tokens=4,
        output_tokens=2,
        latency_ms=7,
    )
    _insert_call(
        agent_migrated_engine,
        conversation_id,
        "zeta-model",
        input_tokens=30,
        cached_input_tokens=8,
        output_tokens=3,
        latency_ms=11,
    )

    models = _usage(agent_client, conversation_id)["models"]

    assert [m["model"] for m in models] == ["alpha-model", "zeta-model"]
    alpha, zeta = models
    assert (alpha["calls"], alpha["input_tokens"], alpha["cached_input_tokens"]) == (1, 20, 4)
    assert (alpha["output_tokens"], alpha["latency_ms"]) == (2, 7)
    assert (zeta["calls"], zeta["input_tokens"], zeta["cached_input_tokens"]) == (2, 40, 8)
    assert (zeta["output_tokens"], zeta["latency_ms"]) == (4, 16)


def test_usage_is_grouped_by_model_and_purpose_sorted_by_model_then_purpose(
    agent_client: TestClient, agent_migrated_engine: Engine
) -> None:
    conversation_id = _start(agent_client)
    _insert_call(agent_migrated_engine, conversation_id, "model-b", input_tokens=5)
    _insert_call(agent_migrated_engine, conversation_id, "model-a", input_tokens=100)
    _insert_call(agent_migrated_engine, conversation_id, "model-a", input_tokens=200)
    _insert_call(
        agent_migrated_engine,
        conversation_id,
        "model-a",
        input_tokens=40,
        output_tokens=9,
        latency_ms=30,
        purpose="handoff",
    )

    models = _usage(agent_client, conversation_id)["models"]

    assert [(m["model"], m["purpose"], m["calls"], m["input_tokens"]) for m in models] == [
        ("model-a", "handoff", 1, 40),
        ("model-a", "turn", 2, 300),
        ("model-b", "turn", 1, 5),
    ]
    assert (models[0]["output_tokens"], models[0]["latency_ms"]) == (9, 30)


def test_a_handoff_call_that_failed_counts_in_the_handoff_group(
    agent_client: TestClient, agent_migrated_engine: Engine
) -> None:
    conversation_id = _start(agent_client)
    _insert_call(
        agent_migrated_engine, conversation_id, "model-a", status="error", purpose="handoff"
    )

    (usage,) = _usage(agent_client, conversation_id)["models"]

    assert (usage["purpose"], usage["calls"], usage["failed_calls"]) == ("handoff", 1, 1)


def test_usage_entries_have_exactly_the_documented_fields(
    agent_client: TestClient, agent_migrated_engine: Engine
) -> None:
    conversation_id = _start(agent_client)
    _insert_call(agent_migrated_engine, conversation_id, "model-a", input_tokens=1)

    body = _usage(agent_client, conversation_id)

    assert set(body) == {"conversation_id", "models"}
    assert all(set(entry) == USAGE_FIELDS for entry in body["models"])


def test_usage_counts_only_the_requested_conversation(
    agent_client: TestClient, agent_migrated_engine: Engine
) -> None:
    first = _start(agent_client, 1)
    second = _start(agent_client, 2)
    _insert_call(agent_migrated_engine, first, "model-a", input_tokens=100, latency_ms=10)
    _insert_call(agent_migrated_engine, second, "model-a", input_tokens=9000, latency_ms=90)
    _insert_call(agent_migrated_engine, second, "model-b", input_tokens=7000, latency_ms=70)

    models = _usage(signed_in_as(agent_client, 1), first)["models"]

    assert [(m["model"], m["calls"], m["input_tokens"]) for m in models] == [("model-a", 1, 100)]


def test_conversation_without_model_calls_has_no_usage(agent_client: TestClient) -> None:
    conversation_id = _start(agent_client)

    assert _usage(agent_client, conversation_id) == {
        "conversation_id": conversation_id,
        "models": [],
    }


def test_usage_reflects_the_calls_a_real_turn_records(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    scripted_model.extend(
        [
            transient(),
            text_reply(
                "Your order shipped.", input_tokens=1400, output_tokens=60, cached_input_tokens=1024
            ),
        ]
    )
    conversation_id = _start(agent_client)
    sent = agent_client.post(
        f"/conversations/{conversation_id}/messages",
        params={"stream": "false"},
        json={"content": "Where is order 1001?"},
    )
    assert sent.status_code == 200, sent.text

    assert _usage(agent_client, conversation_id)["models"] == [
        {
            "model": FAKE_MODEL,
            "purpose": "turn",
            "calls": 2,
            "failed_calls": 1,
            "input_tokens": 1400,
            "cached_input_tokens": 1024,
            "output_tokens": 60,
            "latency_ms": 2 * CALL_LATENCY_MS,
        }
    ]


def test_usage_of_an_unknown_conversation_is_404(agent_client: TestClient) -> None:
    signed_in_as(agent_client, 1)
    response = agent_client.get("/conversations/999/usage")

    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["code"] == "conversation_not_found"


@pytest.mark.parametrize("conversation_id", [0, 2**31], ids=["zero", "too-big"])
def test_out_of_range_conversation_id_is_422(
    agent_client: TestClient, conversation_id: int
) -> None:
    signed_in_as(agent_client, 1)
    response = agent_client.get(f"/conversations/{conversation_id}/usage")

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_input"


@pytest.mark.parametrize("conversation_id", ["999", "0", "abc"], ids=["unknown", "zero", "text"])
def test_errors_have_the_same_body_shape_as_the_transcript_route(
    agent_client: TestClient, conversation_id: str
) -> None:
    signed_in_as(agent_client, 1)
    usage = agent_client.get(f"/conversations/{conversation_id}/usage")
    transcript = agent_client.get(f"/conversations/{conversation_id}")

    assert usage.status_code == transcript.status_code
    assert set(usage.json()) == set(transcript.json()) == {"code", "message"}
    assert usage.json()["code"] == transcript.json()["code"]
