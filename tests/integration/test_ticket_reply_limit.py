"""Ticket replies are capped per ticket like notes (feature 12, review fix B3).

The staff demo account is public, so anyone signed in to the console could grow one
ticket's replies without bound, and every reply is shown to the customer and sent back to
the agent on each poll. The store caps replies at MAX_REPLIES_PER_TICKET, the same value
as MAX_NOTES_PER_TICKET (20). Past it the store answers 409 `reply_limit` and stores
nothing; a closed ticket still answers `ticket_closed` first.
"""

from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from backend.services.tickets import MAX_NOTES_PER_TICKET
from tests.integration.factories import (
    FixtureBuilder,
    HttpResponse,
    assert_error,
    count_rows,
    load,
)

REPLY_LIMIT = MAX_NOTES_PER_TICKET
FULL_TICKET = 1
OTHER_TICKET = 2
CLOSED_TICKET = 3


@pytest.fixture
def fixture(client: TestClient) -> dict[str, Any]:
    data = (
        FixtureBuilder()
        .customer(1)
        .order(1001, 1)
        .ticket(FULL_TICKET, 1, order_id=1001, created_days_ago=6)
        .ticket(OTHER_TICKET, 1, created_days_ago=5)
        .ticket(CLOSED_TICKET, 1, status="closed", created_days_ago=5)
        .build()
    )
    load(client, data)
    return data


def add_reply(client: TestClient, ticket_id: int, number: int) -> HttpResponse:
    body = {"body": f"Staff reply, still looking into it #{number}"}
    response: HttpResponse = client.post(f"/tickets/{ticket_id}/replies", json=body)
    return response


def fill(client: TestClient, ticket_id: int, count: int = REPLY_LIMIT) -> None:
    for number in range(count):
        response = add_reply(client, ticket_id, number)
        assert response.status_code == 201, response.text


def test_the_reply_limit_is_the_note_limit() -> None:
    from backend.services.tickets import MAX_REPLIES_PER_TICKET

    assert MAX_REPLIES_PER_TICKET == MAX_NOTES_PER_TICKET == 20


@pytest.mark.usefixtures("fixture")
def test_a_ticket_accepts_its_last_allowed_reply(client: TestClient) -> None:
    fill(client, FULL_TICKET, REPLY_LIMIT - 1)

    response = add_reply(client, FULL_TICKET, REPLY_LIMIT)

    assert response.status_code == 201, response.text
    assert len(client.get(f"/tickets/{FULL_TICKET}").json()["replies"]) == REPLY_LIMIT


@pytest.mark.usefixtures("fixture")
def test_the_reply_past_the_limit_is_rejected_with_reply_limit(client: TestClient) -> None:
    fill(client, FULL_TICKET)

    response = add_reply(client, FULL_TICKET, REPLY_LIMIT + 1)

    assert_error(response, 409, "reply_limit")


@pytest.mark.usefixtures("fixture")
def test_a_rejected_reply_stores_nothing(client: TestClient, migrated_engine: Engine) -> None:
    fill(client, FULL_TICKET)
    before = client.get(f"/tickets/{FULL_TICKET}").json()

    add_reply(client, FULL_TICKET, REPLY_LIMIT + 1)

    assert client.get(f"/tickets/{FULL_TICKET}").json() == before
    assert count_rows(migrated_engine, "ticket_replies") == REPLY_LIMIT


@pytest.mark.usefixtures("fixture")
def test_the_reply_limit_holds_on_every_later_attempt(client: TestClient) -> None:
    fill(client, FULL_TICKET)

    responses = [add_reply(client, FULL_TICKET, REPLY_LIMIT + n) for n in range(3)]

    for response in responses:
        assert_error(response, 409, "reply_limit")


@pytest.mark.usefixtures("fixture")
def test_the_reply_limit_is_per_ticket(client: TestClient) -> None:
    fill(client, FULL_TICKET)

    response = add_reply(client, OTHER_TICKET, 1)

    assert response.status_code == 201, response.text


@pytest.mark.usefixtures("fixture")
def test_a_full_ticket_can_still_be_closed(client: TestClient) -> None:
    fill(client, FULL_TICKET)

    response = client.post(f"/tickets/{FULL_TICKET}/close")

    assert response.status_code == 200, response.text
    assert response.json()["status"] == "closed"


@pytest.mark.usefixtures("fixture")
def test_a_full_ticket_still_takes_notes(client: TestClient) -> None:
    fill(client, FULL_TICKET)

    response = client.post(f"/tickets/{FULL_TICKET}/notes", json={"body": "Escalated again"})

    assert response.status_code == 201, response.text


@pytest.mark.usefixtures("fixture")
def test_the_reply_limit_message_names_no_reply_text(client: TestClient) -> None:
    fill(client, FULL_TICKET)

    message = assert_error(add_reply(client, FULL_TICKET, REPLY_LIMIT + 1), 409, "reply_limit")

    assert "looking into it" not in message


@pytest.mark.usefixtures("fixture")
def test_a_closed_ticket_still_answers_ticket_closed_before_any_reply_limit(
    client: TestClient,
) -> None:
    response = add_reply(client, CLOSED_TICKET, 1)

    assert_error(response, 409, "ticket_closed")
