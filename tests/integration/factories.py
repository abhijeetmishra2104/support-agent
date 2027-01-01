"""Builders and helpers for store fixtures (the `POST /admin/load` body).

Fixture timestamps are absolute UTC (plan decision Q1). They are anchored to BASE_TIME,
a fixed moment in the past, so a fixture means the same thing whenever the tests run.
"""

from __future__ import annotations

import copy
import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

BASE_TIME = datetime(2025, 1, 15, 9, 30, tzinfo=UTC)


class HttpResponse(Protocol):
    """The parts of a TestClient response the tests read.

    Starlette's TestClient may be backed by `httpx` or `httpx2`; typing against this
    protocol keeps the tests independent of which one is installed.
    """

    status_code: int

    @property
    def text(self) -> str: ...

    def json(self) -> Any: ...


# Children before parents is irrelevant for TRUNCATE ... CASCADE, but a fixed order keeps
# snapshots and error messages stable.
STORE_TABLES: tuple[str, ...] = (
    "customers",
    "addresses",
    "orders",
    "order_items",
    "refunds",
    "tickets",
    "ticket_replies",
    "ticket_notes",
    # Staff accounts for the human console (feature 12).
    "staff",
)

FIXTURE_KEYS: tuple[str, ...] = STORE_TABLES

ORDER_SUMMARY_FIELDS = frozenset(
    {
        "id",
        "customer_id",
        "status",
        "placed_at",
        "shipped_at",
        "delivered_at",
        "total_cents",
        "refunded_cents",
    }
)
ORDER_DETAIL_FIELDS = ORDER_SUMMARY_FIELDS | {"items", "shipping_address"}
REFUND_FIELDS = frozenset({"id", "order_id", "amount_cents", "reason", "approved_by", "created_at"})
TICKET_SUMMARY_FIELDS = frozenset(
    {"id", "customer_id", "order_id", "status", "reason", "created_at", "updated_at", "closed_at"}
)
TICKET_FIELDS = TICKET_SUMMARY_FIELDS | {"summary", "transcript", "replies", "handoff", "notes"}
NOTE_FIELDS = frozenset({"id", "body", "created_at"})
ADDRESS_FIELDS = frozenset({"line1", "line2", "city", "region", "postal_code", "country"})
LOAD_RESULT_FIELDS = frozenset(STORE_TABLES)


def iso(moment: datetime) -> str:
    return moment.isoformat().replace("+00:00", "Z")


def days_before_base(days: float) -> str:
    return iso(BASE_TIME - timedelta(days=days))


def address_fields(
    line1: str = "1 Fixture Way",
    line2: str | None = None,
    city: str = "Springfield",
    region: str = "IL",
    postal_code: str = "62701",
    country: str = "US",
) -> dict[str, Any]:
    return {
        "line1": line1,
        "line2": line2,
        "city": city,
        "region": region,
        "postal_code": postal_code,
        "country": country,
    }


class FixtureBuilder:
    """Builds a store fixture with explicit IDs so tests can name the rows they act on.

    Every order gets one item priced at `total_cents` unless `items` is given as
    (quantity, unit_price_cents) pairs. Order timestamps follow the status so the
    fixture passes the loader's status/timestamp rule by default.
    """

    def __init__(self) -> None:
        self._data: dict[str, list[dict[str, Any]]] = {key: [] for key in FIXTURE_KEYS}
        self._next_item_id = 1

    def customer(
        self,
        customer_id: int,
        *,
        name: str | None = None,
        email: str | None = None,
        created_days_ago: float = 365,
        with_address: bool = True,
        password: str | None = None,
    ) -> FixtureBuilder:
        customer: dict[str, Any] = {
            "id": customer_id,
            "name": name or f"Customer {customer_id}",
            "email": email or f"customer{customer_id}@example.com",
            "created_at": days_before_base(created_days_ago),
        }
        # Left out unless a test sets it, so fixtures keep the shape they had before
        # sign-in existed; a customer without a password cannot sign in.
        if password is not None:
            customer["password"] = password
        self._data["customers"].append(customer)
        if with_address:
            self.address(customer_id, customer_id, line1=f"{customer_id} Home Street")
        return self

    def address(self, address_id: int, customer_id: int, **fields: Any) -> FixtureBuilder:
        self._data["addresses"].append(
            {"id": address_id, "customer_id": customer_id, **address_fields(**fields)}
        )
        return self

    def order(
        self,
        order_id: int,
        customer_id: int,
        *,
        status: str = "delivered",
        total_cents: int = 5000,
        items: list[tuple[int, int]] | None = None,
        placed_days_ago: float = 10,
        shipping_address: dict[str, Any] | None = None,
    ) -> FixtureBuilder:
        shipped = status in ("shipped", "delivered")
        self._data["orders"].append(
            {
                "id": order_id,
                "customer_id": customer_id,
                "status": status,
                "placed_at": days_before_base(placed_days_ago),
                "shipped_at": days_before_base(placed_days_ago - 1) if shipped else None,
                "delivered_at": (
                    days_before_base(placed_days_ago - 3) if status == "delivered" else None
                ),
                "shipping_address": shipping_address or address_fields(line1=f"{order_id} Ship Rd"),
            }
        )
        for quantity, unit_price in items or [(1, total_cents)]:
            self._data["order_items"].append(
                {
                    "id": self._next_item_id,
                    "order_id": order_id,
                    "sku": f"SKU-{order_id}-{self._next_item_id}",
                    "name": f"Item {self._next_item_id}",
                    "quantity": quantity,
                    "unit_price_cents": unit_price,
                }
            )
            self._next_item_id += 1
        return self

    def refund(
        self,
        refund_id: int,
        order_id: int,
        amount_cents: int,
        *,
        approved_by: str = "agent",
        reason: str = "Item arrived damaged",
        created_days_ago: float = 2,
    ) -> FixtureBuilder:
        self._data["refunds"].append(
            {
                "id": refund_id,
                "order_id": order_id,
                "amount_cents": amount_cents,
                "reason": reason,
                "approved_by": approved_by,
                "created_at": days_before_base(created_days_ago),
            }
        )
        return self

    def ticket(
        self,
        ticket_id: int,
        customer_id: int,
        *,
        order_id: int | None = None,
        status: str = "open",
        reason: str = "refund_above_limit",
        summary: str = "Customer wants a refund the agent cannot approve.",
        transcript: list[dict[str, Any]] | None = None,
        handoff: dict[str, Any] | None = None,
        created_days_ago: float = 3,
    ) -> FixtureBuilder:
        closed_at = days_before_base(created_days_ago - 1) if status == "closed" else None
        ticket: dict[str, Any] = {
            "id": ticket_id,
            "customer_id": customer_id,
            "order_id": order_id,
            "status": status,
            "reason": reason,
            "summary": summary,
            "transcript": transcript if transcript is not None else [],
            "created_at": days_before_base(created_days_ago),
            "updated_at": closed_at or days_before_base(created_days_ago),
            "closed_at": closed_at,
        }
        # `handoff` is optional in a fixture ticket; it is written only when a test sets it.
        if handoff is not None:
            ticket["handoff"] = handoff
        self._data["tickets"].append(ticket)
        return self

    def reply(
        self, reply_id: int, ticket_id: int, body: str, *, created_days_ago: float = 1
    ) -> FixtureBuilder:
        self._data["ticket_replies"].append(
            {
                "id": reply_id,
                "ticket_id": ticket_id,
                "body": body,
                "created_at": days_before_base(created_days_ago),
            }
        )
        return self

    def note(
        self, note_id: int, ticket_id: int, body: str, *, created_days_ago: float = 1
    ) -> FixtureBuilder:
        self._data["ticket_notes"].append(
            {
                "id": note_id,
                "ticket_id": ticket_id,
                "body": body,
                "created_at": days_before_base(created_days_ago),
            }
        )
        return self

    def staff(
        self,
        staff_id: int,
        *,
        password: str,
        name: str | None = None,
        email: str | None = None,
        created_days_ago: float = 365,
    ) -> FixtureBuilder:
        self._data["staff"].append(
            {
                "id": staff_id,
                "name": name or f"Staff {staff_id}",
                "email": email or f"staff{staff_id}@example.com",
                "password": password,
                "created_at": days_before_base(created_days_ago),
            }
        )
        return self

    def build(self) -> dict[str, Any]:
        # A deep copy lets a test mutate the result without changing the builder.
        data = copy.deepcopy(self._data)
        # A missing table loads as empty, so a fixture with no notes leaves the key out and
        # keeps the shape fixtures had before notes existed.
        if not data["ticket_notes"]:
            del data["ticket_notes"]
        # The same for staff accounts, which only sign-in tests need.
        if not data["staff"]:
            del data["staff"]
        return data


# The store's highest integer. The store applies whatever limits a request carries, so
# these never stop a refund: for tests about everything but the agent's limits.
LOOSE_AGENT_LIMITS: dict[str, int] = {
    "max_cents_per_order": 2_147_483_647,
    "max_refunds_in_window": 2_147_483_647,
    "window_days": 30,
}
# The numbers of docs/policy.md, written out so a test does not follow a changed constant.
POLICY_AGENT_LIMITS: dict[str, int] = {
    "max_cents_per_order": 10_000,
    "max_refunds_in_window": 2,
    "window_days": 30,
}


def agent_refund_body(
    amount_cents: Any = 1000,
    *,
    reason: Any = "Item arrived damaged",
    limits: dict[str, Any] = LOOSE_AGENT_LIMITS,
    key: str | None = None,
) -> dict[str, Any]:
    """A valid refund request from the agent, with a fresh key per call unless one is given.

    Two requests with one key are one refund, so a test that wants two refunds must call
    this twice rather than send one body twice.
    """
    return {
        "amount_cents": amount_cents,
        "reason": reason,
        "approved_by": "agent",
        "agent_limits": dict(limits),
        "idempotency_key": key or uuid.uuid4().hex,
    }


def human_refund_body(
    amount_cents: Any = 1000, *, reason: Any = "Item arrived damaged"
) -> dict[str, Any]:
    """A valid refund request approved by a person: no agent limits, and no key needed."""
    return {"amount_cents": amount_cents, "reason": reason, "approved_by": "human"}


def handoff_summary(**overrides: Any) -> dict[str, Any]:
    """A structured handoff summary that is valid for `POST /tickets` and fixtures."""
    summary: dict[str, Any] = {
        "source": "model",
        "trigger": "model_requested",
        "customer_goal": "Get $150 back for a damaged blender on order 1001.",
        "order_id": 1001,
        "checked": [
            {"what": "Order 1001", "found": "Delivered 3 days ago; $150.00 paid, nothing refunded."}
        ],
        "tried": [
            {
                "action": "Refund of $150.00 on order 1001",
                "result": "Not made: above the agent's limit.",
                "decision": "MustEscalate",
                "decision_reason": "Refunds above $100 need a person.",
            }
        ],
        "stop_reason": "The refund is above the $100 the agent may approve.",
        "next_step": "Review the damage photos and decide on the full refund.",
    }
    return {**summary, **overrides}


def load(client: TestClient, fixture: dict[str, Any]) -> dict[str, Any]:
    """Replace the store's data with `fixture` and return the load counts."""
    response = client.post("/admin/load", json=fixture)
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def assert_error(response: HttpResponse, status_code: int, code: str) -> str:
    """Check the documented error shape and return the message for further checks."""
    assert response.status_code == status_code, response.text
    body = response.json()
    assert isinstance(body, dict), body
    assert set(body) == {"code", "message"}, body
    assert body["code"] == code, body
    message = body["message"]
    assert isinstance(message, str), body
    assert message.strip(), body
    return message


def count_rows(engine: Engine, table: str) -> int:
    # The table name is interpolated into SQL, so only known names are allowed.
    if table not in STORE_TABLES:
        raise ValueError(f"unknown table {table!r}")
    with engine.connect() as connection:
        return int(connection.execute(text(f"SELECT count(*) FROM {table}")).scalar_one())


def parse_time(value: str) -> datetime:
    moment = datetime.fromisoformat(value)
    assert moment.tzinfo is not None, f"timestamp without a time zone: {value}"
    return moment


def normalise_times(value: Any) -> Any:
    """Turn every `*_at` string into an aware datetime.

    The API may write UTC as `Z` or `+00:00`; comparing instants instead of strings
    keeps the tests about what the data means, not how it is spelled.
    """
    if isinstance(value, list):
        return [normalise_times(item) for item in value]
    if isinstance(value, dict):
        return {
            key: (
                parse_time(item)
                if key.endswith("_at") and isinstance(item, str)
                else normalise_times(item)
            )
            for key, item in value.items()
        }
    return value


def row(rows: list[dict[str, Any]], row_id: int) -> dict[str, Any]:
    matches = [item for item in rows if item["id"] == row_id]
    assert len(matches) == 1, f"expected one row with id {row_id}, found {len(matches)}"
    return matches[0]


# Transcript limits. The size is in bytes of the transcript serialised as JSON; 256 KB is
# read as 256 KiB. The builders below stay valid whichever JSON separators the store uses
# to measure size. Depth counts the transcript list itself as level 1.
MAX_TRANSCRIPT_ENTRIES = 500
MAX_TRANSCRIPT_DEPTH = 20
MAX_TRANSCRIPT_BYTES = 256 * 1024


def transcript_entries(count: int) -> list[dict[str, Any]]:
    return [{"role": "customer", "content": f"message {n}"} for n in range(count)]


def nested_transcript(total_depth: int, *, through: str = "objects") -> list[dict[str, Any]]:
    """One entry nested so the transcript has `total_depth` levels, counting its own list.

    `through="arrays"` nests lists inside the entry instead of objects, so a depth check
    that only follows one kind of container is caught.
    """
    assert total_depth >= 2, "a transcript with an entry has at least two levels"
    inner: Any = "leaf"
    if through == "arrays":
        for _ in range(total_depth - 2):
            inner = [inner]
        return [{"content": inner}]
    entry: dict[str, Any] = {"content": inner}
    for _ in range(total_depth - 2):
        entry = {"meta": entry}
    return [entry]


def transcript_of_size(compact_bytes: int) -> list[dict[str, Any]]:
    """A transcript whose compact JSON (`,` and `:` separators) is exactly this many bytes.

    With the default `, ` and `: ` separators the same transcript is one byte longer.
    """
    overhead = len(json.dumps([{"content": ""}], separators=(",", ":")))
    transcript = [{"content": "x" * (compact_bytes - overhead)}]
    assert len(json.dumps(transcript, separators=(",", ":")).encode()) == compact_bytes
    return transcript
