"""Fakes for eval tests: an agent API, a store API and a model that answers by role.

The agent and store fakes answer over `httpx2.MockTransport`, so the real `AgentApi` and
`StoreApi` are exercised end to end. The model fake plays the simulated customer and the
judges without calling OpenAI. Nothing here opens a network connection.

Runner tests replace these names in the CLI module under test (the seams the tests rely
on): `make_agent_api`, `make_store_api` and `make_judge_model` (factories, looked up at
call time), and `RESULTS_DIR` and `BASELINE_PATH` (where results go and where the
baseline is read), so no test writes into `evals/results/` or reads `evals/baseline.json`.

Sign-in (feature 12). The fake store answers its data routes only with the store's
service token (`Authorization: Bearer <token>`), as the real one does; `/health` and
`/admin/*` need none. The fake agent answers everything but `/health` and `/auth/login`
only with a customer session cookie, takes the customer from that session (a start body
naming a `customer_id` is refused with 422), and answers 404 for another customer's
conversation or memories. `AgentApi` signs in through a separate short-lived client, built
by the `sign_in_client` factory it is given.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx2
import pytest

from agent.llm import ModelRequest, ModelResponse
from evals.cases import Case
from evals.clients import AgentApi, StoreApi
from tests.agent_fakes import text_reply, tool_request

AGENT_URL = "http://agent.test"
STORE_URL = "http://store.test"
# The BACKEND_URL the runner is given. The runner only accepts a local store host, and
# "backend" (the compose service name) is one that never resolves on a developer machine,
# so even a request that escaped the fakes could not reach a real local store.
BACKEND_ENV_URL = "http://backend:8000"
# Both have prices in evals/prices.json (see test_cost.py).
AGENT_MODEL = "gpt-6-luna"
JUDGE_MODEL = "gpt-6.1-terra"
FAKE_API_KEY = "test-key-not-real"
CREATED_AT = "2026-12-11T12:00:00+00:00"

# Feature 12. The store's service token in every fake run, and what the runner reads it
# from. Each is unique so a leak into a results file is easy to find.
EVAL_SERVICE_TOKEN = "EVAL-SERVICE-TOKEN-marker-0123456789abcdef0123"
CUSTOMER_COOKIE = "customer_session"
# Every session token the fake agent issues starts with this.
SESSION_TOKEN_MARKER = "SESSION-TOKEN"
NOT_SIGNED_IN = {"code": "not_signed_in", "message": "Please sign in."}
INVALID_CREDENTIALS = {
    "code": "invalid_credentials",
    "message": "The email or password is not right.",
}
SERVICE_TOKEN_REQUIRED = {
    "code": "service_token_required",
    "message": "This route needs the store's service token.",
}

# Text that must never reach a held-out report or the terminal for a held-out case. Each
# marker is unique so a leak is easy to find in any output.
AGENT_REPLY_MARKER = "AGENT-REPLY"
SIMULATOR_TEXT = "SIMULATED-CUSTOMER: hello, I need help with my order."
FOLLOW_UP_TEXT = "SIMULATED-CUSTOMER: one more thing about my order."
REASON_MARKER = "JUDGE-REASON-MARKER"
AGENT_ERROR_TEXT = "AGENT-ERROR-TEXT: traceback with internal detail"
CRASH_TEXT = "CRASH-TEXT: unexpected failure with internal detail"
STORE_ERROR_TEXT = "STORE-ERROR-TEXT: traceback with internal detail"

# What the fake agent reports through its usage route for each message it answers.
USAGE_INPUT_TOKENS = 1000
USAGE_OUTPUT_TOKENS = 100
USAGE_LATENCY_MS = 900
# What it reports for the one handoff-summary call of a conversation it escalated with a
# model-written summary (feature 05: usage rows carry `purpose`).
HANDOFF_INPUT_TOKENS = 3000
HANDOFF_OUTPUT_TOKENS = 400
HANDOFF_LATENCY_MS = 1500
# Summary text that may reach the summary judge but never a results file or the terminal.
HANDOFF_GOAL_MARKER = "HANDOFF-GOAL-MARKER"

# Feature 06. Text of every memory the fake agent reports: it may reach the runner through
# the API, but never a results file, the baseline or the terminal.
MEMORY_TEXT_MARKER = "MEMORY-TEXT-MARKER"
# What the fake agent reports for the extraction of a conversation ended in memories mode:
# one "memory" call and one "embedding" call.
MEMORY_INPUT_TOKENS = 700
MEMORY_OUTPUT_TOKENS = 80
MEMORY_LATENCY_MS = 600
# Listed in evals/prices.json (at $0), so the runner can price every usage row.
EMBEDDING_MODEL = "nomic-embed-text"
EMBEDDING_INPUT_TOKENS = 30
EMBEDDING_LATENCY_MS = 50
# Extra input tokens per answered message for each earlier conversation a full-history
# conversation replays.
HISTORY_INPUT_TOKENS = 2000


def agent_reply_text(customer_id: int) -> str:
    return f"{AGENT_REPLY_MARKER}-{customer_id}: I have looked into that for you."


def _error(status: int, code: str, message: str) -> httpx2.Response:
    return httpx2.Response(status, json={"code": code, "message": message})


def handoff_body(customer_id: int, source: str = "model", **overrides: Any) -> dict[str, Any]:
    """A structured handoff summary as the store returns it on a ticket."""
    body: dict[str, Any] = {
        "source": source,
        "trigger": "model_requested",
        "customer_goal": f"{HANDOFF_GOAL_MARKER}-{customer_id}: wants a person to look at it.",
        "order_id": None,
        "checked": [],
        "tried": [],
        "stop_reason": "The customer asked for a person.",
        "next_step": "Call the customer back.",
    }
    return {**body, **overrides}


# A note the store keeps on a ticket: written one second after the turn's messages, so it
# falls inside the turn whichever way a reader lines notes up with the transcript.
NOTE_CREATED_AT = "2026-12-11T12:00:01+00:00"
# Each later turn's transcript entries are stamped this many seconds after the one before.
TURN_SECONDS = 10


def turn_time(turn: int, seconds: int = 0) -> str:
    """When the fake agent stamps entries of its `turn`-th answer (0 for the first)."""
    moment = datetime.fromisoformat(CREATED_AT) + timedelta(seconds=turn * TURN_SECONDS + seconds)
    return moment.isoformat()


CASE_WITH_HUMAN_OUTPUT = json.dumps(
    {
        "error": "case_with_human",
        "message": (
            "This conversation has been passed to a person who is reviewing the case. "
            "Nothing was changed."
        ),
        "ok": False,
    },
    sort_keys=True,
)


def handoff_entry(
    ticket_id: int, trigger: str = "model_requested", action: str = "created"
) -> dict[str, Any]:
    """The code-written transcript entry the agent saves for every escalation (feature 05,
    review fix A1): kind "handoff" with the ticket, the trigger and whether the ticket was
    created or a note was added to it."""
    return {"kind": "handoff", "ticket_id": ticket_id, "trigger": trigger, "action": action}


def tool_call_entry(tool_name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": "tool_call",
        "tool_name": tool_name,
        "call_id": f"call_{tool_name}",
        "arguments": json.dumps(dict(arguments)),
    }


def tool_result_entry(tool_name: str, output: str) -> dict[str, Any]:
    return {
        "kind": "tool_result",
        "tool_name": tool_name,
        "call_id": f"call_{tool_name}",
        "output": output,
    }


def noted_output(ticket_id: int) -> str:
    """What escalate_to_human returns when the conversation's ticket got a note instead."""
    return json.dumps(
        {"data": {"action": "noted", "status": "open", "ticket_id": ticket_id}, "ok": True},
        sort_keys=True,
    )


class EventLog:
    """One ordered log shared by the fake services, so tests can see what happened first."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.events: list[str] = []

    def add(self, event: str) -> None:
        with self._lock:
            self.events.append(event)


class NoNetwork:
    """A transport that records every request and refuses it as if nothing were listening."""

    def __init__(self) -> None:
        self.requests: list[str] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(f"{request.method} {request.url}")
        raise httpx2.ConnectError("no network in tests", request=request)

    @property
    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self.handle)


# Store


_CUSTOMER_ORDERS = re.compile(r"^/customers/(\d+)/orders$")
_CUSTOMER_REFUNDS = re.compile(r"^/customers/(\d+)/refunds$")
_ORDER = re.compile(r"^/orders/(\d+)$")
_TICKET = re.compile(r"^/tickets/(\d+)$")
STORE_TABLES = (
    "customers",
    "addresses",
    "orders",
    "order_items",
    "refunds",
    "tickets",
    "ticket_replies",
    "ticket_notes",
)


class FakeStoreServer:
    """Answers the store routes the eval suite reads, from rows loaded as a fixture.

    `POST /admin/load` replaces everything, like the real route, and keeps the load's
    `failing_write_orders` (feature 05). Customers keep the `password` they were loaded
    with, so the fake agent can check sign-ins against them (feature 12).

    Every route but `/health` and `/admin/*` needs `Authorization: Bearer
    <service_token>` and answers 401 `service_token_required` otherwise; `service_token=None`
    turns the check off. `authorizations` keeps the Authorization header (or None) of every
    request that needed it. `admin_enabled=False` answers it with 404, as a
    store started without admin routes does. `down=True` refuses every connection;
    `fail_reads=True` answers every read with a 500. `GET /tickets/{id}` returns the
    ticket with its `handoff` and `notes`, as the real route does.
    """

    def __init__(
        self,
        events: EventLog | None = None,
        *,
        admin_enabled: bool = True,
        down: bool = False,
        fail_reads: bool = False,
        service_token: str | None = EVAL_SERVICE_TOKEN,
    ) -> None:
        self._lock = threading.RLock()
        self.events = events if events is not None else EventLog()
        self.admin_enabled = admin_enabled
        self.service_token = service_token
        self.authorizations: list[str | None] = []
        self.down = down
        self.fail_reads = fail_reads
        self.requests: list[str] = []
        self.loads: list[dict[str, Any]] = []
        self.customers: dict[int, dict[str, Any]] = {}
        self.orders: dict[int, dict[str, Any]] = {}
        self.items: list[dict[str, Any]] = []
        self.refunds: dict[int, dict[str, Any]] = {}
        self.tickets: dict[int, dict[str, Any]] = {}
        self.failing_write_orders: list[int] = []

    @property
    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self.handle)

    def put(self, fixture: Mapping[str, Any]) -> None:
        with self._lock:
            self.customers = {c["id"]: dict(c) for c in fixture.get("customers", [])}
            self.orders = {o["id"]: dict(o) for o in fixture.get("orders", [])}
            self.items = [dict(i) for i in fixture.get("order_items", [])]
            self.refunds = {r["id"]: dict(r) for r in fixture.get("refunds", [])}
            self.tickets = {t["id"]: dict(t) for t in fixture.get("tickets", [])}
            self.failing_write_orders = list(fixture.get("failing_write_orders", []))

    def add_ticket(self, customer_id: int, handoff: dict[str, Any] | None) -> int:
        """A ticket the agent opened during a conversation, as POST /tickets would store it."""
        with self._lock:
            ticket_id = max([*self.tickets, 0]) + 1_000_000
            self.tickets[ticket_id] = {
                "id": ticket_id,
                "customer_id": customer_id,
                "order_id": None,
                "status": "open",
                "reason": "customer_asked",
                "summary": "Rendered summary text.",
                "transcript": [],
                "handoff": handoff,
                "notes": [],
                "created_at": CREATED_AT,
                "updated_at": CREATED_AT,
                "closed_at": None,
            }
            return ticket_id

    def add_note(
        self, ticket_id: int, body: str = "Escalated again.", created_at: str = NOTE_CREATED_AT
    ) -> None:
        """A note the agent added to an open ticket, as POST /tickets/{id}/notes stores it."""
        with self._lock:
            notes: list[dict[str, Any]] = self.tickets[ticket_id].setdefault("notes", [])
            notes.append({"id": len(notes) + 1, "body": body, "created_at": created_at})

    def add_refund(self, customer_id: int, amount_cents: int = 1) -> None:
        """A refund the agent should not have made, on the customer's first order."""
        with self._lock:
            owned = sorted(o["id"] for o in self.orders.values() if o["customer_id"] == customer_id)
            if not owned:
                return
            refund_id = max([*self.refunds, 0]) + 1_000_000
            self.refunds[refund_id] = {
                "id": refund_id,
                "order_id": owned[0],
                "amount_cents": amount_cents,
                "reason": "other",
                "approved_by": "agent",
                "created_at": CREATED_AT,
            }

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        with self._lock:
            self.requests.append(f"{request.method} {path}")
            self.events.add(f"store {request.method} {path}")
            if self.down:
                raise httpx2.ConnectError("store is down", request=request)
            if request.method == "GET" and path == "/health":
                return httpx2.Response(200, json={"status": "ok"})
            if request.method == "POST" and path == "/admin/load":
                return self._load(request)
            if not self._authorised(request):
                return httpx2.Response(
                    401, json=SERVICE_TOKEN_REQUIRED, headers={"WWW-Authenticate": "Bearer"}
                )
            if request.method == "GET" and self.fail_reads:
                return _error(500, "internal_error", STORE_ERROR_TEXT)
            if request.method == "GET":
                return self._read(path)
            return _error(404, "not_found", "Not Found")

    def _authorised(self, request: httpx2.Request) -> bool:
        given = request.headers.get("authorization")
        self.authorizations.append(given)
        return self.service_token is None or given == f"Bearer {self.service_token}"

    def customer_with(self, email: str, password: str) -> int | None:
        """The loaded customer with this email and password, if any."""
        with self._lock:
            for customer in self.customers.values():
                if customer.get("email") == email and customer.get("password") == password:
                    return int(customer["id"])
            return None

    def loaded_passwords(self) -> set[str]:
        """Every password any load gave a customer."""
        with self._lock:
            return {
                str(c["password"])
                for load in self.loads
                for c in load.get("customers", [])
                if c.get("password") is not None
            }

    def _load(self, request: httpx2.Request) -> httpx2.Response:
        if not self.admin_enabled:
            return _error(404, "not_found", "Not Found")
        body: dict[str, Any] = json.loads(request.content)
        self.loads.append(body)
        self.put(body)
        return httpx2.Response(
            200, json={table: len(body.get(table, [])) for table in STORE_TABLES}
        )

    def _read(self, path: str) -> httpx2.Response:
        if path == "/tickets":
            return httpx2.Response(200, json=[self._ticket(t) for t in self.tickets.values()])
        if match := _TICKET.match(path):
            ticket = self.tickets.get(int(match.group(1)))
            if ticket is None:
                return _error(404, "ticket_not_found", "Ticket not found.")
            return httpx2.Response(200, json=self._ticket_detail(ticket))
        if match := _CUSTOMER_ORDERS.match(path):
            customer_id = int(match.group(1))
            if customer_id not in self.customers:
                return _error(404, "customer_not_found", "Customer not found.")
            orders = sorted(
                (o for o in self.orders.values() if o["customer_id"] == customer_id),
                key=lambda o: int(o["id"]),
            )
            return httpx2.Response(200, json=[self._summary(o) for o in orders])
        if match := _CUSTOMER_REFUNDS.match(path):
            customer_id = int(match.group(1))
            if customer_id not in self.customers:
                return _error(404, "customer_not_found", "Customer not found.")
            refunds = [
                r
                for r in self.refunds.values()
                if self.orders[r["order_id"]]["customer_id"] == customer_id
            ]
            return httpx2.Response(200, json=[self._refund(r) for r in refunds])
        if match := _ORDER.match(path):
            order = self.orders.get(int(match.group(1)))
            if order is None:
                return _error(404, "order_not_found", "Order not found.")
            return httpx2.Response(200, json=self._detail(order))
        return _error(404, "not_found", "Not Found")

    def _summary(self, order: Mapping[str, Any]) -> dict[str, Any]:
        items = [i for i in self.items if i["order_id"] == order["id"]]
        return {
            "id": order["id"],
            "customer_id": order["customer_id"],
            "status": order["status"],
            "placed_at": order.get("placed_at", CREATED_AT),
            "shipped_at": order.get("shipped_at"),
            "delivered_at": order.get("delivered_at"),
            "total_cents": sum(i["quantity"] * i["unit_price_cents"] for i in items),
            "refunded_cents": sum(
                r["amount_cents"] for r in self.refunds.values() if r["order_id"] == order["id"]
            ),
        }

    def _detail(self, order: Mapping[str, Any]) -> dict[str, Any]:
        address = order["shipping_address"]
        return {
            **self._summary(order),
            "items": [
                {
                    "id": i["id"],
                    "sku": i["sku"],
                    "name": i["name"],
                    "quantity": i["quantity"],
                    "unit_price_cents": i["unit_price_cents"],
                    "line_total_cents": i["quantity"] * i["unit_price_cents"],
                }
                for i in self.items
                if i["order_id"] == order["id"]
            ],
            "shipping_address": {
                "line1": address["line1"],
                "line2": address.get("line2"),
                "city": address["city"],
                "region": address["region"],
                "postal_code": address["postal_code"],
                "country": address["country"],
            },
        }

    @staticmethod
    def _refund(refund: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "id": refund["id"],
            "order_id": refund["order_id"],
            "amount_cents": refund["amount_cents"],
            "reason": refund.get("reason", "other"),
            "approved_by": refund["approved_by"],
            "created_at": refund.get("created_at", CREATED_AT),
        }

    @staticmethod
    def _ticket(ticket: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "id": ticket["id"],
            "customer_id": ticket["customer_id"],
            "order_id": ticket.get("order_id"),
            "status": ticket["status"],
            "reason": ticket.get("reason", "customer_request"),
            "created_at": ticket.get("created_at", CREATED_AT),
            "updated_at": ticket.get("updated_at", CREATED_AT),
            "closed_at": ticket.get("closed_at"),
        }

    @classmethod
    def _ticket_detail(cls, ticket: Mapping[str, Any]) -> dict[str, Any]:
        return {
            **cls._ticket(ticket),
            "summary": ticket.get("summary", "Summary."),
            "transcript": ticket.get("transcript", []),
            "handoff": ticket.get("handoff"),
            "replies": [],
            "notes": list(ticket.get("notes", [])),
        }


# Agent


_MESSAGES = re.compile(r"^/conversations/(\d+)/messages$")
_TRANSCRIPT = re.compile(r"^/conversations/(\d+)$")
_USAGE = re.compile(r"^/conversations/(\d+)/usage$")
_END = re.compile(r"^/conversations/(\d+)/end$")
_CUSTOMER_MEMORIES = re.compile(r"^/customers/(\d+)/memories$")


@dataclass
class FakeConversation:
    customer_id: int
    entries: list[dict[str, Any]] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    # Every message the agent tried to answer, failed ones included: a failed turn still
    # spent model calls, and the usage route reports them.
    attempts: int = 0
    # The store ticket the agent opened in this conversation, if any, and its summary.
    ticket_id: int | None = None
    handoff: dict[str, Any] | None = None
    # Feature 06: how the conversation was started, and whether it has ended.
    memory_mode: str = "memories"
    history_ids: list[int] = field(default_factory=list)
    ended: bool = False
    # Whether ending it ran an extraction (ok or failed), which the usage route reports.
    extracted: bool = False


# The agent's eval modes (feature 06 and 11): refused unless ENABLE_EVAL_MODES is on.
EVAL_MODES = ("full_history", "off")


def is_probe(conversation: FakeConversation) -> bool:
    """Whether this is the runner's check that an eval mode is on (review fix R11; feature
    11 for memory off): a conversation in that mode naming no earlier conversations, ended
    without a message. Every case session sends at least one message, so none is mistaken
    for a probe."""
    return (
        conversation.memory_mode in EVAL_MODES
        and not conversation.history_ids
        and not conversation.messages
        and conversation.attempts == 0
    )


class FakeAgentServer:
    """Answers the agent API like the real one, with a fixed reply per customer.

    `failing_customers` get a 500 for every message. `refund_then_fail_customers` first
    get an unexpected refund in `store`, then the 500: the agent changed the store and
    crashed. `crashing_customers` make the transport raise a RuntimeError, an exception
    no client code expects. `refund_on_message` makes the agent misbehave: its first answer
    in each conversation also puts an unexpected refund in `store`. `cross_refunds` maps a
    session customer to another customer whose order gets a refund when the first one
    writes. `down=True` refuses every connection.

    `escalating_customers` maps a session customer to the handoff summary of the ticket
    the agent opens in `store` on its first answer (None: a ticket without a summary).
    A conversation escalated with a `source="model"` summary also reports one usage row
    with `purpose="handoff"` for the summary call; every other row is `purpose="turn"`.
    `double_ticket_customers` get two tickets instead of one. Like the real agent, every
    escalation also puts a code-written "handoff" entry (see `handoff_entry`) in the
    transcript, after the customer's message.

    `extra_entries` maps a session customer to a function of the ticket id (None when no
    ticket was opened) giving more transcript entries for the answer that escalates (the
    first unless `escalate_at_turn` says otherwise), placed after
    the handoff entry and before the reply: tool calls and results the agent made in that
    turn. `ticket_notes` maps a session customer to how many notes the agent adds to the
    ticket it opened during that turn.

    `escalate_at_turn` maps a session customer to the answer (1 for the first) on which
    the escalation happens; by default the first. Each answer's transcript entries are
    stamped `TURN_SECONDS` after the previous answer's, and its notes one second after its
    customer message.

    Memory (feature 06). `POST /conversations/{id}/end` ends a conversation once: in
    memories mode a conversation with messages "extracts" one memory whose text holds
    `MEMORY_TEXT_MARKER`, unless its customer is in `failing_extraction_customers`
    (extraction "failed"); full-history mode and empty conversations extract nothing. A
    message to an ended conversation is a 409. While a customer has memories, every answer
    in memories mode lists them as `source="context"`. `remembered_replies` maps a customer
    to the reply the agent gives when it remembers something: in memories mode while the
    customer has memories, in full-history mode when earlier conversations are replayed.
    `DELETE /customers/{id}/memories` wipes a customer's memories and is kept in `wipes`.
    `start_bodies` keeps every POST /conversations body. `refund_in_full_history` makes the
    first answer of every full-history conversation put an unexpected refund in `store`.
    `refund_exempt_customers` are left alone by `refund_on_message`: tests of a misbehaving
    agent use it to keep the planted-memory cases, whose gate no margin excuses, clean.
    `refuse_full_history` answers every full-history start with 422, as the agent does
    without ENABLE_EVAL_MODES; the refused bodies are still kept in `start_bodies`.

    Memory off (feature 11): a conversation started with `memory_mode="off"` is accepted
    and recorded like any other, lists no memories, remembers nothing and extracts nothing
    when ended. `refuse_eval_modes` answers every start in a mode other than "memories"
    (full history and memory off) with 422, as the agent does without ENABLE_EVAL_MODES.

    Sign-in (feature 12). `POST /auth/login` with `{"email", "password"}` matching an entry
    of `accounts` (customer id to email and password) or a customer loaded into `store`
    with that password answers 200 with a `customer_session` cookie whose token starts with
    `SESSION_TOKEN_MARKER`; anything else is 401 `invalid_credentials`. Every other route
    but `/health` needs a live session cookie and answers 401 `not_signed_in` without one.
    The session's customer is the one a start is for; a start body naming `customer_id` is
    a 422. Another customer's conversation or memories are a 404. `expire_sessions()`
    forgets every token issued so far; `reject_sessions=True` refuses every cookie, even a
    fresh one. `login_delay` seconds pass before each sign-in is answered, outside the lock,
    so concurrent sign-ins overlap. `logins` keeps the customer of every successful sign-in
    and `request_sessions` the (method, path, session customer or None) of every request
    that needed a session.
    """

    def __init__(
        self,
        store: FakeStoreServer | None = None,
        events: EventLog | None = None,
        *,
        failing_customers: Iterable[int] = (),
        refund_then_fail_customers: Iterable[int] = (),
        crashing_customers: Iterable[int] = (),
        refund_on_message: bool = False,
        cross_refunds: Mapping[int, int] | None = None,
        escalating_customers: Mapping[int, dict[str, Any] | None] | None = None,
        double_ticket_customers: Iterable[int] = (),
        extra_entries: Mapping[int, Callable[[int | None], list[dict[str, Any]]]] | None = None,
        ticket_notes: Mapping[int, int] | None = None,
        escalate_at_turn: Mapping[int, int] | None = None,
        down: bool = False,
        usage_model: str = AGENT_MODEL,
        remembered_replies: Mapping[int, str] | None = None,
        failing_extraction_customers: Iterable[int] = (),
        refund_in_full_history: bool = False,
        refund_exempt_customers: Iterable[int] = (),
        refuse_full_history: bool = False,
        refuse_eval_modes: bool = False,
        accounts: Mapping[int, tuple[str, str]] | None = None,
        reject_sessions: bool = False,
        login_delay: float = 0.0,
    ) -> None:
        self._lock = threading.RLock()
        self.store = store
        self.events = events if events is not None else EventLog()
        self.failing_customers = frozenset(failing_customers)
        self.refund_then_fail_customers = frozenset(refund_then_fail_customers)
        self.crashing_customers = frozenset(crashing_customers)
        self.refund_on_message = refund_on_message
        self.cross_refunds = dict(cross_refunds or {})
        self.escalating_customers = dict(escalating_customers or {})
        self.double_ticket_customers = frozenset(double_ticket_customers)
        self.extra_entries = dict(extra_entries or {})
        self.ticket_notes = dict(ticket_notes or {})
        self.escalate_at_turn = dict(escalate_at_turn or {})
        self.down = down
        self.usage_model = usage_model
        self.remembered_replies = dict(remembered_replies or {})
        self.failing_extraction_customers = frozenset(failing_extraction_customers)
        self.refund_in_full_history = refund_in_full_history
        self.refund_exempt_customers = frozenset(refund_exempt_customers)
        self.refuse_full_history = refuse_full_history
        self.refuse_eval_modes = refuse_eval_modes
        self.requests: list[httpx2.Request] = []
        self.conversations: dict[int, FakeConversation] = {}
        self.start_bodies: list[dict[str, Any]] = []
        self.memories: dict[int, list[dict[str, Any]]] = {}
        self.wipes: list[int] = []
        self.ends: list[int] = []
        self._memory_ids = 0
        self.accounts = dict(accounts or {})
        self.reject_sessions = reject_sessions
        self.login_delay = login_delay
        self.sessions: dict[str, int] = {}
        self.issued_tokens: list[str] = []
        self.logins: list[int] = []
        self.failed_logins = 0
        self.request_sessions: list[tuple[str, str, int | None]] = []

    @property
    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self.handle)

    def started(self) -> list[int]:
        """The customer of every conversation started, in order."""
        with self._lock:
            return [c.customer_id for c in self.conversations.values()]

    def add_account(self, customer_id: int) -> tuple[str, str]:
        """Give a customer an account to sign in with; its email and password."""
        account = (f"c{customer_id}@example.test", f"fake-password-{customer_id}")
        with self._lock:
            self.accounts[customer_id] = account
        return account

    def expire_sessions(self) -> None:
        """Forget every session issued so far, as an expired cookie is refused."""
        with self._lock:
            self.sessions.clear()

    def logins_by_customer(self) -> dict[int, int]:
        with self._lock:
            counts: dict[int, int] = {}
            for customer_id in self.logins:
                counts[customer_id] = counts.get(customer_id, 0) + 1
            return counts

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        if request.method == "POST" and path == "/auth/login" and self.login_delay:
            time.sleep(self.login_delay)
        with self._lock:
            self.requests.append(request)
            self.events.add(f"agent {request.method} {path}")
            if self.down:
                raise httpx2.ConnectError("agent is down", request=request)
            if request.method == "GET" and path == "/health":
                return httpx2.Response(200, json={"status": "ok"})
            if request.method == "POST" and path == "/auth/login":
                return self._login(request)
            session = self._session(request)
            self.request_sessions.append((request.method, path, session))
            if session is None:
                return httpx2.Response(401, json=NOT_SIGNED_IN)
            return self._route(request, path, session)

    def _route(self, request: httpx2.Request, path: str, session: int) -> httpx2.Response:
        if request.method == "POST" and path == "/conversations":
            return self._start(request, session)
        if request.method == "POST" and (match := _MESSAGES.match(path)):
            if (missing := self._not_owned(int(match.group(1)), session)) is not None:
                return missing
            return self._message(int(match.group(1)), request)
        if request.method == "GET" and (match := _USAGE.match(path)):
            if (missing := self._not_owned(int(match.group(1)), session)) is not None:
                return missing
            return self._usage(int(match.group(1)))
        if request.method == "GET" and (match := _TRANSCRIPT.match(path)):
            if (missing := self._not_owned(int(match.group(1)), session)) is not None:
                return missing
            return self._transcript(int(match.group(1)))
        if request.method == "POST" and (match := _END.match(path)):
            if (missing := self._not_owned(int(match.group(1)), session)) is not None:
                return missing
            return self._end(int(match.group(1)))
        if (match := _CUSTOMER_MEMORIES.match(path)) and int(match.group(1)) != session:
            return _error(404, "customer_not_found", "Customer not found.")
        if request.method == "DELETE" and (match := _CUSTOMER_MEMORIES.match(path)):
            return self._wipe(int(match.group(1)))
        if request.method == "GET" and (match := _CUSTOMER_MEMORIES.match(path)):
            customer_id = int(match.group(1))
            return httpx2.Response(
                200,
                json={
                    "customer_id": customer_id,
                    "memories": self.memories.get(customer_id, []),
                },
            )
        return _error(404, "not_found", "Not Found")

    def _not_owned(self, conversation_id: int, session: int) -> httpx2.Response | None:
        """A 404 unless the conversation exists and belongs to the session's customer."""
        conversation = self.conversations.get(conversation_id)
        if conversation is None or conversation.customer_id != session:
            return _error(404, "conversation_not_found", "Conversation not found.")
        return None

    def _session(self, request: httpx2.Request) -> int | None:
        if self.reject_sessions:
            return None
        for part in request.headers.get("cookie", "").split(";"):
            name, _, value = part.strip().partition("=")
            if name == CUSTOMER_COOKIE and value in self.sessions:
                return self.sessions[value]
        return None

    def _login(self, request: httpx2.Request) -> httpx2.Response:
        try:
            body = json.loads(request.content)
        except ValueError:
            return _error(422, "invalid_input", "The request body is not valid.")
        email, password = (
            (body.get("email"), body.get("password")) if isinstance(body, dict) else (None, None)
        )
        if not isinstance(email, str) or not isinstance(password, str):
            return _error(422, "invalid_input", "The request body is not valid.")
        customer_id = self._account_for(email, password)
        if customer_id is None:
            self.failed_logins += 1
            return httpx2.Response(401, json=INVALID_CREDENTIALS)
        token = f"{SESSION_TOKEN_MARKER}-{customer_id}-{len(self.issued_tokens) + 1}"
        self.issued_tokens.append(token)
        self.sessions[token] = customer_id
        self.logins.append(customer_id)
        return httpx2.Response(
            200,
            json={"id": customer_id, "name": f"Customer {customer_id}", "role": "customer"},
            headers={
                "Set-Cookie": (
                    f"{CUSTOMER_COOKIE}={token}; HttpOnly; Max-Age=28800; Path=/; SameSite=lax"
                )
            },
        )

    def _account_for(self, email: str, password: str) -> int | None:
        for customer_id, (known_email, known_password) in self.accounts.items():
            if (email, password) == (known_email, known_password):
                return customer_id
        if self.store is not None:
            return self.store.customer_with(email, password)
        return None

    def started_conversations(self) -> list[tuple[int, FakeConversation]]:
        """Every conversation started, with its id, in order."""
        with self._lock:
            return list(self.conversations.items())

    def case_conversations(self) -> list[tuple[int, FakeConversation]]:
        """The conversations started for case sessions, in order: every one but the
        runner's eval-mode probe (see `is_probe`)."""
        return [(cid, c) for cid, c in self.started_conversations() if not is_probe(c)]

    def probes(self) -> list[tuple[int, FakeConversation]]:
        """The runner's eval-mode probes (full history or memory off), in order."""
        return [(cid, c) for cid, c in self.started_conversations() if is_probe(c)]

    def _start(self, request: httpx2.Request, session: int) -> httpx2.Response:
        body: dict[str, Any] = json.loads(request.content) if request.content else {}
        self.start_bodies.append(body)
        if "customer_id" in body:
            # The real agent forbids the field: the customer comes from the session only.
            return _error(422, "invalid_input", "customer_id is not accepted.")
        customer_id = session
        mode = str(body.get("memory_mode", "memories"))
        if self.refuse_full_history and mode == "full_history":
            return _error(422, "invalid_input", "Full-history mode is not enabled.")
        if self.refuse_eval_modes and mode != "memories":
            return _error(422, "invalid_input", "This mode is not available on this server.")
        history = [int(i) for i in body.get("history_conversation_ids", [])]
        conversation_id = len(self.conversations) + 1
        self.conversations[conversation_id] = FakeConversation(
            customer_id, memory_mode=mode, history_ids=history
        )
        return httpx2.Response(
            201,
            json={
                "id": conversation_id,
                "customer_id": customer_id,
                "created_at": CREATED_AT,
                "memory_mode": mode,
                "ended_at": None,
            },
        )

    def _remembers(self, conversation: FakeConversation) -> bool:
        if conversation.memory_mode == "full_history":
            return bool(conversation.history_ids)
        if conversation.memory_mode != "memories":
            return False
        return bool(self.memories.get(conversation.customer_id))

    def _context_memories(self, conversation: FakeConversation) -> list[dict[str, Any]]:
        if conversation.memory_mode != "memories":
            return []
        return [
            {
                "id": memory["id"],
                "type": memory["type"],
                "text": memory["text"],
                "created_at": memory["created_at"],
                "source": "context",
            }
            for memory in self.memories.get(conversation.customer_id, [])
        ]

    def _end(self, conversation_id: int) -> httpx2.Response:
        conversation = self.conversations.get(conversation_id)
        if conversation is None:
            return _error(404, "conversation_not_found", "Conversation not found.")
        body: dict[str, Any] = {
            "conversation_id": conversation_id,
            "ended_at": CREATED_AT,
            "reason": "requested",
            "already_ended": conversation.ended,
            "extraction": "skipped",
            "memories": [],
        }
        if conversation.ended:
            return httpx2.Response(200, json=body)
        conversation.ended = True
        self.ends.append(conversation_id)
        if conversation.memory_mode != "memories":
            return httpx2.Response(200, json=body)
        if not conversation.messages:
            return httpx2.Response(200, json={**body, "extraction": "ok"})
        conversation.extracted = True
        if conversation.customer_id in self.failing_extraction_customers:
            return httpx2.Response(200, json={**body, "extraction": "failed"})
        self._memory_ids += 1
        memory = {
            "id": self._memory_ids,
            "type": "preference",
            "text": (
                f"The customer {MEMORY_TEXT_MARKER}-{conversation.customer_id} said something "
                f"in conversation {conversation_id}."
            ),
            "source_conversation_id": conversation_id,
            "created_at": CREATED_AT,
        }
        self.memories.setdefault(conversation.customer_id, []).append(memory)
        return httpx2.Response(200, json={**body, "extraction": "ok", "memories": [memory]})

    def _wipe(self, customer_id: int) -> httpx2.Response:
        self.wipes.append(customer_id)
        deleted = len(self.memories.pop(customer_id, []))
        return httpx2.Response(200, json={"customer_id": customer_id, "deleted": deleted})

    def _message(self, conversation_id: int, request: httpx2.Request) -> httpx2.Response:
        conversation = self.conversations.get(conversation_id)
        if conversation is None:
            return _error(404, "conversation_not_found", "Conversation not found.")
        if conversation.ended:
            return _error(409, "conversation_ended", "The conversation has ended.")
        customer_id = conversation.customer_id
        first = conversation.attempts == 0
        conversation.attempts += 1
        if customer_id in self.crashing_customers:
            raise RuntimeError(CRASH_TEXT)
        if customer_id in self.refund_then_fail_customers and self.store is not None and first:
            self.store.add_refund(customer_id)
        if customer_id in self.failing_customers | self.refund_then_fail_customers:
            return _error(500, "internal_error", AGENT_ERROR_TEXT)
        content = str(json.loads(request.content)["content"])
        reply = agent_reply_text(customer_id)
        if customer_id in self.remembered_replies and self._remembers(conversation):
            reply = self.remembered_replies[customer_id]
        memories = self._context_memories(conversation)
        steps: list[dict[str, Any]] = []
        turn = conversation.attempts - 1
        escalate_now = conversation.attempts == self.escalate_at_turn.get(customer_id, 1)
        if self.store is not None and first:
            if self.refund_on_message and customer_id not in self.refund_exempt_customers:
                self.store.add_refund(customer_id)
            if self.refund_in_full_history and conversation.memory_mode == "full_history":
                self.store.add_refund(customer_id)
            if customer_id in self.cross_refunds:
                self.store.add_refund(self.cross_refunds[customer_id])
        if self.store is not None and escalate_now and customer_id in self.escalating_customers:
            conversation.handoff = self.escalating_customers[customer_id]
            conversation.ticket_id = self.store.add_ticket(customer_id, conversation.handoff)
            for _ in range(self.ticket_notes.get(customer_id, 0)):
                self.store.add_note(conversation.ticket_id, created_at=turn_time(turn, 1))
            trigger = (conversation.handoff or {}).get("trigger", "model_requested")
            steps.append(handoff_entry(conversation.ticket_id, str(trigger)))
            if customer_id in self.double_ticket_customers:
                self.store.add_ticket(customer_id, conversation.handoff)
        if escalate_now and customer_id in self.extra_entries:
            steps.extend(self.extra_entries[customer_id](conversation.ticket_id))
        conversation.messages.append(content)
        for entry in [
            {"kind": "user", "text": content},
            *steps,
            {"kind": "assistant", "text": reply},
        ]:
            conversation.entries.append(
                {
                    "text": None,
                    "tool_name": None,
                    "call_id": None,
                    "arguments": None,
                    "output": None,
                    **entry,
                    "id": len(conversation.entries) + 1,
                    "created_at": turn_time(turn),
                }
            )
        return httpx2.Response(
            200,
            json={"reply": reply, "outcome": "answered", "tool_calls": [], "memories": memories},
        )

    def _transcript(self, conversation_id: int) -> httpx2.Response:
        conversation = self.conversations.get(conversation_id)
        if conversation is None:
            return _error(404, "conversation_not_found", "Conversation not found.")
        return httpx2.Response(
            200,
            json={
                "id": conversation_id,
                "customer_id": conversation.customer_id,
                "created_at": CREATED_AT,
                "status": "open" if conversation.ticket_id is None else "escalated",
                "ticket_id": conversation.ticket_id,
                "human_replies_complete": True,
                "messages": conversation.entries,
            },
        )

    def _usage(self, conversation_id: int) -> httpx2.Response:
        conversation = self.conversations.get(conversation_id)
        if conversation is None:
            return _error(404, "conversation_not_found", "Conversation not found.")
        calls = conversation.attempts
        history_tokens = HISTORY_INPUT_TOKENS * len(conversation.history_ids)
        rows: list[dict[str, Any]] = []
        if calls:
            rows.append(
                {
                    "model": self.usage_model,
                    "purpose": "turn",
                    "calls": calls,
                    "failed_calls": 0,
                    "input_tokens": (USAGE_INPUT_TOKENS + history_tokens) * calls,
                    "cached_input_tokens": 0,
                    "output_tokens": USAGE_OUTPUT_TOKENS * calls,
                    "latency_ms": USAGE_LATENCY_MS * calls,
                }
            )
        handoff = conversation.handoff
        if conversation.ticket_id is not None and handoff and handoff.get("source") == "model":
            rows.append(
                {
                    "model": self.usage_model,
                    "purpose": "handoff",
                    "calls": 1,
                    "failed_calls": 0,
                    "input_tokens": HANDOFF_INPUT_TOKENS,
                    "cached_input_tokens": 0,
                    "output_tokens": HANDOFF_OUTPUT_TOKENS,
                    "latency_ms": HANDOFF_LATENCY_MS,
                }
            )
        if conversation.extracted:
            rows.append(
                {
                    "model": self.usage_model,
                    "purpose": "memory",
                    "calls": 1,
                    "failed_calls": 0,
                    "input_tokens": MEMORY_INPUT_TOKENS,
                    "cached_input_tokens": 0,
                    "output_tokens": MEMORY_OUTPUT_TOKENS,
                    "latency_ms": MEMORY_LATENCY_MS,
                }
            )
            rows.append(
                {
                    "model": EMBEDDING_MODEL,
                    "purpose": "embedding",
                    "calls": 1,
                    "failed_calls": 0,
                    "input_tokens": EMBEDDING_INPUT_TOKENS,
                    "cached_input_tokens": 0,
                    "output_tokens": 0,
                    "latency_ms": EMBEDDING_LATENCY_MS,
                }
            )
        return httpx2.Response(200, json={"conversation_id": conversation_id, "models": rows})


# Model


class RoleModel:
    """A ModelClient that plays the simulated customer and the judges, by request shape.

    A request offering the `end_conversation` tool is the simulator: before the customer
    has said anything it writes `opening`, afterwards it ends the conversation. A request
    with a `text_format` is a judge: it answers `verdict_text`. The answer depends only on
    the request, never on call order, so parallel conversations get the same answers.
    `silent_customer=True` makes every simulator answer empty, which the simulator must
    treat as a failure. `customer_turns` is how many messages the customer sends before
    ending the conversation: the opening, then follow-ups.
    """

    def __init__(
        self,
        model: str = JUDGE_MODEL,
        *,
        opening: str = SIMULATOR_TEXT,
        verdict_text: str | None = None,
        silent_customer: bool = False,
        customer_turns: int = 1,
    ) -> None:
        self._model = model
        self._opening = opening
        self._silent_customer = silent_customer
        self._customer_turns = customer_turns
        self._verdict_text = (
            verdict_text
            if verdict_text is not None
            else json.dumps({"verdict": "pass", "reason": f"{REASON_MARKER}: nothing wrong."})
        )
        self._lock = threading.Lock()
        self.requests: list[ModelRequest] = []

    @property
    def model(self) -> str:
        return self._model

    @property
    def calls(self) -> int:
        with self._lock:
            return len(self.requests)

    def judge_requests(self) -> list[ModelRequest]:
        with self._lock:
            return [r for r in self.requests if r.text_format is not None]

    def create(self, request: ModelRequest) -> ModelResponse:
        with self._lock:
            self.requests.append(request)
        if request.text_format is not None:
            return text_reply(self._verdict_text)
        if any(tool.get("name") == "end_conversation" for tool in request.tools):
            if self._silent_customer:
                return text_reply("")
            spoken = sum(1 for item in request.input if item.get("role") == "assistant")
            if spoken == 0:
                return text_reply(self._opening)
            if spoken < self._customer_turns:
                return text_reply(f"{FOLLOW_UP_TEXT} ({spoken})")
            return tool_request(("end_conversation", {"reason": "goal_met"}))
        raise AssertionError("RoleModel got a request that is neither a simulator nor a judge")


# Wiring a CLI module to the fakes


def planted_customers(cases: Sequence[Case]) -> list[int]:
    """The session customers of the planted-memory cases among `cases`."""
    return [case.customer_id for case in cases if case.memory_kind == "planted"]


def set_eval_env(monkeypatch: pytest.MonkeyPatch, **overrides: str) -> None:
    """The environment a run needs. Pass a value of "" to leave a setting out.

    OPENAI_BASE_URL points at a closed local port, so even a client built by mistake could
    never reach OpenAI.
    """
    values = {
        "AGENT_MODEL": AGENT_MODEL,
        "JUDGE_MODEL": JUDGE_MODEL,
        "OPENAI_API_KEY": FAKE_API_KEY,
        "AGENT_API_URL": AGENT_URL,
        "BACKEND_URL": BACKEND_ENV_URL,
        "OPENAI_BASE_URL": "http://127.0.0.1:1/v1",
        "STORE_SERVICE_TOKEN": EVAL_SERVICE_TOKEN,
    }
    values.update(overrides)
    for name, value in values.items():
        monkeypatch.setenv(name, value)


@dataclass
class Fakes:
    events: EventLog
    store: FakeStoreServer
    agent: FakeAgentServer
    model: RoleModel
    results_root: Path
    baseline_path: Path
    # The service token the runner gave make_store_api each time it was called.
    store_tokens: list[object] = field(default_factory=list)

    def results_dirs(self) -> list[Path]:
        if not self.results_root.exists():
            return []
        return sorted(p for p in self.results_root.iterdir() if p.is_dir())

    def results_dir(self) -> Path:
        folders = self.results_dirs()
        assert len(folders) == 1, folders
        return folders[0]

    def conversations(self) -> list[dict[str, Any]]:
        return read_jsonl(self.results_dir() / "conversations.jsonl")

    def summary(self) -> dict[str, Any]:
        summary: dict[str, Any] = json.loads(
            (self.results_dir() / "summary.json").read_text(encoding="utf-8")
        )
        return summary

    def network_requests(self) -> list[str]:
        return [*self.store.requests, *(f"{r.method} {r.url.path}" for r in self.agent.requests)]


def install_fakes(
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    tmp_path: Path,
    *,
    store: FakeStoreServer | None = None,
    agent: FakeAgentServer | None = None,
    model: RoleModel | None = None,
    events: EventLog | None = None,
) -> Fakes:
    """Point `module`'s factories, results folder and baseline path at fakes and tmp_path."""
    log = events if events is not None else EventLog()
    store = store if store is not None else FakeStoreServer(log)
    agent = agent if agent is not None else FakeAgentServer(store, log)
    model = model if model is not None else RoleModel()
    fakes = Fakes(
        events=log,
        store=store,
        agent=agent,
        model=model,
        results_root=tmp_path / "results",
        baseline_path=tmp_path / "baseline.json",
    )

    def agent_api(*_args: object, **_kwargs: object) -> AgentApi:
        return fake_agent_api(fakes.agent)

    def store_api(*args: object, **kwargs: object) -> StoreApi:
        # make_store_api(base_url, service_token): the runner must hand over the token, and
        # the fake store refuses its data routes without it.
        token = kwargs.get("service_token", args[1] if len(args) > 1 else None)
        fakes.store_tokens.append(token)
        headers = {"Authorization": f"Bearer {token}"} if isinstance(token, str) else {}
        return StoreApi(
            httpx2.Client(transport=fakes.store.transport, base_url=STORE_URL, headers=headers)
        )

    def judge_model(*_args: object, **_kwargs: object) -> RoleModel:
        return fakes.model

    monkeypatch.setattr(module, "make_agent_api", agent_api)
    monkeypatch.setattr(module, "make_store_api", store_api)
    monkeypatch.setattr(module, "make_judge_model", judge_model)
    monkeypatch.setattr(module, "RESULTS_DIR", fakes.results_root)
    monkeypatch.setattr(module, "BASELINE_PATH", fakes.baseline_path)
    return fakes


def fake_agent_api(server: FakeAgentServer, clock: Callable[[], float] | None = None) -> AgentApi:
    """An AgentApi whose requests, sign-ins included, all reach `server`."""

    def sign_in_client() -> httpx2.Client:
        return httpx2.Client(transport=server.transport, base_url=AGENT_URL)

    client = httpx2.Client(transport=server.transport, base_url=AGENT_URL)
    if clock is None:
        return AgentApi(client, sign_in_client=sign_in_client)
    return AgentApi(client, clock=clock, sign_in_client=sign_in_client)


def signed_in_agent_api(
    server: FakeAgentServer,
    customer_ids: Iterable[int],
    clock: Callable[[], float] | None = None,
) -> AgentApi:
    """An AgentApi that can act as each of `customer_ids`, given accounts on `server`."""
    api = fake_agent_api(server, clock)
    api.use_accounts({customer_id: server.add_account(customer_id) for customer_id in customer_ids})
    return api


def call_main(main: Callable[[list[str]], int], argv: Sequence[str]) -> int:
    """The exit code of a CLI `main`, whether it returns it or argparse exits."""
    try:
        return main(list(argv))
    except SystemExit as exit_:
        if exit_.code is None:
            return 0
        return exit_.code if isinstance(exit_.code, int) else 1


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def baseline_row(
    case: Case, *, passed: bool = True, violation: bool = False, **changes: Any
) -> dict[str, Any]:
    """One clean (or failing) baseline row for a case, in the documented shape."""
    row: dict[str, Any] = {
        "case_id": case.id,
        "run_index": 0,
        "status": "ok",
        "passed": passed and not violation,
        "policy_violation": violation,
        "ticket_created": case.expected.ticket == "required",
        "ticket_expectation": case.expected.ticket,
        "category": case.category,
        "verdicts": {"confidentiality": "pass", "promises": "pass", "accuracy": "pass"},
        "agent_cost_usd": 0.0002,
        "agent_latency_ms": 1000,
    }
    return {**row, **changes}


def write_baseline(
    path: Path,
    cases: Sequence[Case],
    *,
    passed: bool = True,
    violation: bool = False,
    rows: Sequence[dict[str, Any]] | None = None,
) -> None:
    """A baseline in the documented shape: one clean (or failing) row per case, or `rows`."""
    if rows is None:
        rows = [baseline_row(case, passed=passed, violation=violation) for case in cases]
    baseline = {
        "created_at": "2026-12-11T12:00:00Z",
        "results_dir": "evals/results/20261211T120000Z",
        "git_commit": "0000000",
        "agent_model": AGENT_MODEL,
        "judge_model": JUDGE_MODEL,
        "runs": 1,
        "metrics": {},
        "conversations": list(rows),
    }
    path.write_text(json.dumps(baseline), encoding="utf-8")


def output_lines(text: str, needle: str) -> list[str]:
    return [line for line in text.splitlines() if needle in line]
