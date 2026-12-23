"""The agent API the web UI calls.

Routes are plain `def` functions: the agent is synchronous end to end (SDK, store client,
database), so FastAPI runs each request in its thread pool, and a streamed reply pulls the
next turn event in a worker thread too. /health is the exception: it is `async`, so it
answers on the event loop even when every worker thread is busy with a turn.

Guards run before any route: a Host check (a web page on another site cannot reach the
API through DNS rebinding), a refusal of writes from any page but the web UI's origin, and
a cap on the request body size. When WEB_ORIGIN is set, CORS lets that one origin (the web
UI) call the API from a browser, with its session cookie. Starting a conversation, sending
a message and ending a conversation each have a per-address rate limit of their own, because
each can cost a store or model call. The service pauses messages, and the memory extraction
at an end, once the day's model cost is over the limit.

Every route that acts for a customer takes the customer from the signed session cookie,
never from the path or the body, and answers 401 not_signed_in without one. A conversation,
memory or customer path of anyone else's is 404, exactly like a missing one, so the answer
never reveals what exists. Signing in lives in api_auth.py, the staff console in
api_console.py, the staff usage summary in api_admin.py.

Every request writes one JSON line on the `agent.access` logger: method, route template,
status, duration and client address, never the path, query, headers or body.

When the app builds its own service, it also runs the idle sweeper for as long as it
serves, so conversations left open are ended and their memories saved.
"""

import json
import logging
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import APIRouter, Depends, FastAPI, Response
from fastapi.sse import EventSourceResponse, format_sse_event
from starlette.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agent.api_admin import router as admin_router
from agent.api_auth import router as auth_router
from agent.api_console import router as console_router
from agent.auth import SessionSigner, SessionUser
from agent.config import AgentSettings, load_settings, refuse_eval_modes_in_production
from agent.deps import (
    LIMITED_ROUTES,
    CustomerDep,
    LimitedRoute,
    ServiceDep,
    error_responses,
    rate_limit,
)
from agent.errors import register_error_handlers
from agent.idle import IdleSweeper
from agent.logs import configure_logging
from agent.loop import MemoriesEvent, ReplyEvent, ToolCallEvent, ToolResultEvent, TurnEvent
from agent.middleware import BodySizeLimit, OriginCheck, RequestLog
from agent.ratelimit import FixedWindowLimiter
from agent.schemas import (
    ConversationCreate,
    ConversationOut,
    EndOut,
    HealthOut,
    MemoriesDeletedOut,
    MemoriesEventOut,
    MemoryListOut,
    MemoryOut,
    MessageIn,
    NoteOut,
    PathId,
    ToolCallOut,
    TranscriptOut,
    TurnMemoryOut,
    TurnOut,
    UsageOut,
)
from agent.service import AgentService, CustomerNotFound, build_service
from agent.tools.base import utc_now
from agent.tools.schemas import OrderSummaryView
from agent.usage import RefusalCounters, UsageSummaryCache

logger = logging.getLogger(__name__)

STREAM_ERROR_MESSAGE = "The agent had an internal error. Please try again."
# Host names the API answers to, any port: local use and the compose service name.
DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = ("localhost", "127.0.0.1", "agent")
# Without these, a proxy may hold the events back and deliver the reply all at once.
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
# The methods the routes use: GET and POST for conversations, DELETE for forgetting memories.
CORS_METHODS: tuple[str, ...] = ("GET", "POST", "DELETE")
router = APIRouter()


@router.get("/health")
async def health() -> HealthOut:
    """Liveness only: no database or store call."""
    return HealthOut(status="ok")


@router.post(
    "/conversations",
    status_code=201,
    responses=error_responses(401, 404, 422, 429, 503),
    dependencies=[Depends(rate_limit("start"))],
)
def start_conversation(
    body: ConversationCreate, customer: CustomerDep, service: ServiceDep
) -> ConversationOut:
    """Start a conversation for the signed-in customer. In full_history mode, the
    named earlier conversations (this customer's own) are replayed instead of the notes;
    in off mode, memory is switched off (no notes, memory tools, memory policy or
    extraction). Both modes are for the evals and are refused with 422, before the customer
    is looked up, unless eval modes are on. 429 when this address started too many
    conversations this minute."""
    conversation = service.start_conversation(
        customer.id, body.memory_mode, body.history_conversation_ids
    )
    return ConversationOut.model_validate(conversation)


@router.post(
    "/conversations/{conversation_id}/messages",
    response_model=None,
    responses={
        200: {
            "model": TurnOut,
            "description": "The turn as server-sent events, or whole with stream=false.",
            "content": {"text/event-stream": {}},
        },
        **error_responses(401, 404, 409, 422, 429, 503),
    },
    dependencies=[Depends(rate_limit("message"))],
)
def send_message(
    conversation_id: PathId,
    body: MessageIn,
    customer: CustomerDep,
    service: ServiceDep,
    stream: bool = True,
) -> TurnOut | EventSourceResponse:
    """Send the customer's message and get the agent's reply. 429 when this address sent too
    many messages this minute; 503 when the demo is paused for today's spending limit."""
    # The session was checked by the dependency, and the service raises
    # ConversationNotFound, ConversationEnded or DemoPaused here, all before any streaming
    # starts, so each is a JSON 401, 404, 409 or 503.
    events = service.send_message(conversation_id, body.content, customer_id=customer.id)
    if stream:
        return EventSourceResponse(sse_stream(events), headers=SSE_HEADERS)
    return collect_turn(events)


@router.post(
    "/conversations/{conversation_id}/end",
    responses=error_responses(401, 404, 422, 429),
    dependencies=[Depends(rate_limit("end"))],
)
def end_conversation(conversation_id: PathId, customer: CustomerDep, service: ServiceDep) -> EndOut:
    """End the conversation and save memories from it. Ending again changes nothing and
    reports the first end. While the demo is paused for today's spending limit it still
    ends, with extraction "skipped". 429 when this address ended too many conversations
    this minute."""
    result = service.end_conversation(conversation_id, customer_id=customer.id)
    return EndOut.model_validate(result, from_attributes=True)


@router.get("/conversations/{conversation_id}", responses=error_responses(401, 404, 422))
def get_transcript(
    conversation_id: PathId, customer: CustomerDep, service: ServiceDep
) -> TranscriptOut:
    """The conversation's messages, tool calls and tool results, oldest first."""
    return service.transcript(conversation_id, customer_id=customer.id)


@router.get("/conversations/{conversation_id}/usage", responses=error_responses(401, 404, 422))
def get_usage(conversation_id: PathId, customer: CustomerDep, service: ServiceDep) -> UsageOut:
    """Model calls per model: attempts, tokens and latency. Read-only, no message content."""
    return service.usage(conversation_id, customer_id=customer.id)


# Customer routes. The path keeps the customer id, so the web UI's URLs stay as they were,
# but it must be the signed-in customer's own.


def _require_own(customer_id: int, customer: SessionUser) -> None:
    """Another customer's id answers exactly as a missing customer's does."""
    if customer_id != customer.id:
        raise CustomerNotFound()


@router.get("/customers/{customer_id}/orders", responses=error_responses(401, 404, 422, 503))
def list_orders(
    customer_id: PathId, customer: CustomerDep, service: ServiceDep
) -> list[OrderSummaryView]:
    """The signed-in customer's orders, newest first, as the store lists them. The web UI
    reads them here rather than from the store, which accepts only the agent."""
    _require_own(customer_id, customer)
    return service.list_orders(customer_id)


# Memory routes. They never call the store: memories live in the agent database only.


@router.get("/customers/{customer_id}/memories", responses=error_responses(401, 404, 422, 503))
def list_memories(customer_id: PathId, customer: CustomerDep, service: ServiceDep) -> MemoryListOut:
    """The signed-in customer's active memories, newest first."""
    _require_own(customer_id, customer)
    memories = service.list_memories(customer_id)
    return MemoryListOut(
        customer_id=customer_id,
        memories=[MemoryOut.model_validate(memory) for memory in memories],
    )


@router.delete(
    "/customers/{customer_id}/memories/{memory_id}",
    status_code=204,
    response_class=Response,
    responses=error_responses(401, 404, 422, 503),
)
def delete_memory(
    customer_id: PathId, memory_id: PathId, customer: CustomerDep, service: ServiceDep
) -> None:
    """Delete one memory for good, with the older versions it replaced. 404 when it is not
    this customer's."""
    _require_own(customer_id, customer)
    service.delete_memory(customer_id, memory_id)


@router.delete("/customers/{customer_id}/memories", responses=error_responses(401, 404, 422, 503))
def delete_memories(
    customer_id: PathId, customer: CustomerDep, service: ServiceDep
) -> MemoriesDeletedOut:
    """Delete all the customer's memories for good, superseded ones included."""
    _require_own(customer_id, customer)
    return MemoriesDeletedOut(customer_id=customer_id, deleted=service.delete_memories(customer_id))


def collect_turn(events: Iterator[TurnEvent]) -> TurnOut:
    """Run the whole turn and gather its events into one body.

    Runs the events to their end, past the reply: the turn may still write after it (the
    memory cutoff after a forget), and that must be done before the response goes out, with
    any failure raised here as a 500 rather than lost when the generator is collected.
    """
    tool_calls: list[ToolCallOut] = []
    memories: list[TurnMemoryOut] = []
    pending: ToolCallEvent | None = None
    reply: ReplyEvent | None = None
    for event in events:
        if isinstance(event, ToolCallEvent):
            pending = event
        elif isinstance(event, ToolResultEvent) and pending is not None:
            tool_calls.append(ToolCallOut(**asdict(pending), ok=event.ok, error=event.error))
            pending = None
        elif isinstance(event, MemoriesEvent):
            memories.extend(
                TurnMemoryOut(**asdict(note), source=event.source) for note in event.memories
            )
        elif isinstance(event, ReplyEvent) and reply is None:
            reply = event
    if reply is None:
        raise RuntimeError("the turn ended without a reply")
    return TurnOut(
        reply=reply.text, outcome=reply.outcome, tool_calls=tool_calls, memories=memories
    )


def sse_stream(events: Iterator[TurnEvent]) -> Iterator[bytes]:
    """One server-sent event per step. An unexpected failure ends the stream with an
    `error` event, because the 200 status has already been sent."""
    try:
        for event in events:
            yield format_sse_event(event=_event_name(event), data_str=_event_data(event))
    except Exception:
        logger.exception("Turn failed while streaming")
        error = {"code": "internal_error", "message": STREAM_ERROR_MESSAGE}
        yield format_sse_event(event="error", data_str=json.dumps(error))


def _event_name(event: TurnEvent) -> str:
    if isinstance(event, ToolCallEvent):
        return "tool_call"
    if isinstance(event, ToolResultEvent):
        return "tool_result"
    if isinstance(event, MemoriesEvent):
        return "memories"
    return "reply"


def _event_data(event: TurnEvent) -> str:
    if isinstance(event, MemoriesEvent):
        # Through the schema, so the notes' datetimes become ISO strings.
        notes = [NoteOut(**asdict(note)) for note in event.memories]
        return MemoriesEventOut(source=event.source, memories=notes).model_dump_json()
    return json.dumps(asdict(event))


def _rate_limiters(settings: AgentSettings) -> dict[LimitedRoute, FixedWindowLimiter]:
    """One limiter per limited route; none for a route whose setting is unset. The message
    setting covers starting, messaging, ending and the console's writes, each with its own
    counts; sign-in has its own setting."""
    limiters: dict[LimitedRoute, FixedWindowLimiter] = {}
    if settings.message_rate_limit_per_minute is not None:
        # The staff demo account is public, so the console's replies and closes are limited
        # too. They get their own counts: sharing the new-conversation ones would let a
        # customer starting conversations lock staff out of answering, and the other way round.
        for route in LIMITED_ROUTES:
            limiters[route] = FixedWindowLimiter(settings.message_rate_limit_per_minute)
    if settings.login_rate_limit_per_minute is not None:
        limiters["login"] = FixedWindowLimiter(settings.login_rate_limit_per_minute)
    return limiters


def create_app(
    settings: AgentSettings | None = None,
    *,
    service: AgentService | None = None,
    allowed_hosts: Sequence[str] | None = None,
) -> FastAPI:
    """Build the app. Without an injected service, it builds the real one from settings and
    raises ConfigError when a model name (agent or embedding) or the API key is missing, so
    the server never starts half-configured. Production settings with the eval modes on are
    refused with ConfigError, injected service or not.

    `allowed_hosts` replaces the Host check's list; None means the defaults plus the
    settings' ALLOWED_HOSTS."""
    configure_logging()
    # Read even with an injected service, because the CORS origin comes from settings too.
    settings = settings or load_settings()
    # load_settings already checks this; settings built in code must not skip it.
    refuse_eval_modes_in_production(
        enabled=settings.enable_eval_modes, production=settings.production
    )
    sweeper: IdleSweeper | None = None
    if service is None:
        service = build_service(settings)
        # Only for the app's own service: a test's injected service is swept by the test.
        sweeper = IdleSweeper(service)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if sweeper is not None:
            sweeper.start()
        try:
            yield
        finally:
            if sweeper is not None:
                sweeper.stop()

    app = FastAPI(
        title="Support agent API",
        version="0.1.0",
        description="Chat with the store's support agent.",
        lifespan=lifespan,
    )
    app.state.service = service
    # Read by the session dependencies; the secret stays inside the signer.
    app.state.session_signer = SessionSigner(settings.session_secret)
    # Secure cookies only when the web UI is served over https: a browser drops a Secure
    # cookie set over plain http, which would make local sign-in impossible.
    app.state.secure_cookies = (settings.web_origin or "").startswith("https://")
    app.state.rate_limiters = _rate_limiters(settings)
    # Counted by the error handlers, read by the staff usage summary. On the service's
    # clock, so its days are the spending limit's days; a stand-in service with no clock of
    # its own (the route tests' spies) counts on the real UTC one.
    app.state.refusals = RefusalCounters(clock=getattr(service, "now", utc_now))
    # Per app, so a restarted agent (or a test's fresh app) starts with nothing cached.
    app.state.usage_cache = UsageSummaryCache(clock=service.now)
    register_error_handlers(app)
    app.include_router(router)
    app.include_router(auth_router)
    app.include_router(console_router)
    app.include_router(admin_router)
    # The last one added runs first: an unknown Host is refused before the body is read.
    # The origin check sits just inside the Host check, so a write from another site's page
    # is refused before CORS or any route sees it. CORS sits inside both, so a rebinding
    # page still gets 400, and outside the body cap, so the browser can read the 413
    # instead of seeing a CORS failure.
    app.add_middleware(BodySizeLimit)
    if settings.web_origin is not None:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=[settings.web_origin],
            allow_methods=list(CORS_METHODS),
            allow_headers=["Content-Type"],
            # The session cookie must travel with the web UI's requests. Safe only because
            # the origin is one exact value, never a wildcard or a list read from requests.
            allow_credentials=True,
            max_age=600,
        )
    app.add_middleware(OriginCheck, web_origin=settings.web_origin)
    if allowed_hosts is None:
        allowed_hosts = (*DEFAULT_ALLOWED_HOSTS, *settings.allowed_hosts)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))
    # Outermost, so every request is logged, those the guards above refuse included.
    app.add_middleware(RequestLog)
    return app
