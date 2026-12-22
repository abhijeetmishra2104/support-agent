"""The agent API the web UI calls.

Routes are plain `def` functions: the agent is synchronous end to end (SDK, store client,
database), so FastAPI runs each request in its thread pool, and a streamed reply pulls the
next turn event in a worker thread too. /health is the exception: it is `async`, so it
answers on the event loop even when every worker thread is busy with a turn.

Guards run before any route: a Host check (a web page on another site cannot reach the
API through DNS rebinding), a refusal of writes from any page but the web UI's origin, and
a cap on the request body size. When WEB_ORIGIN is set, CORS lets that one origin (the web
UI) call the API from a browser. Starting a conversation, sending a message and ending a
conversation each have a per-address rate limit of their own, because each can cost a store
or model call. The service pauses messages, and the memory extraction at an end, once the
day's model cost is over the limit.

When the app builds its own service, it also runs the idle sweeper for as long as it
serves, so conversations left open are ended and their memories saved.
"""

import json
import logging
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, FastAPI, Request, Response
from fastapi.sse import EventSourceResponse, format_sse_event
from starlette.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agent.config import AgentSettings, load_settings
from agent.errors import register_error_handlers
from agent.idle import IdleSweeper
from agent.logs import configure_logging
from agent.loop import MemoriesEvent, ReplyEvent, ToolCallEvent, ToolResultEvent, TurnEvent
from agent.middleware import BodySizeLimit, OriginCheck
from agent.ratelimit import FixedWindowLimiter
from agent.schemas import (
    ConversationCreate,
    ConversationOut,
    EndOut,
    ErrorBody,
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
from agent.service import AgentService, build_service

logger = logging.getLogger(__name__)

STREAM_ERROR_MESSAGE = "The agent had an internal error. Please try again."
# Host names the API answers to, any port: local use and the compose service name.
DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = ("localhost", "127.0.0.1", "agent")
# Without these, a proxy may hold the events back and deliver the reply all at once.
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
# The methods the routes use: GET and POST for conversations, DELETE for forgetting memories.
CORS_METHODS: tuple[str, ...] = ("GET", "POST", "DELETE")
# The routes with a rate limit. Each has its own counts, so using up one leaves the others.
LimitedRoute = Literal["start", "message", "end"]
LIMITED_ROUTES: tuple[LimitedRoute, ...] = ("start", "message", "end")


def _service(request: Request) -> AgentService:
    service: AgentService = request.app.state.service
    return service


def _rate_limit(route: LimitedRoute) -> Callable[[Request], None]:
    """A route dependency that counts the request against the client's allowance for
    `route`; it raises RateLimited when that is used up.

    Dependencies run before the path and the body are checked against the schema, so a
    request answered 404, or 422 for a bad id or a JSON body of the wrong shape, still
    counts. A body that is not JSON at all is the exception: FastAPI refuses it with 422
    while reading it, before any dependency runs, so it is not counted; it reaches nothing
    and costs nothing. The key is the connection's own address: X-Forwarded-For is written
    by the client, so trusting it would let anyone pick a new address per request.
    """

    def limit(request: Request) -> None:
        limiters: dict[LimitedRoute, FixedWindowLimiter] = request.app.state.rate_limiters
        limiter = limiters.get(route)
        if limiter is None:
            return
        # Behind a proxy every client shares the proxy's address: one allowance for all,
        # which fails safe.
        limiter.hit(request.client.host if request.client else "unknown")

    return limit


ServiceDep = Annotated[AgentService, Depends(_service)]
router = APIRouter()


def _errors(*statuses: int) -> dict[int | str, dict[str, Any]]:
    return {status: {"model": ErrorBody} for status in statuses}


@router.get("/health")
async def health() -> HealthOut:
    """Liveness only: no database or store call."""
    return HealthOut(status="ok")


@router.post(
    "/conversations",
    status_code=201,
    responses=_errors(404, 422, 429, 503),
    dependencies=[Depends(_rate_limit("start"))],
)
def start_conversation(body: ConversationCreate, service: ServiceDep) -> ConversationOut:
    """Start a conversation for a customer the store knows. In full_history mode, the
    named earlier conversations (this customer's own) are replayed instead of the notes;
    in off mode, memory is switched off (no notes, memory tools, memory policy or
    extraction). Both modes are for the evals and are refused with 422, before the customer
    is looked up, unless eval modes are on. 429 when this address started too many
    conversations this minute."""
    conversation = service.start_conversation(
        body.customer_id, body.memory_mode, body.history_conversation_ids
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
        **_errors(404, 409, 422, 429, 503),
    },
    dependencies=[Depends(_rate_limit("message"))],
)
def send_message(
    conversation_id: PathId, body: MessageIn, service: ServiceDep, stream: bool = True
) -> TurnOut | EventSourceResponse:
    """Send the customer's message and get the agent's reply. 429 when this address sent too
    many messages this minute; 503 when the demo is paused for today's spending limit."""
    # Raises ConversationNotFound, ConversationEnded or DemoPaused here, before any
    # streaming starts, so it is a JSON 404, 409 or 503.
    events = service.send_message(conversation_id, body.content)
    if stream:
        return EventSourceResponse(sse_stream(events), headers=SSE_HEADERS)
    return collect_turn(events)


@router.post(
    "/conversations/{conversation_id}/end",
    responses=_errors(404, 422, 429),
    dependencies=[Depends(_rate_limit("end"))],
)
def end_conversation(conversation_id: PathId, service: ServiceDep) -> EndOut:
    """End the conversation and save memories from it. Ending again changes nothing and
    reports the first end. While the demo is paused for today's spending limit it still
    ends, with extraction "skipped". 429 when this address ended too many conversations
    this minute."""
    return EndOut.model_validate(service.end_conversation(conversation_id), from_attributes=True)


@router.get("/conversations/{conversation_id}", responses=_errors(404, 422))
def get_transcript(conversation_id: PathId, service: ServiceDep) -> TranscriptOut:
    """The conversation's messages, tool calls and tool results, oldest first."""
    return service.transcript(conversation_id)


@router.get("/conversations/{conversation_id}/usage", responses=_errors(404, 422))
def get_usage(conversation_id: PathId, service: ServiceDep) -> UsageOut:
    """Model calls per model: attempts, tokens and latency. Read-only, no message content."""
    return service.usage(conversation_id)


# Memory routes. They never call the store: memories live in the agent database only.


@router.get("/customers/{customer_id}/memories", responses=_errors(422, 503))
def list_memories(customer_id: PathId, service: ServiceDep) -> MemoryListOut:
    """The customer's active memories, newest first."""
    memories = service.list_memories(customer_id)
    return MemoryListOut(
        customer_id=customer_id,
        memories=[MemoryOut.model_validate(memory) for memory in memories],
    )


@router.delete(
    "/customers/{customer_id}/memories/{memory_id}",
    status_code=204,
    response_class=Response,
    responses=_errors(404, 422, 503),
)
def delete_memory(customer_id: PathId, memory_id: PathId, service: ServiceDep) -> None:
    """Delete one memory for good, with the older versions it replaced. 404 when it is not
    this customer's."""
    service.delete_memory(customer_id, memory_id)


@router.delete("/customers/{customer_id}/memories", responses=_errors(422, 503))
def delete_memories(customer_id: PathId, service: ServiceDep) -> MemoriesDeletedOut:
    """Delete all the customer's memories for good, superseded ones included."""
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


def create_app(
    settings: AgentSettings | None = None,
    *,
    service: AgentService | None = None,
    allowed_hosts: Sequence[str] | None = None,
) -> FastAPI:
    """Build the app. Without an injected service, it builds the real one from settings and
    raises ConfigError when a model name (agent or embedding) or the API key is missing, so
    the server never starts half-configured.

    `allowed_hosts` replaces the Host check's list; None means the defaults plus the
    settings' ALLOWED_HOSTS."""
    configure_logging()
    # Read even with an injected service, because the CORS origin comes from settings too.
    settings = settings or load_settings()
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
    limit = settings.message_rate_limit_per_minute
    # One limiter per route, all with the same allowance; none when the setting is unset.
    app.state.rate_limiters = (
        {} if limit is None else {route: FixedWindowLimiter(limit) for route in LIMITED_ROUTES}
    )
    register_error_handlers(app)
    app.include_router(router)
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
            allow_credentials=False,
            max_age=600,
        )
    app.add_middleware(OriginCheck, web_origin=settings.web_origin)
    if allowed_hosts is None:
        allowed_hosts = (*DEFAULT_ALLOWED_HOSTS, *settings.allowed_hosts)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))
    return app
