"""The agent API the web UI calls.

Routes are plain `def` functions: the agent is synchronous end to end (SDK, store client,
database), so FastAPI runs each request in its thread pool, and a streamed reply pulls the
next turn event in a worker thread too. /health is the exception: it is `async`, so it
answers on the event loop even when every worker thread is busy with a turn.

Two guards run before any route: a Host check (a web page on another site cannot reach
the API through DNS rebinding) and a cap on the request body size.
"""

import json
import logging
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from typing import Annotated, Any

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.sse import EventSourceResponse, format_sse_event
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agent.config import AgentSettings, load_settings
from agent.errors import register_error_handlers
from agent.logs import configure_logging
from agent.loop import ReplyEvent, ToolCallEvent, ToolResultEvent, TurnEvent
from agent.middleware import BodySizeLimit
from agent.schemas import (
    ConversationCreate,
    ConversationOut,
    ErrorBody,
    HealthOut,
    MessageIn,
    PathId,
    ToolCallOut,
    TranscriptOut,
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


def _service(request: Request) -> AgentService:
    service: AgentService = request.app.state.service
    return service


ServiceDep = Annotated[AgentService, Depends(_service)]
router = APIRouter()


def _errors(*statuses: int) -> dict[int | str, dict[str, Any]]:
    return {status: {"model": ErrorBody} for status in statuses}


@router.get("/health")
async def health() -> HealthOut:
    """Liveness only: no database or store call."""
    return HealthOut(status="ok")


@router.post("/conversations", status_code=201, responses=_errors(404, 422, 503))
def start_conversation(body: ConversationCreate, service: ServiceDep) -> ConversationOut:
    """Start a conversation for a customer the store knows."""
    return ConversationOut.model_validate(service.start_conversation(body.customer_id))


@router.post(
    "/conversations/{conversation_id}/messages",
    response_model=None,
    responses={
        200: {
            "model": TurnOut,
            "description": "The turn as server-sent events, or whole with stream=false.",
            "content": {"text/event-stream": {}},
        },
        **_errors(404, 422),
    },
)
def send_message(
    conversation_id: PathId, body: MessageIn, service: ServiceDep, stream: bool = True
) -> TurnOut | EventSourceResponse:
    """Send the customer's message and get the agent's reply."""
    # Raises ConversationNotFound here, before any streaming starts, so it is a JSON 404.
    events = service.send_message(conversation_id, body.content)
    if stream:
        return EventSourceResponse(sse_stream(events), headers=SSE_HEADERS)
    return collect_turn(events)


@router.get("/conversations/{conversation_id}", responses=_errors(404, 422))
def get_transcript(conversation_id: PathId, service: ServiceDep) -> TranscriptOut:
    """The conversation's messages, tool calls and tool results, oldest first."""
    return service.transcript(conversation_id)


@router.get("/conversations/{conversation_id}/usage", responses=_errors(404, 422))
def get_usage(conversation_id: PathId, service: ServiceDep) -> UsageOut:
    """Model calls per model: attempts, tokens and latency. Read-only, no message content."""
    return service.usage(conversation_id)


def collect_turn(events: Iterator[TurnEvent]) -> TurnOut:
    """Run the whole turn and gather its events into one body."""
    tool_calls: list[ToolCallOut] = []
    pending: ToolCallEvent | None = None
    for event in events:
        if isinstance(event, ToolCallEvent):
            pending = event
        elif isinstance(event, ToolResultEvent) and pending is not None:
            tool_calls.append(ToolCallOut(**asdict(pending), ok=event.ok, error=event.error))
            pending = None
        elif isinstance(event, ReplyEvent):
            return TurnOut(reply=event.text, outcome=event.outcome, tool_calls=tool_calls)
    raise RuntimeError("the turn ended without a reply")


def sse_stream(events: Iterator[TurnEvent]) -> Iterator[bytes]:
    """One server-sent event per step. An unexpected failure ends the stream with an
    `error` event, because the 200 status has already been sent."""
    try:
        for event in events:
            yield format_sse_event(event=_event_name(event), data_str=json.dumps(asdict(event)))
    except Exception:
        logger.exception("Turn failed while streaming")
        error = {"code": "internal_error", "message": STREAM_ERROR_MESSAGE}
        yield format_sse_event(event="error", data_str=json.dumps(error))


def _event_name(event: TurnEvent) -> str:
    if isinstance(event, ToolCallEvent):
        return "tool_call"
    if isinstance(event, ToolResultEvent):
        return "tool_result"
    return "reply"


def create_app(
    settings: AgentSettings | None = None,
    *,
    service: AgentService | None = None,
    allowed_hosts: Sequence[str] = DEFAULT_ALLOWED_HOSTS,
) -> FastAPI:
    """Build the app. Without an injected service, it builds the real one from settings and
    raises ConfigError when the model name or API key is missing, so the server never starts
    half-configured."""
    configure_logging()
    if service is None:
        service = build_service(settings or load_settings())
    app = FastAPI(
        title="Support agent API",
        version="0.1.0",
        description="Chat with the store's support agent.",
    )
    app.state.service = service
    register_error_handlers(app)
    app.include_router(router)
    # The last one added runs first: an unknown Host is refused before the body is read.
    app.add_middleware(BodySizeLimit)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))
    return app
