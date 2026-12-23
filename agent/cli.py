"""Chat with the agent in the terminal, as one customer.

    uv run --env-file .env python -m agent.cli --customer 1

Runs the agent in this process (no agent API needed), against the store API at BACKEND_URL
and the agent database. Tool calls are printed as they happen. Leaving with `exit` or end of
input ends the conversation, which saves memories from it for the next one.
"""

import argparse
import re
import sys
from collections.abc import Callable, Sequence

from agent.config import ConfigError, load_settings
from agent.conversations import ConversationEnded
from agent.logs import configure_logging
from agent.loop import ReplyEvent, ToolCallEvent, ToolResultEvent, TurnEvent
from agent.service import AgentService, CustomerNotFound, EndResult, build_service
from agent.spending import PAUSED_MESSAGE, DemoPaused
from agent.tools.store_client import StoreUnavailable, validate_id

PROMPT = "you> "
EXIT_COMMAND = "exit"

# Model text, tool names and tool arguments come from the model, so they must not be able
# to drive the terminal (colours, cursor moves, window titles, rewritten lines). Escape
# sequences go whole, so no leftover "[31m" is printed; then any other control character.
_ESCAPE_SEQUENCES = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]"  # CSI: colours, cursor moves, clearing
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"  # OSC: window title and the like
    r"|\x1b[ -/]*[0-~]"  # any other escape, such as ESC c (reset the terminal)
    r"|\x9b[0-?]*[ -/]*[@-~]"  # CSI in its one-byte C1 form
)
# C0 except newline and tab, DEL, and C1.
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def terminal_safe(text: str) -> str:
    return _CONTROL_CHARACTERS.sub("", _ESCAPE_SEQUENCES.sub("", text))


def render_event(event: TurnEvent) -> str | None:
    """The line to print for a step, or None for a step not worth a line."""
    if isinstance(event, ToolCallEvent):
        return terminal_safe(f"[tool] {event.name} {event.arguments}")
    if isinstance(event, ReplyEvent):
        return terminal_safe(event.text)
    if isinstance(event, ToolResultEvent) and not event.ok:
        # Of the tool results, only a failure is worth showing.
        return terminal_safe(f"[tool] {event.name} failed: {event.error}")
    # A successful tool result, or the saved notes the turn used.
    return None


def chat(
    service: AgentService,
    customer_id: int,
    read_line: Callable[[str], str] = input,
    write: Callable[[str], None] = print,
) -> int:
    """Chat until `exit` or end of input; the conversation's id, still open."""
    conversation = service.start_conversation(customer_id)
    write(
        f"Conversation {conversation.id} as customer {customer_id}. Type '{EXIT_COMMAND}' to leave."
    )
    while True:
        try:
            line = read_line(PROMPT)
        except EOFError:
            return conversation.id
        if line.strip() == EXIT_COMMAND:
            return conversation.id
        if not line.strip():
            continue
        # An operator's tool with no sign-in: it acts as the --customer it was given, and
        # the service's owner check still applies to every call.
        for event in service.send_message(conversation.id, line, customer_id=customer_id):
            rendered = render_event(event)
            if rendered is not None:
                write(rendered)


def describe_end(result: EndResult) -> str:
    if result.extraction == "failed":
        return f"Conversation {result.conversation_id} ended. No memories could be saved."
    return f"Conversation {result.conversation_id} ended. Memories saved: {len(result.memories)}."


def _customer_id(text: str) -> int:
    try:
        return validate_id(int(text))
    except ValueError:
        raise argparse.ArgumentTypeError("must be a customer id from 1 to 2147483647") from None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m agent.cli", description="Chat with the support agent as one customer."
    )
    parser.add_argument(
        "--customer", type=_customer_id, required=True, help="the signed-in customer's id"
    )
    args = parser.parse_args(argv)
    configure_logging()
    try:
        service = build_service(load_settings())
        conversation_id = chat(service, args.customer)
        # Ended here rather than in chat, so an interrupted chat (Ctrl-C) is left to the
        # agent API's idle sweep instead of extracting from a half-finished exchange.
        print(describe_end(service.end_conversation(conversation_id, customer_id=args.customer)))
    except ConfigError as error:
        print(error, file=sys.stderr)
        return 1
    except CustomerNotFound:
        print(f"No customer {args.customer} in the store.", file=sys.stderr)
        return 1
    except StoreUnavailable:
        print("The store API could not be reached. Is it running?", file=sys.stderr)
        return 1
    except ConversationEnded:
        # Ended elsewhere, usually by the agent API's idle sweep, which also saved its
        # memories; it is never reopened, so the only way on is a new chat.
        print(
            "This conversation has ended elsewhere, for example after being left idle. Start "
            "the chat again to continue.",
            file=sys.stderr,
        )
        return 1
    except DemoPaused:
        # Paused until the next UTC midnight, so there is no point in asking again now. The
        # conversation stays open for the idle sweep, as after an interrupted chat.
        print(PAUSED_MESSAGE, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
