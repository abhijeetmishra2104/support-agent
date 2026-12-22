"""The terminal chat: rendering of steps, the chat loop and its arguments."""

import io
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import cast

import pytest

import agent.cli
from agent.cli import chat, main, render_event
from agent.conversations import ConversationEnded
from agent.loop import ReplyEvent, ToolCallEvent, ToolResultEvent, TurnEvent
from agent.service import AgentService

CONVERSATION_ID = 7


class StubService:
    """Stands in for AgentService: one conversation, and a fixed set of events per message."""

    def __init__(self, events: list[TurnEvent]) -> None:
        self.events = events
        self.started: list[int] = []
        self.sent: list[tuple[int, str]] = []
        self.ended: list[int] = []
        # Feature 12: the customer each send and end was made for, as the CLI passed it.
        self.owners: list[tuple[str, int | None]] = []

    def start_conversation(self, customer_id: int) -> SimpleNamespace:
        self.started.append(customer_id)
        return SimpleNamespace(id=CONVERSATION_ID, customer_id=customer_id)

    def send_message(
        self, conversation_id: int, text: str, *, customer_id: int | None = None
    ) -> Iterator[TurnEvent]:
        self.sent.append((conversation_id, text))
        self.owners.append(("send_message", customer_id))
        return iter(self.events)

    def end_conversation(
        self, conversation_id: int, *, customer_id: int | None = None
    ) -> SimpleNamespace:
        # Feature 06: ending a conversation extracts memories from it.
        self.ended.append(conversation_id)
        self.owners.append(("end_conversation", customer_id))
        return SimpleNamespace(
            conversation_id=conversation_id,
            ended_at=datetime(2026, 12, 13, 12, 0, tzinfo=UTC),
            reason="requested",
            already_ended=False,
            extraction="ok",
            memories=[],
        )


def _reader(*lines: str) -> Callable[[str], str]:
    """Stands in for input(): returns the lines in order, then signals end of input."""
    remaining = list(lines)

    def read_line(prompt: str) -> str:
        if not remaining:
            raise EOFError
        return remaining.pop(0)

    return read_line


def test_tool_call_is_rendered_with_its_arguments() -> None:
    event = ToolCallEvent(call_id="c1", name="get_order", arguments='{"order_id": 1001}')

    assert render_event(event) == '[tool] get_order {"order_id": 1001}'


def test_failed_tool_result_is_rendered_with_its_error() -> None:
    event = ToolResultEvent(call_id="c1", name="get_order", ok=False, error="store_unavailable")

    assert render_event(event) == "[tool] get_order failed: store_unavailable"


def test_successful_tool_result_prints_nothing() -> None:
    event = ToolResultEvent(call_id="c1", name="get_order", ok=True, error=None)

    assert render_event(event) is None


def test_reply_is_rendered_as_its_text() -> None:
    assert render_event(ReplyEvent(text="It shipped.", outcome="answered")) == "It shipped."


def test_chat_sends_each_line_and_prints_steps_and_reply() -> None:
    service = StubService(
        [
            ToolCallEvent(call_id="c1", name="list_orders", arguments="{}"),
            ToolResultEvent(call_id="c1", name="list_orders", ok=True, error=None),
            ReplyEvent(text="Your latest order shipped.", outcome="answered"),
        ]
    )
    written: list[str] = []

    chat(
        cast(AgentService, service),
        1,
        read_line=_reader("Where is my latest order?", "exit"),
        write=written.append,
    )

    assert service.started == [1]
    assert service.sent == [(CONVERSATION_ID, "Where is my latest order?")]
    output = "\n".join(written)
    assert "[tool] list_orders {}" in output
    assert "Your latest order shipped." in output


def test_chat_ends_on_end_of_input() -> None:
    service = StubService([])

    chat(cast(AgentService, service), 1, read_line=_reader(), write=lambda _: None)

    assert service.sent == []


def test_chat_ends_on_exit_without_sending_it() -> None:
    service = StubService([])

    chat(
        cast(AgentService, service),
        1,
        read_line=_reader("exit", "never read"),
        write=lambda _: None,
    )

    assert service.sent == []


@pytest.mark.parametrize(
    "argv", [[], ["--customer"], ["--customer", "abc"]], ids=["missing", "no-value", "not-int"]
)
def test_customer_argument_must_be_an_integer(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(argv)

    assert raised.value.code == 2


# Model text and tool arguments are printed to a terminal, so they must not be able to
# drive it: no colour changes, cursor moves, title changes or line rewrites.


def _has_control_characters(text: str) -> bool:
    return any(
        (ord(char) < 0x20 and char not in "\n\t") or 0x7F <= ord(char) <= 0x9F for char in text
    )


def test_escape_sequence_is_removed_from_reply_text() -> None:
    event = ReplyEvent(text="Your order \x1b[31mshipped\x1b[0m.", outcome="answered")

    assert render_event(event) == "Your order shipped."


def test_escape_sequence_is_removed_from_tool_arguments() -> None:
    event = ToolCallEvent(call_id="c1", name="get_order", arguments='{"order_id": 1001}\x1b[2J')

    assert render_event(event) == '[tool] get_order {"order_id": 1001}'


def test_control_characters_are_removed_but_newlines_and_tabs_are_kept() -> None:
    event = ReplyEvent(text="a\x00b\x07c\x08d\re\x7ff\n\tg", outcome="answered")

    assert render_event(event) == "abcdef\n\tg"


@pytest.mark.parametrize(
    "text",
    [
        "Order\x9b31m shipped",
        "Order shipped\x85",
        "\x1b]0;owned\x07Order shipped",
        "\x1bcOrder shipped",
    ],
    ids=["c1-csi", "c1-nel", "osc-title", "esc-reset"],
)
def test_no_control_character_reaches_the_terminal(text: str) -> None:
    rendered = render_event(ReplyEvent(text=text, outcome="answered"))

    assert rendered is not None
    assert not _has_control_characters(rendered)
    assert "shipped" in rendered


def test_printable_text_is_left_alone() -> None:
    text = "Café order #1001: 2 mugs, total $45.00 ✓\nThanks!"

    assert render_event(ReplyEvent(text=text, outcome="answered")) == text


def test_chat_never_writes_an_escape_sequence() -> None:
    service = StubService(
        [
            ToolCallEvent(call_id="c1", name="list_orders", arguments="{}\x1b[1A"),
            ReplyEvent(text="\x1b[2KShipped.", outcome="answered"),
        ]
    )
    written: list[str] = []

    chat(cast(AgentService, service), 1, read_line=_reader("Orders?"), write=written.append)

    assert written[1:] == ["[tool] list_orders {}", "Shipped."]


# Feature 06: leaving the chat ends its conversation, so memories are saved from it


def test_chat_returns_its_conversation_id_on_exit() -> None:
    service = StubService([])

    conversation_id = chat(
        cast(AgentService, service), 1, read_line=_reader("exit"), write=lambda _: None
    )

    assert conversation_id == CONVERSATION_ID


def test_chat_returns_its_conversation_id_on_end_of_input() -> None:
    service = StubService([])

    conversation_id = chat(
        cast(AgentService, service), 1, read_line=_reader(), write=lambda _: None
    )

    assert conversation_id == CONVERSATION_ID


def test_chat_itself_does_not_end_the_conversation() -> None:
    service = StubService([])

    chat(cast(AgentService, service), 1, read_line=_reader("exit"), write=lambda _: None)

    assert service.ended == []


def _main_with_input(monkeypatch: pytest.MonkeyPatch, service: StubService, typed: str) -> int:
    """Run main() against `service`, with `typed` as everything the terminal sends."""
    monkeypatch.setattr(agent.cli, "load_settings", lambda: SimpleNamespace())
    monkeypatch.setattr(agent.cli, "build_service", lambda _settings: service)
    monkeypatch.setattr("sys.stdin", io.StringIO(typed))
    return main(["--customer", "1"])


@pytest.mark.parametrize("typed", ["exit\n", ""], ids=["exit", "end-of-input"])
def test_leaving_the_chat_ends_its_conversation_once(
    monkeypatch: pytest.MonkeyPatch, typed: str
) -> None:
    service = StubService([])

    code = _main_with_input(monkeypatch, service, typed)

    assert code == 0
    assert service.started == [1]
    assert service.ended == [CONVERSATION_ID]


@pytest.mark.parametrize("typed", ["exit\n", ""], ids=["exit", "end-of-input"])
def test_leaving_the_chat_prints_that_the_conversation_ended(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], typed: str
) -> None:
    _main_with_input(monkeypatch, StubService([]), typed)

    last_line = capsys.readouterr().out.strip().splitlines()[-1]
    assert str(CONVERSATION_ID) in last_line
    assert "ended" in last_line.lower()


def test_messages_are_sent_before_the_conversation_is_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = StubService([ReplyEvent(text="It shipped.", outcome="answered")])

    code = _main_with_input(monkeypatch, service, "Where is my order?\nexit\n")

    assert code == 0
    assert service.sent == [(CONVERSATION_ID, "Where is my order?")]
    assert service.ended == [CONVERSATION_ID]


# Review fix A5: a conversation that has already ended (the idle sweep got there first)


class EndedService(StubService):
    """A service whose conversation was ended elsewhere: every message is refused."""

    def send_message(
        self, conversation_id: int, text: str, *, customer_id: int | None = None
    ) -> Iterator[TurnEvent]:
        self.sent.append((conversation_id, text))
        raise ConversationEnded()


def test_a_conversation_ended_elsewhere_stops_the_chat_with_a_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    service = EndedService([])

    code = _main_with_input(monkeypatch, service, "Hello?\nStill there?\n")

    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert isinstance(code, int)
    assert service.sent == [(CONVERSATION_ID, "Hello?")]
    assert "ended" in output.lower()
    assert "Traceback" not in output
    assert "ConversationEnded" not in output


# Feature 08: the daily spending guard pauses the demo


class PausedService(StubService):
    """A service whose day's model cost is over the limit: every message is refused."""

    def send_message(
        self, conversation_id: int, text: str, *, customer_id: int | None = None
    ) -> Iterator[TurnEvent]:
        from agent.spending import DemoPaused

        self.sent.append((conversation_id, text))
        raise DemoPaused(retry_after_seconds=3600)


def test_a_paused_demo_prints_the_paused_message_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from agent.spending import PAUSED_MESSAGE

    service = PausedService([])

    code = _main_with_input(monkeypatch, service, "Hello?\n")

    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert isinstance(code, int)
    assert service.sent == [(CONVERSATION_ID, "Hello?")]
    assert PAUSED_MESSAGE in output
    assert "Traceback" not in output
    assert "DemoPaused" not in output


# Feature 12: the terminal chat is an operator's tool with no sign-in; it acts as the
# --customer it was given, and the service's owner check still applies to every call.


def test_the_chat_sends_and_ends_as_the_customer_it_was_started_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = StubService([ReplyEvent(text="It shipped.", outcome="answered")])
    monkeypatch.setattr(agent.cli, "load_settings", lambda: SimpleNamespace())
    monkeypatch.setattr(agent.cli, "build_service", lambda _settings: service)
    monkeypatch.setattr("sys.stdin", io.StringIO("Where is my order?\nexit\n"))

    code = main(["--customer", "2"])

    assert code == 0
    assert service.started == [2]
    assert service.owners == [("send_message", 2), ("end_conversation", 2)]
