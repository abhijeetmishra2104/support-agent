"""A non-streamed turn runs to its end before the response is built.

The turn's events come from a generator whose last steps can still write to the database
after the reply (the memory cutoff after a forget). `collect_turn` must run it to the end,
so that work is done, and any failure in it reaches the caller as an error, before the
response goes out; it must never be left to garbage collection, where an error is lost.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from agent.api import collect_turn
from agent.loop import ReplyEvent, TurnEvent

REPLY = ReplyEvent(text="Done.", outcome="answered")


def test_collect_turn_finishes_the_turn_before_returning() -> None:
    finished: list[bool] = []

    def events() -> Iterator[TurnEvent]:
        try:
            yield REPLY
        finally:
            finished.append(True)

    turn = events()  # held here, so only collect_turn can finish it

    body = collect_turn(turn)

    assert body.reply == "Done."
    assert finished == [True]


def test_collect_turn_runs_the_steps_after_the_reply() -> None:
    after: list[bool] = []

    def events() -> Iterator[TurnEvent]:
        yield REPLY
        after.append(True)

    turn = events()

    collect_turn(turn)

    assert after == [True]


def test_a_failure_after_the_reply_is_raised_not_swallowed() -> None:
    def events() -> Iterator[TurnEvent]:
        try:
            yield REPLY
        finally:
            raise RuntimeError("the cutoff could not be written")

    turn = events()

    with pytest.raises(RuntimeError):
        collect_turn(turn)
