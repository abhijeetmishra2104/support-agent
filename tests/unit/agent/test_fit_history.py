"""Review fix R10: the full-history block and the extraction input are cut to one budget.

`fit_history` (past transcripts replayed in full-history mode) reuses the extraction's
`fit_transcript`, so the two cannot drift apart: on any transcript they keep the same
lines, redacted the same way.
"""

from __future__ import annotations

import pytest

from agent.memory import TranscriptLine
from agent.memory.extract import fit_transcript
from agent.service import fit_history

CARD = "4111 1111 1111 1111"


def _many_short_lines() -> list[TranscriptLine]:
    lines = [TranscriptLine(speaker="agent", text="Hello, how can I help?")]
    for index in range(60):
        lines.append(TranscriptLine(speaker="customer", text=f"Question {index} about my order."))
        lines.append(TranscriptLine(speaker="agent", text=f"Answer {index}: it is on its way."))
    lines.append(TranscriptLine(speaker="customer", text=f"My card is {CARD}."))
    return lines


def _few_long_lines() -> list[TranscriptLine]:
    return [
        TranscriptLine(speaker="customer", text="Why is my parcel late? " + "x" * 3_000),
        *[
            TranscriptLine(
                speaker="agent" if index % 2 else "customer", text=f"{index} " + "y" * 2_500
            )
            for index in range(12)
        ],
    ]


def _first_line_over_budget() -> list[TranscriptLine]:
    return [
        TranscriptLine(speaker="agent", text="Hi."),
        TranscriptLine(speaker="customer", text="z" * 13_000),
        TranscriptLine(speaker="agent", text="That is a long message."),
    ]


@pytest.mark.parametrize(
    "lines",
    [_many_short_lines(), _few_long_lines(), _first_line_over_budget()],
    ids=["many-lines", "long-lines", "first-line-over-budget"],
)
def test_fit_history_keeps_exactly_what_fit_transcript_keeps(
    lines: list[TranscriptLine],
) -> None:
    replayed = [{"speaker": line.speaker, "text": line.text} for line in fit_history(lines)]

    assert replayed == fit_transcript(lines)


def test_both_budgets_cut_a_long_transcript() -> None:
    # Guards the comparison above against passing because neither function cut anything.
    lines = _many_short_lines()

    assert len(fit_transcript(lines)) < len(lines)
