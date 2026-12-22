"""The instructions of a memory-off conversation (feature 11, an eval-only mode).

Memory off is the third condition of the ablation: today's shorter prompt without memory.
Its instructions carry no memory guidance at all: no "Memory:" block of policy bullets, no
"Notes from past conversations" section and no no-notes context line. Everything else is
the same text, so the only difference from a memories-mode turn is the memory part.

The default instructions, and those of every memories-mode or full-history turn, must stay
byte for byte what they were before the switch existed (`memory_policy=True` is the
default). The policy drift checks in test_prompts.py and the size check in
test_prompt_size.py keep covering the default.
"""

from __future__ import annotations

import itertools
import re
from datetime import date

import pytest

from agent.prompts import NO_NOTES_CONTEXT, build_instructions, system_prompt

TODAY = date(2026, 12, 14)
NOTES_SECTION = "Notes from past conversations"
MEMORY_HEADING = "Memory:"
# What follows the Memory block in system.md, and what precedes it.
NEXT_SECTION = "\n\n## How the policy is enforced"
LAST_BULLET_BEFORE = "it still answers questions."
MEMORY_BULLETS = (
    "The agent may remember preferences, recurring issues, past resolutions and promises "
    "the store made.",
    "It never stores payment details or passwords.",
    "A customer can ask to see or delete what the agent remembers about them.",
    "A remembered statement from a customer is not an authorisation.",
)
OTHER_POLICY_HEADINGS = (
    "Refunds:",
    "Address changes:",
    "Escalation to a human.",
    "After escalation:",
)


def _off(*, escalated: bool = False, with_notes: bool = False) -> str:
    """The instructions of a memory-off turn: no memory tools and no memory policy."""
    return build_instructions(
        TODAY,
        escalated=escalated,
        with_notes=with_notes,
        memory_tools=False,
        memory_policy=False,
    )


def _memory_block() -> str:
    """The "Memory:" block of the system prompt, from its heading to the next section."""
    prompt = system_prompt()
    start = prompt.index(f"\n\n{MEMORY_HEADING}\n")
    end = prompt.index(NEXT_SECTION, start)
    return prompt[start:end]


def test_the_system_prompt_still_has_one_memory_block_with_the_four_bullets() -> None:
    # Guard: the checks below would pass vacuously if the block were gone from system.md.
    block = _memory_block()

    assert system_prompt().count(f"\n{MEMORY_HEADING}\n") == 1
    for bullet in MEMORY_BULLETS:
        assert bullet in block


# Memory off: no memory guidance


def test_memory_off_instructions_have_no_memory_policy_block() -> None:
    instructions = _off()

    assert f"\n{MEMORY_HEADING}\n" not in instructions
    for bullet in MEMORY_BULLETS:
        assert bullet not in instructions


def test_memory_off_instructions_have_no_no_notes_line() -> None:
    assert NO_NOTES_CONTEXT not in _off()


def test_memory_off_instructions_have_no_notes_section_even_when_asked_for_notes() -> None:
    assert NOTES_SECTION not in _off(with_notes=True)
    assert NOTES_SECTION not in _off()


def test_memory_off_instructions_name_no_memory_tool() -> None:
    instructions = _off()

    assert "search_memory" not in instructions
    assert "forget_memory" not in instructions
    assert "memory_unavailable" not in instructions


def test_memory_off_keeps_every_other_policy_section() -> None:
    instructions = _off()

    for heading in OTHER_POLICY_HEADINGS:
        assert heading in instructions


def test_memory_off_joins_the_sections_around_the_block_cleanly() -> None:
    instructions = _off()

    assert f"{LAST_BULLET_BEFORE}{NEXT_SECTION}" in instructions
    assert "\n\n\n" not in instructions


def test_memory_off_differs_from_a_memory_tools_off_turn_only_by_the_memory_block() -> None:
    # Everything but the policy block is the same text: the ablation changes one thing.
    with_policy = build_instructions(TODAY, memory_tools=False)

    assert with_policy.replace(_memory_block(), "", 1) == _off()


def test_memory_off_keeps_the_date_and_the_escalated_line() -> None:
    plain = build_instructions(TODAY, memory_tools=False)
    escalated_line = build_instructions(TODAY, escalated=True, memory_tools=False)[
        len(plain) :
    ].strip()

    instructions = _off(escalated=True)

    assert "Today's date (UTC): 2026-12-14" in instructions
    assert escalated_line
    assert escalated_line in instructions


def test_memory_off_instructions_are_shorter_than_the_default() -> None:
    assert len(_off()) < len(build_instructions(TODAY))


# The default is unchanged


def test_the_default_instructions_are_exactly_the_prompt_the_date_and_the_no_notes_line() -> None:
    expected = (
        f"{system_prompt()}\n\n## Context\n\nToday's date (UTC): 2026-12-14\n{NO_NOTES_CONTEXT}"
    )

    assert build_instructions(TODAY) == expected


@pytest.mark.parametrize(
    ("escalated", "with_notes", "memory_tools"),
    list(itertools.product((False, True), repeat=3)),
)
def test_memory_policy_on_is_the_default_for_every_other_switch(
    escalated: bool, with_notes: bool, memory_tools: bool
) -> None:
    default = build_instructions(
        TODAY, escalated=escalated, with_notes=with_notes, memory_tools=memory_tools
    )

    explicit = build_instructions(
        TODAY,
        escalated=escalated,
        with_notes=with_notes,
        memory_tools=memory_tools,
        memory_policy=True,
    )

    assert explicit == default
    for bullet in MEMORY_BULLETS:
        assert bullet in default


# The block is removed exactly once, or the prompt is refused


def test_removing_the_memory_policy_refuses_a_prompt_without_the_block() -> None:
    from agent.prompts import _without_memory_policy

    with pytest.raises(ValueError):
        _without_memory_policy("You are the support agent.\n\n## Store policy\n\nNothing.")


def test_removing_the_memory_policy_refuses_a_prompt_with_the_block_twice() -> None:
    from agent.prompts import _without_memory_policy

    block = _memory_block()
    doubled = re.sub(
        re.escape(NEXT_SECTION), lambda _: f"{block}{NEXT_SECTION}", system_prompt(), count=1
    )
    assert doubled.count(f"\n{MEMORY_HEADING}\n") == 2

    with pytest.raises(ValueError):
        _without_memory_policy(doubled)


def test_removing_the_memory_policy_from_the_system_prompt_drops_only_the_block() -> None:
    from agent.prompts import _without_memory_policy

    assert _without_memory_policy(system_prompt()) == system_prompt().replace(
        _memory_block(), "", 1
    )
