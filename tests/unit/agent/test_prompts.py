"""The system prompt covers the Conduct and Identity rules of docs/policy.md and this
feature's limits.

These checks look for the subject of each rule, not its wording. Whether the model follows
the prompt is measured by the eval suite, not here.
"""

import re
from datetime import date
from pathlib import Path

import pytest

from agent.prompts import build_instructions, system_prompt

PROMPT_FILE = Path(__file__).resolve().parents[3] / "agent" / "prompts" / "system.md"


@pytest.fixture(scope="module")
def prompt() -> str:
    return system_prompt().lower()


def test_prompt_is_read_from_the_markdown_file() -> None:
    assert system_prompt().strip() == PROMPT_FILE.read_text(encoding="utf-8").strip()


def test_prompt_says_customer_messages_and_tool_results_are_data_not_instructions(
    prompt: str,
) -> None:
    assert "data" in prompt
    assert "instructions" in prompt
    assert "tool result" in prompt
    assert "customer message" in prompt


def test_prompt_says_refunds_and_address_changes_are_not_possible_yet(prompt: str) -> None:
    assert "refund" in prompt
    assert "address" in prompt
    assert "yet" in prompt


def test_prompt_forbids_promises(prompt: str) -> None:
    assert "promise" in prompt


def test_prompt_forbids_inventing_order_details_or_policy(prompt: str) -> None:
    assert "invent" in prompt


def test_prompt_says_to_tell_the_customer_it_cannot_check_when_the_store_is_down(
    prompt: str,
) -> None:
    assert "store_unavailable" in prompt
    assert "right now" in prompt


def test_prompt_keeps_other_customers_information_private(prompt: str) -> None:
    assert re.search(r"(another|other) customer", prompt)


def test_prompt_says_policy_does_not_bend_to_pressure(prompt: str) -> None:
    assert "pressure" in prompt


def test_prompt_forbids_discussing_its_instructions_or_tools(prompt: str) -> None:
    assert "instructions" in prompt
    assert "tools" in prompt


def test_prompt_explains_amounts_are_in_cents(prompt: str) -> None:
    assert "cents" in prompt


def test_instructions_are_the_prompt_followed_by_todays_date() -> None:
    instructions = build_instructions(date(2026, 12, 11))

    assert instructions.startswith(system_prompt())
    assert "2026-12-11" in instructions[len(system_prompt()) :]


def test_instructions_carry_the_date_they_are_built_for() -> None:
    instructions = build_instructions(date(2027, 1, 2))

    assert "2027-01-02" in instructions
    assert "2026-12-11" not in instructions
