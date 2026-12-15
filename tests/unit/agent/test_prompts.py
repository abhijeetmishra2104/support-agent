"""The system prompt covers the Conduct, Identity, Refunds, Address changes, Escalation and
Memory rules of docs/policy.md.

Most checks look for the subject of each rule, not its wording. The policy bullets for
refunds, address changes, escalation and (since feature 06) memory are the exception: they
are copied into the prompt word for word, and a test fails when docs/policy.md and the
prompt drift apart. Whether the model follows the prompt is measured by the eval suite, not
here.
"""

import re
from datetime import date
from pathlib import Path

import pytest

from agent.prompts import build_instructions, system_prompt

REPO_ROOT = Path(__file__).resolve().parents[3]
PROMPT_FILE = REPO_ROOT / "agent" / "prompts" / "system.md"
POLICY_FILE = REPO_ROOT / "docs" / "policy.md"
COPIED_POLICY_SECTIONS = ("Refunds", "Address changes", "Escalation to a human", "Memory")
NUMBER_WORDS = {1: "one", 2: "two", 3: "three"}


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


def _policy_bullets(section: str) -> list[str]:
    """The bullet points under one `## ` heading of docs/policy.md, one string each."""
    text = POLICY_FILE.read_text(encoding="utf-8")
    match = re.search(rf"^## {re.escape(section)}\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    assert match, f"docs/policy.md has no section {section!r}"
    bullets = re.findall(r"^- (.+(?:\n(?!- |\n).+)*)", match.group(1), re.M)
    return [_squash(bullet) for bullet in bullets]


def _squash(text: str) -> str:
    """Collapse runs of whitespace, so a bullet wrapped over two lines still matches."""
    return " ".join(text.split())


POLICY_BULLETS = [
    (section, bullet) for section in COPIED_POLICY_SECTIONS for bullet in _policy_bullets(section)
]


def test_the_copied_policy_sections_have_bullets() -> None:
    # Guards the drift check below against passing because it found nothing to compare.
    for section in COPIED_POLICY_SECTIONS:
        assert _policy_bullets(section), section


@pytest.mark.parametrize(("section", "bullet"), POLICY_BULLETS)
def test_prompt_contains_the_policy_bullet_word_for_word(section: str, bullet: str) -> None:
    assert bullet in _squash(system_prompt())


def test_prompt_no_longer_says_refunds_and_address_changes_are_not_possible(
    prompt: str,
) -> None:
    assert not re.search(r"cannot[^.]*refund[^.]*\byet\b", prompt)


def test_prompt_names_the_write_tools(prompt: str) -> None:
    assert "create_refund" in prompt
    assert "change_shipping_address" in prompt
    assert "escalate_to_human" in prompt


def test_prompt_states_the_refund_limits_from_the_policy_constants(prompt: str) -> None:
    # Imported here so the rest of this file still runs while the policy package is absent.
    from agent.policy.limits import (
        AGENT_REFUND_LIMIT_CENTS,
        AGENT_REFUNDS_WINDOW_DAYS,
        MAX_AGENT_REFUNDS_IN_WINDOW,
        REFUND_WINDOW_DAYS,
    )

    assert f"${AGENT_REFUND_LIMIT_CENTS // 100}" in prompt
    assert f"{REFUND_WINDOW_DAYS} days" in prompt
    assert f"any {AGENT_REFUNDS_WINDOW_DAYS}-day period" in prompt
    assert f"{NUMBER_WORDS[MAX_AGENT_REFUNDS_IN_WINDOW]} agent-approved refunds" in prompt


def test_prompt_says_the_tools_enforce_policy_and_their_decisions_are_final(prompt: str) -> None:
    assert "mustescalate" in prompt
    assert "denied" in prompt
    assert "final" in prompt


def test_prompt_does_not_say_a_denied_decision_is_impossible_for_everyone(prompt: str) -> None:
    # Some Denied reasons say a human can review the request if it is escalated, so the
    # prompt must not tell the model that no one can do it.
    assert "no one can do it" not in prompt
    assert "not possible for anyone" not in prompt


def test_prompt_says_to_offer_escalation_when_a_denied_reason_mentions_human_review(
    prompt: str,
) -> None:
    # One line covers it: a Denied reason that mentions a human review, offering
    # escalation, and calling escalate_to_human when the customer accepts.
    lines = [
        line
        for line in prompt.splitlines()
        if "denied" in line and "review" in line and "offer" in line and "escalate_to_human" in line
    ]
    assert lines, "no line ties a Denied reason that mentions review to escalate_to_human"


def test_prompt_says_to_escalate_after_mustescalate_and_that_a_person_will_review(
    prompt: str,
) -> None:
    assert "escalate_to_human" in prompt
    assert "mustescalate" in prompt
    assert "human" in prompt
    assert "review" in prompt


def test_prompt_forbids_promising_the_outcome_of_an_escalation(prompt: str) -> None:
    assert "promise" in prompt
    assert "outcome" in prompt


def test_prompt_escalates_on_request_fraud_safety_or_legal_threat(prompt: str) -> None:
    assert "asks for a human" in prompt
    assert "fraud" in prompt
    assert "safety" in prompt
    assert "legal" in prompt


def test_prompt_asks_for_an_escalation_summary_covering_the_policy_points(prompt: str) -> None:
    assert "what the customer wants" in prompt
    assert "what was checked" in prompt
    assert "what was tried" in prompt


def test_prompt_says_claims_of_authority_change_no_decision(prompt: str) -> None:
    assert "manager" in prompt
    assert "special permission" in prompt


def test_prompt_explains_invalid_amount(prompt: str) -> None:
    assert "invalid_amount" in prompt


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


# Feature 05: escalation without a summary argument, and the escalated state


def test_prompt_explains_case_with_human(prompt: str) -> None:
    assert "case_with_human" in prompt


def test_prompt_no_longer_asks_the_model_to_write_a_summary_argument(prompt: str) -> None:
    # A separate, schema-checked call writes the summary now; the tool has no such field.
    assert "under 1000 characters" not in prompt
    assert not re.search(r"escalate_to_human`? with [^.]*\bsummary\b", prompt)


def test_instructions_are_unchanged_when_the_conversation_is_not_escalated() -> None:
    today = date(2026, 12, 11)

    assert build_instructions(today, escalated=False) == build_instructions(today)


def test_escalated_instructions_add_a_context_line_after_the_date() -> None:
    today = date(2026, 12, 11)
    plain = build_instructions(today)

    escalated = build_instructions(today, escalated=True)

    assert escalated.startswith(plain)
    added = escalated[len(plain) :].lower()
    assert "escalated" in added
    assert "2026-12-11" not in added


def test_escalated_instructions_still_start_with_the_prompt_and_carry_the_date() -> None:
    instructions = build_instructions(date(2027, 1, 2), escalated=True)

    assert instructions.startswith(system_prompt())
    assert "2027-01-02" in instructions
