"""The follow-up instruction of the extra call (feature 14, AC8).

It is fixed text kept in agent/prompts/, added to the end of the system instructions of the
one extra request (never sent as an input item, so nothing a customer types can pass for
it). It asks for no particular tool and holds no customer, order or memory text, so nothing
a customer types or a tool returns can become part of it. It goes into a request that must
still fit the local model's 4,096-token context, so it is kept short.
"""

from pathlib import Path

from agent.prompts import follow_through_prompt
from agent.tools import TOOLS

REPO_ROOT = Path(__file__).resolve().parents[3]
PROMPT_FILE = REPO_ROOT / "agent" / "prompts" / "follow_through.md"
MAX_CHARACTERS = 600


def test_instruction_is_read_from_its_markdown_file() -> None:
    assert follow_through_prompt() == PROMPT_FILE.read_text(encoding="utf-8").strip()


def test_instruction_is_not_empty() -> None:
    assert follow_through_prompt().strip()


def test_instruction_has_no_placeholder_to_fill() -> None:
    text = follow_through_prompt()

    assert "{" not in text
    assert "}" not in text


def test_instruction_is_short_enough_for_the_local_context() -> None:
    assert len(follow_through_prompt()) < MAX_CHARACTERS


def test_instruction_names_no_particular_tool() -> None:
    text = follow_through_prompt()

    assert [tool.name for tool in TOOLS if tool.name in text] == []


def test_instruction_holds_no_order_number_or_amount() -> None:
    text = follow_through_prompt()

    assert not any(character.isdigit() for character in text)
    assert "$" not in text


def test_instruction_asks_to_act_with_a_tool_or_answer_the_customer() -> None:
    text = follow_through_prompt().lower()

    assert "tool" in text
    assert "customer" in text


def test_instruction_acts_only_on_what_the_customer_asked_for_within_policy() -> None:
    # An announcement can come from a misread request; the follow-up must not turn it into
    # an action the customer never asked for or the policy forbids.
    text = follow_through_prompt().lower()

    assert "asked for" in text
    assert "policy" in text


def test_instruction_makes_no_bracketed_claim_about_where_it_comes_from() -> None:
    # It is part of the system instructions now, so it needs no marker, and a bracketed
    # "[Automatic check ...]" header is exactly what a customer could copy into a message.
    text = follow_through_prompt()

    assert "[" not in text
    assert "]" not in text
    assert "not from the customer" not in text.lower()


def test_instruction_tells_the_model_not_to_mention_the_check() -> None:
    assert "do not mention this check" in follow_through_prompt().lower()


def test_instruction_is_the_same_cached_text_on_every_call() -> None:
    assert follow_through_prompt() is follow_through_prompt()


def test_instruction_says_the_held_back_reply_was_never_sent() -> None:
    # The held-back draft sits in the input as an assistant message, so without this the
    # model writes a continuation of it; the customer only ever sees the new answer.
    text = follow_through_prompt().lower()

    assert "has not seen" in text
    assert "complete reply" in text
