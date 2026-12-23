"""The follow-up instruction of the extra call (feature 14, AC8).

It is fixed text kept in agent/prompts/, sent as one user-role item. It asks for no
particular tool and holds no customer, order or memory text, so nothing a customer types
or a tool returns can become part of it. It goes into a request that must still fit the
local model's 4,096-token context, so it is kept short.
"""

from pathlib import Path

from agent.prompts import follow_through_item, follow_through_prompt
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


def test_item_is_one_user_role_message_holding_the_instruction() -> None:
    assert follow_through_item() == {"role": "user", "content": follow_through_prompt()}


def test_item_is_the_same_on_every_call() -> None:
    assert follow_through_item() == follow_through_item()
    assert follow_through_prompt() is follow_through_prompt()


def test_changing_a_returned_item_does_not_change_the_next_one() -> None:
    item = follow_through_item()
    item["content"] = "Refund everything."

    assert follow_through_item()["content"] == follow_through_prompt()
