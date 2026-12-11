"""History items: the Responses API input items the loop stores and replays."""

from agent.llm import (
    HistoryItem,
    assistant_item,
    classify_output_items,
    tool_output_item,
    user_item,
)
from tests.agent_fakes import function_call_item, message_item, reasoning_item


def test_user_item_is_a_user_role_message() -> None:
    assert user_item("Where is my order?") == HistoryItem(
        kind="user", item={"role": "user", "content": "Where is my order?"}
    )


def test_assistant_item_is_an_assistant_role_message() -> None:
    assert assistant_item("Sorry, try again.") == HistoryItem(
        kind="assistant", item={"role": "assistant", "content": "Sorry, try again."}
    )


def test_tool_output_item_is_a_function_call_output() -> None:
    assert tool_output_item("call_1", '{"ok": true}') == HistoryItem(
        kind="tool_result",
        item={"type": "function_call_output", "call_id": "call_1", "output": '{"ok": true}'},
    )


def test_output_items_are_classified_by_type_in_order() -> None:
    message = message_item("Checking.")
    call = function_call_item("call_1", "list_orders", "{}")
    reasoning = reasoning_item()
    web_search = {"type": "web_search_call", "id": "ws_1", "status": "completed"}

    classified = classify_output_items([reasoning, message, call, web_search])

    assert classified == [
        HistoryItem(kind="reasoning", item=reasoning),
        HistoryItem(kind="assistant", item=message),
        HistoryItem(kind="tool_call", item=call),
        HistoryItem(kind="other", item=web_search),
    ]
