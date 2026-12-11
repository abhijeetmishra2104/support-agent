"""Stored history must fit in jsonb, which cannot hold the NUL character."""

from agent.conversations import replace_nul

REPLACEMENT = "�"


def test_nul_in_a_string_is_replaced() -> None:
    assert replace_nul("Order\x00 shipped\x00") == f"Order{REPLACEMENT} shipped{REPLACEMENT}"


def test_nul_is_replaced_inside_nested_lists_and_dicts() -> None:
    item = {"type": "message", "content": [{"type": "output_text", "text": "a\x00b"}]}

    assert replace_nul(item) == {
        "type": "message",
        "content": [{"type": "output_text", "text": f"a{REPLACEMENT}b"}],
    }


def test_values_without_nul_are_unchanged() -> None:
    item = {"ok": True, "count": 3, "none": None, "ratio": 1.5, "text": "plain", "list": [1, "x"]}

    assert replace_nul(item) == item


def test_the_original_item_is_not_modified() -> None:
    item = {"text": "a\x00b"}

    replace_nul(item)

    assert item == {"text": "a\x00b"}
