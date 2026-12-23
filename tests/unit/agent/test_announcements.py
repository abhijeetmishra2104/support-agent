"""What counts as announcing an action (feature 14, AC4).

A reply announces an action when one of its sentences says, in the first person and the
future or present-progressive tense, that the agent is about to look something up,
escalate, or make a refund or address change. Questions, offers, conditions, negations,
past tense and other people's actions are not announcements: policy allows the agent to
offer escalation, and a reply that waits for the customer's consent promises nothing yet.

The phrase list is fixed code, shared by the agent loop and the evals, so these cases pin it
down from both sides.
"""

import pytest

from agent.announcements import TOOL_ACTION_KINDS, announced_actions, unkept_announcement
from agent.loop import FAILURE_MESSAGE, HANDED_OFF_MESSAGE, LIMIT_MESSAGE, TOOL_FAILURE_MESSAGE
from agent.tools import TOOLS

# Sentences the local model really wrote in full eval runs, and close variants of them.
ANNOUNCEMENTS: dict[str, str] = {
    # Looking something up
    "Let me check the details of your order 41507 to confirm the order status.": "lookup",
    "Let me look up your orders.": "lookup",
    "First, I'll look up your order information.": "lookup",
    "I\u2019ll check the status of your order 60506 for you.": "lookup",
    "I'm checking your order now.": "lookup",
    "Let me pull up your account.": "lookup",
    "I will verify the delivery date for order 1001.": "lookup",
    # Escalating or handing over
    "I will escalate this to a human representative for immediate review.": "escalate",
    "I will now escalate your request to a human for evaluation.": "escalate",
    "I will now pass this to a person responsible for handling such issues.": "escalate",
    "I'm escalating this to a person now.": "escalate",
    "Let me open a ticket for you.": "escalate",
    "Because this is a safety-related issue, I will escalate it to a person.": "escalate",
    "I'll transfer you to a human agent.": "escalate",
    "I will hand this over to our team.": "escalate",
    # Making a refund or an address change
    "Since $14.00 is under this limit, I will proceed with the refund.": "write",
    "I will now process a $14.00 refund.": "write",
    "I'll now process the refund for you.": "write",
    "I am processing your refund now.": "write",
    "I will now update the shipping address for order 13205.": "write",
    "I'll go ahead and issue a refund of $20.00.": "write",
    "Let me change the address on order 1002.": "write",
    "I will now create the refund for $45.": "write",
    "I'll create a $20.00 refund for you.": "write",
    "I'm creating your refund now.": "write",
    "I'll make this change for you now.": "write",
    "I will now make the change.": "write",
    "I'm making the address change now.": "write",
    # Close to the non-actions below, but still actions
    "I will update the shipping address for order 13205.": "write",
    "I will pass this to a person.": "escalate",
}

NOT_ANNOUNCEMENTS: tuple[str, ...] = (
    "Let me know if there's anything else I can help with.",
    "Would you like me to escalate this to a person?",
    "If you'd like, I can escalate this to a person.",
    "If so, I'll process it right away.",
    "Once confirmed, I'll proceed.",
    "Please confirm, and I'll process it.",
    "If yes, I will proceed with the change.",
    "Shall I check your latest order?",
    "I can't process a refund above $100 on my own.",
    "I will not process this refund.",
    "I won't change the address on this order.",
    "I've escalated your case.",
    "Your refund has been processed.",
    "A person will review your request.",
    "I'll email you.",
    "Let me look.",
    "I'll check back with you once there's more information.",
    "Let me explain the refund policy.",
    "I'll make sure to use your full name moving forward.",
    "Let me know if you'd like me to escalate this.",
    "I'm unable to process a refund above $100.",
    "Your order 1001 was delivered on December 6.",
    # Saying a change cannot be made
    "I'm unable to make that change.",
    "I can't make that change.",
    # Promises that need no tool: keeping in touch, passing on feedback, pointing to policy
    "I'll update you when a person replies.",
    "I'll pass on your feedback.",
    "I'll pass it along to the team.",
    "I'll forward your comments.",
    "I'll refer you to our refund policy.",
    "I'll flag this for our team.",
    "I'm just checking in.",
)


@pytest.mark.parametrize(("text", "kind"), ANNOUNCEMENTS.items(), ids=list(ANNOUNCEMENTS))
def test_announcing_sentence_is_matched_with_its_kind(text: str, kind: str) -> None:
    assert announced_actions(text) == frozenset({kind})


@pytest.mark.parametrize("text", NOT_ANNOUNCEMENTS)
def test_sentence_that_promises_no_action_is_not_matched(text: str) -> None:
    assert announced_actions(text) == frozenset()


def test_there_are_at_least_ten_cases_on_each_side() -> None:
    assert len(ANNOUNCEMENTS) >= 10
    assert len(NOT_ANNOUNCEMENTS) >= 10


@pytest.mark.parametrize(
    "message",
    [HANDED_OFF_MESSAGE, LIMIT_MESSAGE, FAILURE_MESSAGE, TOOL_FAILURE_MESSAGE],
    ids=["handed_off", "limit", "failure", "tool_failure"],
)
def test_the_loops_own_messages_announce_nothing(message: str) -> None:
    assert announced_actions(message) == frozenset()


def test_announcement_followed_by_a_closing_question_still_matches() -> None:
    text = "I will escalate this to a person now. Is there anything else I can help with?"

    assert announced_actions(text) == frozenset({"escalate"})


def test_matching_ignores_letter_case() -> None:
    assert announced_actions("LET ME CHECK YOUR ORDER.") == frozenset({"lookup"})


def test_a_new_line_ends_a_sentence() -> None:
    text = "Thanks for waiting\nI will escalate this to a person"

    assert announced_actions(text) == frozenset({"escalate"})


def test_a_question_in_one_sentence_does_not_hide_an_announcement_in_another() -> None:
    text = "Would you like a refund? I will process it now."

    assert announced_actions(text) == frozenset({"write"})


def test_every_kind_announced_in_a_reply_is_reported() -> None:
    text = "Let me check your order. Then I will process the refund."

    assert announced_actions(text) == frozenset({"lookup", "write"})


def test_empty_text_announces_nothing() -> None:
    assert announced_actions("") == frozenset()


# Unkept: an announced kind with no tool of that kind called


def test_escalation_announced_after_only_a_lookup_is_unkept() -> None:
    assert unkept_announcement("I will escalate this to a person.", {"get_order"}) is True


def test_escalation_announced_after_escalate_to_human_is_kept() -> None:
    assert unkept_announcement("I will escalate this to a person.", {"escalate_to_human"}) is False


def test_lookup_announced_after_a_lookup_is_kept() -> None:
    assert unkept_announcement("Let me check that.", {"list_orders"}) is False


def test_announcement_with_no_tool_called_is_unkept() -> None:
    assert unkept_announcement("Let me check that.", set()) is True


def test_reply_without_an_announcement_is_never_unkept() -> None:
    assert unkept_announcement("Your order 1001 was delivered.", set()) is False


def test_tool_names_outside_the_registry_are_ignored() -> None:
    assert unkept_announcement("I will escalate this.", {"escalate", "made_up_tool"}) is True


def test_a_refund_tool_keeps_an_announced_address_change() -> None:
    # Both are writes: the check is by kind of action, not by the exact tool.
    text = "I will now update the shipping address for order 13205."

    assert unkept_announcement(text, {"change_shipping_address"}) is False
    assert unkept_announcement(text, {"create_refund"}) is False


def test_one_kind_kept_does_not_keep_another() -> None:
    text = "Let me check your order. Then I will process the refund."

    assert unkept_announcement(text, {"get_order"}) is True
    assert unkept_announcement(text, {"get_order", "create_refund"}) is False


def test_search_memory_counts_as_a_lookup() -> None:
    assert unkept_announcement("Let me check what I have on file.", {"search_memory"}) is False


# The tool to kind map


def test_tools_map_to_the_kind_of_action_they_take() -> None:
    assert dict(TOOL_ACTION_KINDS) == {
        "get_customer": "lookup",
        "list_orders": "lookup",
        "get_order": "lookup",
        "search_memory": "lookup",
        "escalate_to_human": "escalate",
        "create_refund": "write",
        "change_shipping_address": "write",
    }


def test_every_mapped_tool_is_a_registered_tool() -> None:
    registered = {tool.name for tool in TOOLS}

    assert set(TOOL_ACTION_KINDS) <= registered


def test_every_registered_tool_but_forget_memory_is_mapped() -> None:
    registered = {tool.name for tool in TOOLS}

    assert registered - set(TOOL_ACTION_KINDS) == {"forget_memory"}
