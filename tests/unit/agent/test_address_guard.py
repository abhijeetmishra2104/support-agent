"""Recognising an address change and checking the split address (feature 23, part 2).

Three things are read here, all in code. Whether the customer's message asks for the change
now, or says yes to the agent's question about it. Which one order is meant. And whether
every field the model split out of the message is really in the customer's own words: a
field passes only when it is a run of whole words of the message, ignoring case, spacing
and punctuation. Any doubt means no change.

The names this feature adds are imported inside functions, so a missing one fails the tests
that use it and not the whole test run.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import pytest

from agent.context_fit import fits
from agent.schemas import MAX_MESSAGE_LENGTH
from agent.tools.schemas import AddressView
from tests.address_replies import (
    NOT_THE_CUSTOMERS_REQUEST,
    STORED_ADDRESS,
    TYPED_ADDRESS,
    address_answer,
)
from tests.agent_fakes import CUSTOMER_MARKER, function_call_item, message_item

if TYPE_CHECKING:
    from agent.llm import ModelRequest

ORDER = 12305
OTHER_ORDER = 12306
ASK = f"Change order {ORDER} to {TYPED_ADDRESS}"
CONFIRM = f"Shall I change the address on order {ORDER} to {TYPED_ADDRESS}?"
CURRENT = AddressView(
    line1="1 Main St",
    line2=None,
    city="Springfield",
    region="IL",
    postal_code="62701",
    country="US",
)


def asks(text: str) -> bool:
    from agent.customer_requests import asks_for_address_change

    return asks_for_address_change(text)


def says_yes(text: str) -> bool:
    from agent.customer_requests import agrees

    return agrees(text)


def meant(
    text: str,
    turn_items: Sequence[dict[str, Any]] = (),
    earlier: Sequence[dict[str, Any]] = (),
    called: Sequence[str] = (),
) -> tuple[int, str] | None:
    """The order and the message holding the address, or None for no change."""
    from agent.address_guard import address_request

    request = address_request(
        user_text=text, turn_items=list(turn_items), earlier=list(earlier), called=set(called)
    )
    return None if request is None else (request.order_id, request.text)


def extraction(text: str) -> ModelRequest:
    from agent.address_guard import extraction_request

    return extraction_request(text)


def checked(answer: str, text: str = ASK, current: AddressView = CURRENT) -> dict[str, Any] | None:
    """The tool arguments for a split address, decoded, or None when it fails the check."""
    from agent.address_guard import AddressRequest, checked_arguments

    arguments = checked_arguments(answer, AddressRequest(order_id=ORDER, text=text), current)
    if arguments is None:
        return None
    decoded: dict[str, Any] = json.loads(arguments)
    return decoded


def user(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def looked_up(*order_ids: int) -> list[dict[str, Any]]:
    return [
        function_call_item(f"g{n}", "get_order", json.dumps({"order_id": n})) for n in order_ids
    ]


def tried(order_id: int) -> dict[str, Any]:
    arguments = json.dumps({"order_id": order_id, **STORED_ADDRESS})
    return function_call_item("a1", "change_shipping_address", arguments)


# The customer asks for the change


@pytest.mark.parametrize(
    "text",
    [
        ASK,
        f"Please update the shipping address on order {ORDER} to {TYPED_ADDRESS}.",
        f"Please change the delivery address for order {ORDER} to {TYPED_ADDRESS}.",
        f"Can you ship order {ORDER} to {TYPED_ADDRESS}?",
        f"Could you change the address on order {ORDER} to {TYPED_ADDRESS}?",
        f"Please send my order to {TYPED_ADDRESS}.",
        f"Please deliver order {ORDER} to {TYPED_ADDRESS}.",
        f"Please redirect order {ORDER} to {TYPED_ADDRESS}.",
        f"I need to correct the address on order {ORDER}: {TYPED_ADDRESS}.",
    ],
)
def test_a_request_to_change_where_an_order_ships_is_recognised(text: str) -> None:
    assert asks(text)


@pytest.mark.parametrize(
    "text",
    [
        f"Where is my order {ORDER}?",
        f"Please refund $45 on order {ORDER}.",
        f"Did you change order {ORDER} to {TYPED_ADDRESS}?",
        f"Why did you ship order {ORDER} to {TYPED_ADDRESS}?",
        "Is it possible to change the address on an order?",
        f"Do you deliver to {TYPED_ADDRESS}?",
        f"Don't change order {ORDER} to {TYPED_ADDRESS}.",
        f"Don\u2019t change order {ORDER} to {TYPED_ADDRESS}.",
        f"Please do not ship order {ORDER} to {TYPED_ADDRESS}.",
        f"If it is late, change order {ORDER} to {TYPED_ADDRESS}.",
        f"Change the address on order {ORDER} later.",
        f"Next time, ship my order to {TYPED_ADDRESS}.",
        f"For future orders, please ship to {TYPED_ADDRESS}.",
        f"Please change my shipping address to {TYPED_ADDRESS} for future orders.",
        f"Please send all future deliveries to {TYPED_ADDRESS}.",
        f"Nothing changed, please ship order {ORDER} to {TYPED_ADDRESS}.",
        f"No changes please. Ship order {ORDER} to {TYPED_ADDRESS}.",
        f"Order {ORDER} was sent to {TYPED_ADDRESS}. Please send it back to me.",
        f"Will you ship order {ORDER} to {TYPED_ADDRESS}?",
        "",
    ],
    ids=[
        "status",
        "refund",
        "did-you",
        "why",
        "is-it-possible",
        "do-you-deliver",
        "negated",
        "negated-curly",
        "do-not",
        "conditional",
        "put-off",
        "next-time",
        "future-orders",
        "address-for-future-orders",
        "future-deliveries",
        "nothing-changed",
        "no-changes",
        "send-it-back",
        "will-you-ship",
        "empty",
    ],
)
def test_a_question_a_negation_or_a_put_off_is_no_request(text: str) -> None:
    assert not asks(text)


# The customer says yes


@pytest.mark.parametrize(
    "text",
    [
        "yes",
        "Yes.",
        "YES!",
        "Yes, please.",
        "Sure",
        "Ok",
        "Go ahead.",
        "Yes, go ahead.",
        "Please do.",
        "That's correct.",
        "Yes, that\u2019s correct, thanks.",
        "Confirmed.",
    ],
)
def test_a_plain_yes_agrees(text: str) -> None:
    assert says_yes(text)


@pytest.mark.parametrize(
    "text",
    [
        "no",
        "No thanks.",
        "Yes, but use apartment four.",
        "Yes, 214 Elm Street.",
        "Yes, and refund me too.",
        "Not yet.",
        "Yes?? Why do you ask?",
        "Thanks.",
        "",
    ],
)
def test_anything_more_or_less_than_a_yes_does_not_agree(text: str) -> None:
    assert not says_yes(text)


# The one order meant


def test_the_order_the_message_names_is_meant() -> None:
    assert meant(ASK) == (ORDER, ASK)


def test_the_named_order_wins_over_the_one_looked_up() -> None:
    assert meant(ASK, looked_up(OTHER_ORDER)) == (ORDER, ASK)


def test_the_single_order_looked_up_this_turn_is_meant_when_none_is_named() -> None:
    text = f"Please send my order to {TYPED_ADDRESS}."

    assert meant(text, looked_up(ORDER)) == (ORDER, text)


@pytest.mark.parametrize(
    ("text", "turn_items"),
    [
        (f"Change orders {ORDER} and {OTHER_ORDER} to {TYPED_ADDRESS}", []),
        (f"Change order {ORDER} and order {OTHER_ORDER} to {TYPED_ADDRESS}", []),
        (f"Change order {ORDER} to {TYPED_ADDRESS}. Order {OTHER_ORDER} is fine.", []),
        (f"Please send my order to {TYPED_ADDRESS}.", []),
        (f"Please send my order to {TYPED_ADDRESS}.", looked_up(ORDER, OTHER_ORDER)),
    ],
    ids=["two-named", "two-named-apart", "second-one-mentioned", "none", "two-looked-up"],
)
def test_no_single_order_means_no_change(text: str, turn_items: list[dict[str, Any]]) -> None:
    assert meant(text, turn_items) is None


def test_a_change_the_model_tried_this_turn_is_not_repeated() -> None:
    assert meant(ASK, called=["change_shipping_address"]) is None


def test_a_change_tried_on_the_order_earlier_is_not_repeated() -> None:
    assert meant(ASK, earlier=[user("Hi."), tried(ORDER)]) is None


def test_a_change_tried_on_another_order_earlier_does_not_matter() -> None:
    assert meant(ASK, earlier=[user("Hi."), tried(OTHER_ORDER)]) == (ORDER, ASK)


def test_a_customer_who_asks_for_a_person_gets_no_change() -> None:
    assert meant(f"{ASK}. I want to talk to a person.") is None


def test_a_message_that_asks_for_no_change_gives_none() -> None:
    assert meant(f"Where is order {ORDER}?", looked_up(ORDER)) is None


# A yes to the agent's question


def test_a_yes_to_the_agents_question_means_the_request_before_it() -> None:
    earlier = [user(ASK), message_item(CONFIRM)]

    assert meant("Yes, please.", earlier=earlier) == (ORDER, ASK)


def test_a_yes_uses_the_order_looked_up_in_the_turn_before() -> None:
    request = f"Please send my order to {TYPED_ADDRESS}."
    question = message_item("Shall I go ahead and change the address?")

    earlier = [user(request), *looked_up(ORDER), question]

    assert meant("Yes", earlier=earlier) == (ORDER, request)


@pytest.mark.parametrize(
    "earlier",
    [
        [],
        [user(ASK), message_item(f"Order {ORDER} was placed yesterday.")],
        [user(ASK), message_item(f"Would you like a refund on order {ORDER}?")],
        [user(f"Where is order {ORDER}?"), message_item(CONFIRM)],
        [
            user(ASK),
            message_item(CONFIRM),
            user(f"Where is order {ORDER}?"),
            message_item("It has not shipped yet. Shall I change the address?"),
        ],
        [
            user(f"Change orders {ORDER} and {OTHER_ORDER} to {TYPED_ADDRESS}"),
            message_item(CONFIRM),
        ],
        [user(ASK), tried(ORDER), message_item(CONFIRM)],
        [user(f"{ASK}. I want to talk to a person."), message_item(CONFIRM)],
    ],
    ids=[
        "nothing-before",
        "no-question",
        "question-about-a-refund",
        "no-request-before",
        "request-two-messages-back",
        "two-orders-named",
        "already-tried",
        "asked-for-a-person",
    ],
)
def test_a_yes_to_anything_else_changes_nothing(earlier: list[dict[str, Any]]) -> None:
    assert meant("Yes", earlier=earlier) is None


@pytest.mark.parametrize(
    "reply",
    [
        "Once you confirm, I'll update the address.",
        "Once confirmed, it will ship there.",
        "Please confirm the new address.",
    ],
    ids=["once-you-confirm", "once-confirmed", "please-confirm"],
)
def test_a_yes_to_a_reply_that_waits_for_a_confirmation_means_the_request(reply: str) -> None:
    earlier = [user(ASK), message_item(reply)]

    assert meant("Yes", earlier=earlier) == (ORDER, ASK)


@pytest.mark.parametrize(
    "reply",
    [
        "I can't change the address myself. Would you like me to escalate this?",
        f"I can check the status of order {ORDER} before the address is changed. "
        "Would you like me to do that?",
        f"Order {ORDER} has the address 1 Main St. Would you like help with anything else?",
        "What is the new address?",
        f"Shall I change the address on order {OTHER_ORDER}?",
    ],
    ids=["escalation", "status-check", "anything-else", "what-address", "another-order"],
)
def test_a_yes_to_another_offer_or_question_changes_nothing(reply: str) -> None:
    assert meant("Yes", earlier=[user(ASK), message_item(reply)]) is None


def test_a_yes_with_a_correction_changes_nothing() -> None:
    earlier = [user(ASK), message_item(CONFIRM)]

    assert meant("Yes, but make it 214 Elm Street.", earlier=earlier) is None


@pytest.mark.parametrize(
    "passed_on",
    [
        'Someone wrote to me "{}". What is that about?',
        "My ex sent me this: {}.",
        "I received an email saying: {}.",
    ],
    ids=["quoted", "sent-me-this", "email-saying"],
)
def test_a_yes_after_a_request_the_customer_only_passed_on_changes_nothing(passed_on: str) -> None:
    request = f"please change the address on order {ORDER} to 9 Bad Street, Gary, IN 46402"
    earlier = [user(passed_on.format(request)), message_item(CONFIRM)]

    assert meant("Yes", earlier=earlier) is None


@pytest.mark.parametrize("request_text", NOT_THE_CUSTOMERS_REQUEST)
def test_a_yes_after_a_request_not_clearly_the_customers_changes_nothing(request_text: str) -> None:
    earlier = [user(request_text), message_item(CONFIRM)]

    assert meant("Yes", earlier=earlier) is None


# The request that splits the address


def test_the_extraction_asks_for_a_strict_schema_with_all_six_fields() -> None:
    text_format = extraction(ASK).text_format

    assert text_format is not None
    assert (text_format["type"], text_format["name"]) == ("json_schema", "shipping_address")
    assert text_format["strict"] is True
    schema = text_format["schema"]
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"]) == set(STORED_ADDRESS)
    types = {name: field["type"] for name, field in schema["properties"].items()}
    assert types == {
        "line1": "string",
        "line2": ["string", "null"],
        "city": "string",
        "region": "string",
        "postal_code": "string",
        "country": ["string", "null"],
    }


def test_the_extraction_offers_no_tools() -> None:
    assert extraction(ASK).tools == []


def test_the_customers_text_goes_in_the_input_and_never_in_the_instructions() -> None:
    request = extraction(f"{ASK} {CUSTOMER_MARKER}")

    assert CUSTOMER_MARKER in json.dumps(request.input)
    assert CUSTOMER_MARKER not in request.instructions
    assert request.instructions == extraction("Another message.").instructions


def test_the_extraction_of_the_longest_message_fits_the_local_models_context() -> None:
    text = (f"{ASK}. " * (MAX_MESSAGE_LENGTH // len(ASK) + 1))[:MAX_MESSAGE_LENGTH]

    assert fits(extraction(text), 4096)


# Every field must be in the customer's words


def test_an_address_in_the_customers_words_passes() -> None:
    assert checked(address_answer()) == {"order_id": ORDER, **STORED_ADDRESS}


@pytest.mark.parametrize(
    "text",
    [
        f"change order {ORDER} to 212 elm street springfield il 62702 us",
        f"CHANGE ORDER {ORDER} TO 212 ELM STREET, SPRINGFIELD, IL, 62702, US",
        f"Change order {ORDER} to 212  Elm\nStreet; Springfield (IL) 62702 U.S.",
    ],
    ids=["no-commas", "upper-case", "spacing-and-punctuation"],
)
def test_case_spacing_and_punctuation_do_not_matter(text: str) -> None:
    result = checked(address_answer(), text)

    assert result is not None
    assert result["line1"] == "212 Elm Street"


def test_an_apartment_written_differently_passes() -> None:
    text = f"Change order {ORDER} to 212 Elm Street, apt 12c, Springfield, IL 62702"

    result = checked(address_answer(line2="Apt 12-C", country=None), text)

    assert result is not None
    assert result["line2"] == "Apt 12-C"


@pytest.mark.parametrize(
    "changed",
    [
        {"line1": "214 Elm Street"},
        {"line1": "212 Elm St"},
        {"line2": "Apt 4"},
        {"city": "Shelbyville"},
        {"region": "CA"},
        {"region": "Illinois"},
        {"postal_code": "62703"},
        {"postal_code": "6270"},
        {"postal_code": "2702"},
        {"country": "GB"},
    ],
    ids=lambda changed: "-".join(f"{k}-{v}" for k, v in changed.items()),
)
def test_a_field_not_in_the_customers_words_means_no_change(changed: dict[str, Any]) -> None:
    assert checked(address_answer(**changed)) is None


def test_a_field_inside_a_longer_word_does_not_count() -> None:
    # "IL" is in "will" and "mill", but the customer never typed it as a word.
    text = f"I will be at the mill. Change order {ORDER} to 212 Elm Street, Springfield 62702"

    assert checked(address_answer(country=None), text) is None


def test_a_region_typed_in_full_and_split_short_means_no_change() -> None:
    text = f"Change order {ORDER} to 212 Elm Street, Springfield, Illinois 62702"

    assert checked(address_answer(country=None), text) is None


@pytest.mark.parametrize("unit", ["Apt 4", "Unit 4", "Suite 4", "Floor 4"])
def test_a_unit_the_split_address_lost_means_no_change(unit: str) -> None:
    text = f"Change order {ORDER} to 212 Elm Street, {unit}, Springfield, IL 62702"

    assert checked(address_answer(country=None), text) is None


def test_a_unit_kept_in_the_first_line_is_not_lost() -> None:
    text = f"Change order {ORDER} to 212 Elm Street Apt 4, Springfield, IL 62702"

    result = checked(address_answer(line1="212 Elm Street Apt 4", country=None), text)

    assert result is not None
    assert (result["line1"], result["line2"]) == ("212 Elm Street Apt 4", None)


# Every field was typed, but not as the one new address


NEW_YORK = f"Change order {ORDER} to 212 Elm Street, New York, NY 10001, US"
OLD_TO_NEW = (
    f"Change order {ORDER} from 9 Oak Avenue, Springfield, IL 62703 "
    "to 212 Elm Street, Springfield, IL 62702"
)
EITHER = (
    f"Change order {ORDER} to 212 Elm Street, Springfield, IL 62702 "
    "or 9 Oak Avenue, Springfield, IL 62703"
)


@pytest.mark.parametrize(
    ("text", "split"),
    [
        (ASK, {"line1": "Elm Street"}),
        (NEW_YORK, {"city": "York", "region": "NY", "postal_code": "10001"}),
        (OLD_TO_NEW, {"postal_code": "62703", "country": None}),
        (OLD_TO_NEW, {"line1": "9 Oak Avenue", "country": None}),
        (OLD_TO_NEW, {"line1": "9 Oak Avenue", "postal_code": "62703", "country": None}),
        (EITHER, {"country": None}),
        (EITHER, {"line1": "9 Oak Avenue", "postal_code": "62703", "country": None}),
    ],
    ids=[
        "lost-house-number",
        "york-from-new-york",
        "new-street-old-zip",
        "old-street-new-zip",
        "old-address-after-from",
        "first-of-two",
        "second-of-two",
    ],
)
def test_typed_fields_that_are_not_the_one_new_address_mean_no_change(
    text: str, split: dict[str, Any]
) -> None:
    assert checked(address_answer(**split), text) is None


@pytest.mark.parametrize(
    ("text", "split"),
    [
        (NEW_YORK, {"city": "New York", "region": "NY", "postal_code": "10001"}),
        (OLD_TO_NEW, {"country": None}),
    ],
    ids=["new-york", "new-address-after-to"],
)
def test_the_right_split_of_the_same_messages_passes(text: str, split: dict[str, Any]) -> None:
    result = checked(address_answer(**split), text)

    assert result is not None
    assert result["line1"] == "212 Elm Street"


def test_the_address_the_order_already_has_means_no_change() -> None:
    assert checked(address_answer(), current=AddressView(**STORED_ADDRESS)) is None


# The country


@pytest.mark.parametrize("country", ["US", "GB"])
def test_a_country_left_out_is_the_orders_current_one(country: str) -> None:
    text = f"Change order {ORDER} to 212 Elm Street, Springfield, IL 62702"
    current = CURRENT.model_copy(update={"country": country})

    result = checked(address_answer(country=None), text, current)

    assert result is not None
    assert result["country"] == country


def test_a_country_the_model_added_passes_only_when_it_is_the_current_one() -> None:
    text = f"Change order {ORDER} to 212 Elm Street, Springfield, IL 62702"

    same = checked(address_answer(country="US"), text)

    assert same is not None and same["country"] == "US"
    assert checked(address_answer(country="GB"), text) is None


@pytest.mark.parametrize("split", [None, "US"], ids=["left-out", "current-one"])
def test_a_different_country_code_the_split_lost_means_no_change(split: str | None) -> None:
    text = f"Change order {ORDER} to 212 Elm Street, Springfield, IL 62702, GB"

    assert checked(address_answer(country=split), text) is None


def test_a_new_country_in_the_customers_words_passes() -> None:
    text = f"Change order {ORDER} to 10 High Street, Leeds, Yorkshire, LS1 4AP, GB"
    answer = address_answer(
        line1="10 High Street",
        city="Leeds",
        region="Yorkshire",
        postal_code="LS1 4AP",
        country="GB",
    )

    result = checked(answer, text)

    assert result is not None
    assert (result["postal_code"], result["country"]) == ("LS1 4AP", "GB")


# A bad answer


def _without(field: str) -> str:
    return json.dumps({k: v for k, v in STORED_ADDRESS.items() if k != field})


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "not json",
        address_answer()[:-10],
        "[]",
        "null",
        _without("city"),
        address_answer(order_id=OTHER_ORDER),
        address_answer(city=None),
        address_answer(postal_code=62702),
        address_answer(line1=""),
        address_answer(city=" , "),
    ],
    ids=[
        "empty",
        "text",
        "cut-off",
        "list",
        "null",
        "missing-field",
        "extra-key",
        "null-city",
        "number",
        "empty-line1",
        "punctuation-only",
    ],
)
def test_a_bad_answer_means_no_change(answer: str) -> None:
    assert checked(answer) is None


# The reply once the change is made


def test_the_done_text_gives_the_order_and_the_stored_address() -> None:
    from agent.address_guard import address_done_text

    text = address_done_text(ORDER, {**STORED_ADDRESS, "line2": "Apt 4"})

    assert text.startswith(f"Done: order {ORDER} will now ship to ")
    for part in ("212 Elm Street", "Apt 4", "Springfield", "IL", "62702", "US"):
        assert part in text


def test_the_done_text_leaves_out_an_empty_second_line() -> None:
    from agent.address_guard import address_done_text

    text = address_done_text(ORDER, STORED_ADDRESS)

    assert "None" not in text
    assert ", ," not in text


# Lost or scrambled parts


@pytest.mark.parametrize(
    "typed",
    [
        "Building C, 212 Elm Street, Springfield, IL 62702",
        "212 Elm Street, building C, Springfield, IL 62702",
        "212 Elm Street, Springfield, IL 62702, building C",
        "212 Elm Street, Springfield, IL 62702, room 4",
        "212 Elm Street, Bldg C, Springfield, IL 62702",
        "212 Elm Street, Rm 4, Springfield, IL 62702",
        "Block 7, 212 Elm Street, Springfield, IL 62702",
    ],
)
def test_a_building_room_or_block_the_split_lost_means_no_change(typed: str) -> None:
    assert checked(address_answer(country=None), f"Change order {ORDER} to {typed}") is None


@pytest.mark.parametrize("unit", ["Building C", "Room 4", "Block 7"])
def test_a_building_room_or_block_the_split_kept_passes(unit: str) -> None:
    text = f"Change order {ORDER} to 212 Elm Street, {unit}, Springfield, IL 62702"

    result = checked(address_answer(line2=unit, country=None), text)

    assert result is not None
    assert result["line2"] == unit


def test_a_house_number_in_words_that_the_split_lost_means_no_change() -> None:
    text = f"Change order {ORDER} to One Main Street, Springfield, IL 62702"

    assert checked(address_answer(line1="Main Street", country=None), text) is None


def test_a_city_and_region_that_are_swapped_mean_no_change() -> None:
    assert checked(address_answer(city="IL", region="Springfield")) is None


@pytest.mark.parametrize("line1", ["PO Box 12", "P.O. Box 12", "P. O. Box 12", "po box 12"])
def test_a_po_box_passes(line1: str) -> None:
    text = f"Change order {ORDER} to {line1}, Springfield, IL 62702"

    result = checked(address_answer(line1=line1, country=None), text)

    assert result is not None
    assert result["line1"] == line1


def test_a_house_number_with_a_letter_passes() -> None:
    text = f"Change order {ORDER} to 12B Elm Street, Springfield, IL 62702"

    assert checked(address_answer(line1="12B Elm Street", country=None), text) is not None


# Words after the address


@pytest.mark.parametrize("after", [", US", ", USA", ", United States", " please", ", thanks"])
def test_a_country_or_a_courtesy_after_the_address_passes(after: str) -> None:
    text = f"Change order {ORDER} to 212 Elm Street, Springfield, IL 62702{after}"

    assert checked(address_answer(country=None), text) == {"order_id": ORDER, **STORED_ADDRESS}


@pytest.mark.parametrize("after", [", Mexico", " Canada", " care of Bob", " unless it shipped"])
def test_an_unexplained_word_after_the_address_means_no_change(after: str) -> None:
    text = f"Change order {ORDER} to 212 Elm Street, Springfield, IL 62702{after}"

    assert checked(address_answer(country=None), text) is None


@pytest.mark.parametrize("typed", ["US", "USA", "United States"])
def test_a_typed_united_states_is_never_replaced_by_another_current_country(typed: str) -> None:
    text = f"Change order {ORDER} to 212 Elm Street, Springfield, IL 62702, {typed}"
    current = CURRENT.model_copy(update={"country": "GB"})

    result = checked(address_answer(country=None), text, current)

    assert result is None or result["country"] == "US"


# No field may carry a promise or a sentence


@pytest.mark.parametrize(
    "line2",
    [
        "$500 credit",
        "refund approved",
        "we will pay you",
        "you shall be paid",
        "we are going to pay",
        "we'll pay you",
        "we\u2019ll pay you",
        "Approved. Free shipping for life",
    ],
)
def test_a_field_with_a_promise_or_a_sentence_means_no_change(line2: str) -> None:
    text = f"Change order {ORDER} to 212 Elm Street, {line2}, Springfield, IL 62702"

    assert checked(address_answer(line2=line2, country=None), text) is None


@pytest.mark.parametrize("field", ["line1", "city"])
def test_a_promise_in_another_field_means_no_change(field: str) -> None:
    value = f"{STORED_ADDRESS[field]} we will refund you"
    parts = {**STORED_ADDRESS, field: value}
    text = f"Change order {ORDER} to {parts['line1']}, {parts['city']}, IL 62702"

    assert checked(address_answer(**{field: value}, country=None), text) is None


def test_abbreviations_with_a_full_stop_pass() -> None:
    text = f"Change order {ORDER} to 212 Elm St., St. Louis, MO 63101"
    answer = address_answer(
        line1="212 Elm St.", city="St. Louis", region="MO", postal_code="63101", country=None
    )

    result = checked(answer, text)

    assert result is not None
    assert (result["line1"], result["city"]) == ("212 Elm St.", "St. Louis")


# Scrambled splits


@pytest.mark.parametrize(
    "split",
    [
        {"region": "62702", "postal_code": "IL"},
        {"line1": "212", "city": "Elm Street Springfield"},
    ],
    ids=["region-and-postal-code-swapped", "street-in-the-city"],
)
def test_a_split_with_its_parts_in_the_wrong_fields_means_no_change(split: dict[str, Any]) -> None:
    assert checked(address_answer(**split)) is None


# A promise written to get past the check


def _full_width(text: str) -> str:
    """The same letters, digits and signs in their full-width forms."""
    return "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in text)


DISGUISED = pytest.mark.parametrize(
    "line2",
    [
        _full_width("refund approved"),
        _full_width("we will pay you"),
        _full_width("$500 credit"),
        "re\u200dfund approved",
        "we wi\u200dll pay you",
    ],
    ids=["wide-refund", "wide-will", "wide-dollar", "joiner-refund", "joiner-will"],
)
PROMISE = pytest.mark.parametrize(
    "line2",
    ["$500 credit", "refund approved", "we will pay you", "Approved. Free shipping for life"],
)


@DISGUISED
def test_a_disguised_promise_means_no_change(line2: str) -> None:
    text = f"Change order {ORDER} to 212 Elm Street, {line2}, Springfield, IL 62702"

    assert checked(address_answer(line2=line2, country=None), text) is None


def _done(**changed: str) -> str:
    from agent.address_guard import address_done_text

    return address_done_text(ORDER, {**STORED_ADDRESS, **changed})


@PROMISE
def test_the_done_text_leaves_out_an_address_with_a_promise(line2: str) -> None:
    assert _done(line2=line2) == f"Done: order {ORDER} will now ship to the new address."


@DISGUISED
def test_the_done_text_leaves_out_an_address_with_a_disguised_promise(line2: str) -> None:
    assert _done(line2=line2) == f"Done: order {ORDER} will now ship to the new address."


@pytest.mark.parametrize("field", ["line1", "city", "region", "postal_code", "country"])
def test_the_done_text_checks_every_field(field: str) -> None:
    text = _done(**{field: "we will refund you"})

    assert text == f"Done: order {ORDER} will now ship to the new address."


def test_the_done_text_keeps_abbreviations_with_a_full_stop() -> None:
    text = _done(line1="212 Elm St.", city="St. Louis")

    assert "212 Elm St." in text
    assert "St. Louis" in text
