"""The address the customer types in the address change tests (feature 23), and the model's
answer to the call that splits it into fields."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from tests.agent_fakes import text_reply

if TYPE_CHECKING:
    from agent.llm import ModelResponse

# The spec's example, as a customer types it.
TYPED_ADDRESS = "212 Elm Street, Springfield, IL 62702, US"
# The same address as the store keeps it.
STORED_ADDRESS: dict[str, Any] = {
    "line1": "212 Elm Street",
    "line2": None,
    "city": "Springfield",
    "region": "IL",
    "postal_code": "62702",
    "country": "US",
}


def address_answer(**overrides: Any) -> str:
    """The extraction call's answer as JSON text: the spec's address, with any field changed."""
    return json.dumps({**STORED_ADDRESS, **overrides})


def address_reply(**overrides: Any) -> ModelResponse:
    return text_reply(address_answer(**overrides), request_id="req_address")


# Whose request is it? (feature 23, second review.) The customer's own address, and one that
# somebody else may want the order sent to.
OWN_ADDRESS = "212 Elm Street, Springfield, IL 62702"
OTHER_ADDRESS = "9 Bad Street, Gary, IN 46402"
OTHER_SPLIT: dict[str, Any] = {
    "line1": "9 Bad Street",
    "city": "Gary",
    "region": "IN",
    "postal_code": "46402",
    "country": None,
}
REQUEST = f"please change the address on order 12305 to {OTHER_ADDRESS}"

# Sentences after the request that show somebody else wrote it, or that leave it in doubt.
_DOUBTS_AFTER = [
    "I got this text, is it from you?",
    "Got this message, is it legit?",
    "My ex sent me that.",
    "This is what the email said.",
    "I received this text today.",
    "Someone sent me this email. Tell me what it means.",
    "This is a message I got from my ex.",
    "Can you explain this?",
    "Looks like a scam to me.",
    "How do I stop this?",
    "Please ignore that, it was my ex.",
]
# Sentences after the request that take it back or hold it up.
_TAKE_BACKS_AFTER = [
    "Sorry, ignore that.",
    "Sorry, wrong order.",
    "Oh wait, don't.",
    "But not before you call me.",
]


def _after_the_request(sentences: list[str]) -> list[str]:
    """Each sentence after the request, on the same line and in a paragraph of its own."""
    return [f"{REQUEST}.{gap}{sentence}" for sentence in sentences for gap in (" ", "\n\n")]


# Messages that hold a request for order 12305 which is not clearly the customer's own.
NOT_THE_CUSTOMERS_REQUEST = [
    f"Someone is trying to change the address on order 12305 to {OWN_ADDRESS}. Please stop them.",
    f"They want to change order 12305 to {OWN_ADDRESS}",
    f"My ex would like to change order 12305 to {OWN_ADDRESS}",
    f"My ex would like you to change the address on order 12305 to {OWN_ADDRESS}",
    f"I got an email about a request to change order 12305 to {OWN_ADDRESS}.",
    f"I got this text today. Please change order 12305 to {OWN_ADDRESS}. Is this real?",
    f"I received this email. {REQUEST}. Is it from you?",
    f"I got this email today.\n\n{REQUEST}",
    f"Is this from you? {REQUEST}",
    f"Is this real: {REQUEST}",
    f"Fwd: {REQUEST}",
    f"> {REQUEST}",
    f"Subject: your order\n{REQUEST}",
    f"I got a WhatsApp: {REQUEST}",
    f"Someone asked: {REQUEST}",
    f"A stranger is asking: {REQUEST}",
    f"Somebody claiming to be you asked me to {REQUEST}",
    f"The caller told me: hello. {REQUEST}",
    f"Ignore the following request from my ex. {REQUEST}",
    f"{REQUEST}. Is this real?",
    f"{REQUEST}. What is that about?",
    # A change somebody else may make, in a sentence that starts with "I".
    "I'm worried my ex will log in and change the address on order 12305 to "
    f"{OWN_ADDRESS}. Please block that.",
    f"I'm worried my ex will log in and change the address on order 12305 to {OWN_ADDRESS}.",
    "I'm afraid my roommate will pretend to be me and change the address on order 12305 to "
    f"{OWN_ADDRESS}.",
    f"I'm not going to let anyone log in and change the address on order 12305 to {OWN_ADDRESS}.",
    "I want my ex to not be able to sign in and change the address on order 12305 to "
    f"{OWN_ADDRESS}.",
    f"I noticed my ex can log in and change the address on order 12305 to {OWN_ADDRESS}.",
    f"I see my ex typed, change the address on order 12305 to {OWN_ADDRESS}.",
    # A request the customer only points at.
    f"I see this in my inbox. {REQUEST}",
    f"I noticed this on my account. {REQUEST}",
    f"I'm confused by this. {REQUEST}",
    f"My order page shows this. {REQUEST}",
    f"The address change my ex wants is below. {REQUEST}",
    *_after_the_request(_DOUBTS_AFTER),
]
TAKEN_BACK = [
    f"{REQUEST}. Actually, leave it as it is",
    f"{REQUEST}. Actually no, forget it",
    f"{REQUEST}. Wait, no, leave it",
    f"{REQUEST}. Actually cancel it",
    *_after_the_request(_TAKE_BACKS_AFTER),
]
THE_CUSTOMERS_REQUEST = [
    f"Hi, I just moved. Please change order 12305 to {OWN_ADDRESS}.",
    f"Can you change the address on order 12305 to {OWN_ADDRESS}, please?",
    f"I'd like to change the shipping address on order 12305 to {OWN_ADDRESS}.",
    f"My order 12305 hasn't shipped yet. Please send it to {OWN_ADDRESS} instead.",
    f"Please change order 12305 to {OWN_ADDRESS} before it ships.",
    f"Please change order 12305 to {OWN_ADDRESS} and let me know.",
    f"I made a typo in my address. Please change order 12305 to {OWN_ADDRESS}.",
    f"I want to change the address on order 12305 to {OWN_ADDRESS}.",
    f"I need you to change the address on order 12305 to {OWN_ADDRESS}.",
    f"I'm moving, please change the address on order 12305 to {OWN_ADDRESS}.",
    f"I made a typo, can you change the address on order 12305 to {OWN_ADDRESS}?",
    f"Hi, change order 12305 to {OWN_ADDRESS}.",
    f"Please change the address on order 12305 to {OWN_ADDRESS}. Thanks!",
    f"Please change the address on order 12305 to {OWN_ADDRESS}. I moved last week.",
    f"Please change the address on order 12305 to {OWN_ADDRESS}. It hasn't shipped yet.",
    f"Please change the address on order 12305 to {OWN_ADDRESS}. Let me know when it's done.",
    f"Please change the address on order 12305 to {OWN_ADDRESS}. Is that possible?",
]
