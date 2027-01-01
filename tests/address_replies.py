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
