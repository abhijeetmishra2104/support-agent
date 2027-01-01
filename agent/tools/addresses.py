"""change_shipping_address: change where an order ships, only when the policy allows it.

The handler validates the new address as the store would, reads the order, asks the
address policy, and writes only on Allowed, and only a postal code the customer gave.
"""

import functools
import logging
import unicodedata
from collections.abc import Sequence
from typing import Annotated, Any

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from agent.customer_requests import plain
from agent.policy.addresses import check_address_change
from agent.policy.decisions import Allowed, Denied, OrderNotFound
from agent.postal_codes import typed_postal_code
from agent.tools.base import (
    INVALID_ARGUMENTS,
    ORDER_NOT_FOUND,
    STORE_UNAVAILABLE,
    OrderId,
    SafeText,
    Tool,
    ToolContext,
    ToolResult,
    decision_result,
    error_result,
    order_facts,
)
from agent.tools.schemas import AddressView
from agent.tools.store_client import StoreConflict, StoreNotFound, StoreUnavailable

logger = logging.getLogger(__name__)

# The store refusing a change the policy allowed (the order shipped in between), in our
# own words: the store's message is never passed on.
_STORE_REFUSALS = {
    "order_cancelled": "The store's records show the order is cancelled, so the address was "
    "not changed. A human can review the request if it is escalated.",
    "address_change_after_shipping": "The store's records show the order has already "
    "shipped, so the address was not changed. A human can review the request if it is "
    "escalated.",
}

# No decision: nothing was refused, something is missing. Fixed, so it repeats none of the
# model's or the customer's words. It says what to do next, since the small model otherwise
# tries another postal code.
ADDRESS_INCOMPLETE = error_result(
    "address_incomplete",
    "The address was not changed: the customer never typed this postal code. Use the one "
    "they typed, or ask them for it. Do not guess one.",
)

# Characters that change how an address displays without being visible themselves: bidi
# embeddings, overrides and isolates (U+202A-U+202E, U+2066-U+2069), direction marks
# (U+200E, U+200F, U+061C) that reorder text, and the zero-width space (U+200B) that makes
# two different addresses look the same. Only these format characters are listed, not all
# of category Cf: the zero-width non-joiner and joiner (U+200C, U+200D) are part of correct
# spelling in Persian and in Indic scripts, so blocking them would refuse real addresses.
_INVISIBLE_MARKS = frozenset(
    "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069\u200e\u200f\u061c\u200b"
)
# Control characters (Cc: line breaks, tabs, escape, the C1 controls) and the line and
# paragraph separators (Zl, Zp, U+2028 and U+2029), which also start a new line.
_LINE_BREAKING_CATEGORIES = frozenset({"Cc", "Zl", "Zp"})


def _reject_control_characters(value: str) -> str:
    """An address is one line per field, shown as stored: control characters, line and
    paragraph separators, and the invisible marks above are refused.

    Runs after whitespace is stripped, so a trailing newline is trimmed, not refused; one
    inside the value is refused.
    """
    for character in value:
        if (
            unicodedata.category(character) in _LINE_BREAKING_CATEGORIES
            or character in _INVISIBLE_MARKS
        ):
            raise ValueError("address fields must not contain control or invisible characters")
    return value


AddressText = Annotated[SafeText, AfterValidator(_reject_control_characters)]
# The same limits as the store's address fields, so a valid call is never a store 422.
Line = Annotated[AddressText, Field(min_length=1, max_length=200)]
Locality = Annotated[AddressText, Field(min_length=1, max_length=100)]


class AddressArgs(BaseModel):
    # Extra keys (a customer_id, say) are ignored: they cannot change whose order changes.
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    order_id: OrderId
    line1: Line
    line2: Annotated[AddressText, Field(max_length=200)] | None = None
    city: Locality
    region: Locality
    postal_code: Annotated[AddressText, Field(min_length=1, max_length=20)]
    # Not upper-cased for the model: "gb" is refused so a wrong code is never guessed at.
    country: Annotated[AddressText, Field(pattern=r"^[A-Z]{2}$")]

    @field_validator("line2")
    @classmethod
    def blank_line2_is_none(cls, value: str | None) -> str | None:
        return value or None

    def address(self) -> AddressView:
        return AddressView(
            line1=self.line1,
            line2=self.line2,
            city=self.city,
            region=self.region,
            postal_code=self.postal_code,
            country=self.country,
        )


def change_shipping_address(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    try:
        args = AddressArgs.model_validate(arguments)
    except ValidationError:
        return INVALID_ARGUMENTS
    try:
        # Someone else's order is StoreNotFound here, before the policy is even asked.
        order = context.store.get_order(args.order_id, owner_id=context.customer_id)
    except StoreNotFound:
        return ORDER_NOT_FOUND
    except StoreUnavailable:
        return STORE_UNAVAILABLE
    outcome = check_address_change(customer_id=context.customer_id, order=order_facts(order))
    if isinstance(outcome, OrderNotFound):
        return ORDER_NOT_FOUND
    if not isinstance(outcome, Allowed):
        return decision_result(outcome)
    # Last, so an order that may not change answers the same whatever the address.
    if not _postal_code_given(args, order.shipping_address, context):
        return ADDRESS_INCOMPLETE
    return _write(args, outcome, context)


def _postal_code_given(args: AddressArgs, current: AddressView, context: ToolContext) -> bool:
    """Whether the postal code is the customer's: the order's own when the city and region stay
    the same ("the house number is 14, not 12"), or typed in this conversation, or in an
    earlier one of theirs next to the same city ("send it to my new address"). Earlier
    messages are read last, so most changes cost no query."""
    if (
        _same_text(args.city, current.city)
        and _same_text(args.region, current.region)
        and plain(args.postal_code) == plain(current.postal_code)
    ):
        return True
    typed = functools.partial(
        typed_postal_code,
        args.postal_code,
        order_id=args.order_id,
        city=args.city,
        region=args.region,
    )
    return typed(context.customer_texts) or typed(_earlier_texts(context), with_city=True)


def _earlier_texts(context: ToolContext) -> Sequence[str]:
    """The customer's earlier messages, or none when they cannot be read: the agent then asks,
    which is better than a failed tool."""
    try:
        return context.earlier_customer_texts()
    except Exception as error:
        # The class only: a database error may name its host.
        logger.warning("Reading earlier messages failed (%s)", type(error).__name__)
        return ()


def _same_text(first: str, second: str) -> bool:
    return first.strip().casefold() == second.strip().casefold()


def _write(args: AddressArgs, allowed: Allowed, context: ToolContext) -> ToolResult:
    try:
        order = context.store.change_shipping_address(
            args.order_id, args.address(), allowed=allowed
        )
    except StoreNotFound:
        return ORDER_NOT_FOUND
    except StoreConflict as conflict:
        # The keys are exactly the codes the client lets through as StoreConflict (a test
        # checks this), so every conflict has its wording and none needs a fallback.
        reason = _STORE_REFUSALS[conflict.code]
        return decision_result(Denied(code=conflict.code, reason=reason))
    except StoreUnavailable:
        return STORE_UNAVAILABLE
    data = {
        "order_id": order.id,
        "status": order.status,
        "shipping_address": order.shipping_address.model_dump(mode="json"),
    }
    return ToolResult(ok=True, data=data, decision="Allowed")


def _text(description: str) -> dict[str, Any]:
    return {"type": "string", "description": description}


CHANGE_SHIPPING_ADDRESS = Tool(
    name="change_shipping_address",
    description=(
        "Change the shipping address of one of the signed-in customer's orders. The store "
        "policy is checked first: an address can change only before the order has shipped. "
        "The result's decision is Allowed (the address was changed) or Denied; the message "
        "gives the reason. Returns order_not_found if the customer has no order with that "
        "number."
    ),
    parameters={
        "type": "object",
        "properties": {
            "order_id": {"type": "integer", "description": "The order number, e.g. 1001."},
            "line1": _text("Street address, at most 200 characters."),
            "line2": {
                "type": ["string", "null"],
                "description": "Flat, suite or building, at most 200 characters; null if none.",
            },
            "city": _text("City or town, at most 100 characters."),
            "region": _text("State, county or province, at most 100 characters."),
            "postal_code": _text("Postal or ZIP code, at most 20 characters."),
            "country": _text("Two-letter ISO country code in capitals, e.g. US or GB."),
        },
        "required": ["order_id", "line1", "line2", "city", "region", "postal_code", "country"],
        "additionalProperties": False,
    },
    handler=change_shipping_address,
    writes=True,
)
