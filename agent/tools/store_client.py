"""The HTTP client the tools use to read the store.

The agent never touches the store's database: every read goes through the store's API.
Failures come back as two exceptions only, so handlers decide what the model is told
without seeing transport details: StoreNotFound (the store answered 404 for the thing
asked about) and StoreUnavailable (anything else that went wrong).
"""

import httpx2
import pydantic_core
from pydantic import TypeAdapter, ValidationError

from agent.tools.schemas import CustomerView, OrderDetailView, OrderSummaryView

# Postgres INTEGER upper bound: the store answers 422 above it, so it is rejected here first.
MAX_DB_INT = 2_147_483_647
STORE_TIMEOUT_SECONDS = 5.0
# The store's 404 codes for a missing customer or order. A 404 with any other code (an
# unknown route, say, because BACKEND_URL points at the wrong service) is not "not found".
_NOT_FOUND_CODES = frozenset({"customer_not_found", "order_not_found"})

_CUSTOMER = TypeAdapter(CustomerView)
_ORDER_SUMMARIES = TypeAdapter(list[OrderSummaryView])
_ORDER_DETAIL = TypeAdapter(OrderDetailView)


class StoreUnavailable(Exception):  # noqa: N818 (the plan fixes the name)
    """The store could not be reached or gave an answer we cannot use."""


class StoreNotFound(Exception):  # noqa: N818
    """The store says the customer or order does not exist."""


def validate_id(value: object) -> int:
    """Accept only a real int the database can hold; bool, float and str are refused."""
    if type(value) is not int or not 1 <= value <= MAX_DB_INT:
        raise ValueError("an id must be an integer from 1 to 2147483647")
    return value


class StoreClient:
    def __init__(self, http: httpx2.Client) -> None:
        self._http = http

    def get_customer(self, customer_id: int) -> CustomerView:
        return self._get(f"/customers/{validate_id(customer_id)}", _CUSTOMER)

    def list_orders(self, customer_id: int) -> list[OrderSummaryView]:
        return self._get(f"/customers/{validate_id(customer_id)}/orders", _ORDER_SUMMARIES)

    def get_order(self, order_id: int, *, owner_id: int) -> OrderDetailView:
        """Read one of `owner_id`'s orders. Someone else's order raises StoreNotFound, the
        same as a missing one.

        The owner is checked before the body is read in full: another customer's order is
        "not found" even when its body would fail validation, so neither its existence nor
        its shape shows through as a different result.
        """
        path = f"/orders/{validate_id(order_id)}"
        validate_id(owner_id)
        body = _json(self._fetch(path))
        if _owner(body) != owner_id:
            raise StoreNotFound()
        return _validate(_ORDER_DETAIL, body)

    def _get[T](self, path: str, adapter: TypeAdapter[T]) -> T:
        return _validate(adapter, _json(self._fetch(path)))

    def _fetch(self, path: str) -> httpx2.Response:
        """A 200 response, or StoreNotFound / StoreUnavailable."""
        # Exception text is dropped (`from None`): it names hosts and ports, and the
        # handlers only need to know which of the two cases happened.
        try:
            response = self._http.get(path)
        except httpx2.HTTPError:
            raise StoreUnavailable("request failed") from None
        if response.status_code == 404 and _error_code(response) in _NOT_FOUND_CODES:
            raise StoreNotFound()
        if response.status_code != 200:
            raise StoreUnavailable(f"status {response.status_code}")
        return response


def _json(response: httpx2.Response) -> object:
    try:
        return _parse(response)
    except ValueError:
        raise StoreUnavailable("response was not JSON") from None


def _parse(response: httpx2.Response) -> object:
    """Parse a body as JSON, raising only ValueError.

    pydantic-core's parser (installed with pydantic) is used instead of `response.json()`:
    the stdlib parser raises RecursionError on a deeply nested body, which would escape the
    client's two-exception contract, while this one stops at a fixed depth and reports that,
    like bad UTF-8, as a ValueError. Catching RecursionError instead would mean relying on
    the interpreter's stack limit to bound a parse of untrusted input.
    """
    return pydantic_core.from_json(response.content)


def _owner(body: object) -> int:
    """The order's customer_id, read strictly: true, 1.0 and "1" are not owners."""
    owner = body.get("customer_id") if isinstance(body, dict) else None
    if type(owner) is not int:
        raise StoreUnavailable("order has no readable owner")
    return owner


def _validate[T](adapter: TypeAdapter[T], body: object) -> T:
    try:
        return adapter.validate_python(body)
    except ValidationError:
        raise StoreUnavailable("response did not match the expected shape") from None


def _error_code(response: httpx2.Response) -> object:
    try:
        body = _parse(response)
    except ValueError:
        return None
    return body.get("code") if isinstance(body, dict) else None


def make_store_client(base_url: str) -> StoreClient:
    return StoreClient(httpx2.Client(base_url=base_url, timeout=STORE_TIMEOUT_SECONDS))
