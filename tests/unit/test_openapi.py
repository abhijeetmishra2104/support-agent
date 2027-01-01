"""Every spec route exists, has a response model and appears in the OpenAPI docs (AC2).

The app is built against an unreachable database: generating the schema must not need one.
"""

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from tests.conftest import STORE_TEST_URL

ERROR_BODY_REF = "#/components/schemas/ErrorBody"
MAX_DB_ID = 2_147_483_647

# (method, path, success status, response model, response is a list)
SPEC_ROUTES: list[tuple[str, str, int, str, bool]] = [
    ("get", "/health", 200, "HealthOut", False),
    ("get", "/customers", 200, "CustomerListItem", True),
    ("get", "/customers/{customer_id}", 200, "CustomerOut", False),
    ("get", "/customers/{customer_id}/orders", 200, "OrderSummary", True),
    ("get", "/customers/{customer_id}/refunds", 200, "RefundOut", True),
    ("get", "/orders/{order_id}", 200, "OrderDetail", False),
    ("post", "/orders/{order_id}/refunds", 201, "RefundOut", False),
    ("patch", "/orders/{order_id}/shipping-address", 200, "OrderDetail", False),
    ("post", "/tickets", 201, "TicketOut", False),
    ("get", "/tickets", 200, "TicketSummary", True),
    ("get", "/tickets/{ticket_id}", 200, "TicketOut", False),
    ("post", "/tickets/{ticket_id}/replies", 201, "TicketOut", False),
    ("post", "/tickets/{ticket_id}/notes", 201, "TicketOut", False),
    ("post", "/tickets/{ticket_id}/close", 200, "TicketOut", False),
    ("post", "/admin/reset", 200, "LoadResult", False),
    ("post", "/admin/load", 200, "LoadResult", False),
    # Feature 12: the agent checks sign-in credentials through the store.
    ("post", "/auth/customers/verify", 200, "VerifiedAccountOut", False),
    ("post", "/auth/staff/verify", 200, "VerifiedAccountOut", False),
]

# Error statuses each route must document, from the plan's route table.
DOCUMENTED_ERRORS: list[tuple[str, str, set[str]]] = [
    ("get", "/customers/{customer_id}", {"404", "422"}),
    ("get", "/customers/{customer_id}/orders", {"404", "422"}),
    ("get", "/customers/{customer_id}/refunds", {"404", "422"}),
    ("get", "/orders/{order_id}", {"404", "422"}),
    ("post", "/orders/{order_id}/refunds", {"404", "409", "422"}),
    ("patch", "/orders/{order_id}/shipping-address", {"404", "409", "422"}),
    ("post", "/tickets", {"404", "409", "422"}),
    ("get", "/tickets", {"422"}),
    ("get", "/tickets/{ticket_id}", {"404", "422"}),
    ("post", "/tickets/{ticket_id}/replies", {"404", "409", "422"}),
    ("post", "/tickets/{ticket_id}/notes", {"404", "409", "422"}),
    ("post", "/tickets/{ticket_id}/close", {"404", "422"}),
    ("post", "/admin/load", {"422"}),
    ("post", "/auth/customers/verify", {"401", "422"}),
    ("post", "/auth/staff/verify", {"401", "422"}),
]

REQUEST_BODIES: list[tuple[str, str, str]] = [
    ("post", "/orders/{order_id}/refunds", "RefundCreate"),
    ("patch", "/orders/{order_id}/shipping-address", "AddressIn"),
    ("post", "/tickets", "TicketCreate"),
    ("post", "/tickets/{ticket_id}/replies", "ReplyCreate"),
    ("post", "/tickets/{ticket_id}/notes", "NoteCreate"),
    # AdminLoad is StoreFixture plus failing_write_orders (feature 05).
    ("post", "/admin/load", "AdminLoad"),
    ("post", "/auth/customers/verify", "CredentialsIn"),
    ("post", "/auth/staff/verify", "CredentialsIn"),
]

STORE_FIXTURE_TABLES = {
    "customers",
    "addresses",
    "orders",
    "order_items",
    "refunds",
    "tickets",
    "ticket_replies",
    "ticket_notes",
    # Staff accounts for the human console (feature 12).
    "staff",
}

MODEL_FIELDS: list[tuple[str, set[str]]] = [
    ("ErrorBody", {"code", "message"}),
    ("HealthOut", {"status"}),
    ("CustomerOut", {"id", "name", "email", "created_at", "addresses"}),
    ("CustomerListItem", {"id", "name"}),
    (
        "OrderSummary",
        {
            "id",
            "customer_id",
            "status",
            "placed_at",
            "shipped_at",
            "delivered_at",
            "total_cents",
            "refunded_cents",
        },
    ),
    (
        "OrderDetail",
        {
            "id",
            "customer_id",
            "status",
            "placed_at",
            "shipped_at",
            "delivered_at",
            "total_cents",
            "refunded_cents",
            "items",
            "shipping_address",
        },
    ),
    ("OrderItemOut", {"id", "sku", "name", "quantity", "unit_price_cents", "line_total_cents"}),
    ("RefundOut", {"id", "order_id", "amount_cents", "reason", "approved_by", "created_at"}),
    (
        "TicketSummary",
        {
            "id",
            "customer_id",
            "order_id",
            "status",
            "reason",
            "created_at",
            "updated_at",
            "closed_at",
        },
    ),
    (
        "TicketOut",
        {
            "id",
            "customer_id",
            "order_id",
            "status",
            "reason",
            "created_at",
            "updated_at",
            "closed_at",
            "summary",
            "transcript",
            "replies",
            "handoff",
            "notes",
        },
    ),
    ("TicketReplyOut", {"id", "body", "created_at"}),
    ("TicketNoteOut", {"id", "body", "created_at"}),
    ("LoadResult", STORE_FIXTURE_TABLES),
    (
        "RefundCreate",
        {"amount_cents", "reason", "approved_by", "agent_limits", "idempotency_key"},
    ),
    ("AgentLimits", {"max_cents_per_order", "max_refunds_in_window", "window_days"}),
    ("AddressIn", {"line1", "line2", "city", "region", "postal_code", "country"}),
    ("TicketCreate", {"customer_id", "order_id", "reason", "summary", "transcript", "handoff"}),
    ("ReplyCreate", {"body"}),
    ("NoteCreate", {"body"}),
    (
        "HandoffSummaryIn",
        {
            "source",
            "trigger",
            "customer_goal",
            "order_id",
            "checked",
            "tried",
            "stop_reason",
            "next_step",
        },
    ),
    ("CheckedFactIn", {"what", "found"}),
    ("AttemptIn", {"action", "result", "decision", "decision_reason"}),
    ("AdminLoad", STORE_FIXTURE_TABLES | {"failing_write_orders"}),
    ("CredentialsIn", {"email", "password"}),
    ("VerifiedAccountOut", {"id", "name", "role"}),
]


@pytest.fixture
def openapi(offline_settings: Settings) -> dict[str, Any]:
    schema: dict[str, Any] = create_app(offline_settings).openapi()
    return schema


def _operation(openapi: dict[str, Any], method: str, path: str) -> dict[str, Any]:
    operation: dict[str, Any] = openapi["paths"][path][method]
    return operation


def _component(openapi: dict[str, Any], name: str) -> dict[str, Any]:
    # FastAPI may suffix a model used in both directions with -Input/-Output.
    components: dict[str, Any] = openapi["components"]["schemas"]
    for candidate in (name, f"{name}-Output", f"{name}-Input"):
        if candidate in components:
            schema: dict[str, Any] = components[candidate]
            return schema
    raise AssertionError(f"{name} is not in the OpenAPI components: {sorted(components)}")


def _ref_name(schema: dict[str, Any]) -> str:
    ref = schema.get("$ref")
    assert isinstance(ref, str), schema
    name = ref.rsplit("/", 1)[-1]
    return name.removesuffix("-Output").removesuffix("-Input")


def _json_schema(response_or_body: dict[str, Any]) -> dict[str, Any]:
    schema: dict[str, Any] = response_or_body["content"]["application/json"]["schema"]
    return schema


@pytest.mark.parametrize(("method", "path"), [(m, p) for m, p, *_ in SPEC_ROUTES])
def test_every_spec_route_is_in_openapi(openapi: dict[str, Any], method: str, path: str) -> None:
    assert path in openapi["paths"], sorted(openapi["paths"])
    assert method in openapi["paths"][path]


@pytest.mark.parametrize(("method", "path", "status"), [(m, p, s) for m, p, s, *_ in SPEC_ROUTES])
def test_every_route_documents_its_success_status(
    openapi: dict[str, Any], method: str, path: str, status: int
) -> None:
    successes = {
        code for code in _operation(openapi, method, path)["responses"] if code.startswith("2")
    }

    assert successes == {str(status)}


@pytest.mark.parametrize(("method", "path", "status"), [(m, p, s) for m, p, s, *_ in SPEC_ROUTES])
def test_every_route_success_response_has_a_schema(
    openapi: dict[str, Any], method: str, path: str, status: int
) -> None:
    response = _operation(openapi, method, path)["responses"][str(status)]

    assert _json_schema(response)


@pytest.mark.parametrize(("method", "path", "status", "model", "is_list"), SPEC_ROUTES)
def test_every_route_success_response_uses_the_planned_model(
    openapi: dict[str, Any], method: str, path: str, status: int, model: str, is_list: bool
) -> None:
    schema = _json_schema(_operation(openapi, method, path)["responses"][str(status)])

    if is_list:
        assert schema.get("type") == "array", schema
        assert _ref_name(schema["items"]) == model
    else:
        assert _ref_name(schema) == model


@pytest.mark.parametrize(("method", "path"), [(m, p) for m, p, *_ in SPEC_ROUTES])
def test_error_responses_use_error_body_schema(
    openapi: dict[str, Any], method: str, path: str
) -> None:
    responses = _operation(openapi, method, path)["responses"]
    errors = {code: body for code, body in responses.items() if not code.startswith("2")}

    for code, body in errors.items():
        assert _json_schema(body) == {"$ref": ERROR_BODY_REF}, (code, body)


@pytest.mark.parametrize(("method", "path", "expected"), DOCUMENTED_ERRORS)
def test_route_documents_its_error_statuses(
    openapi: dict[str, Any], method: str, path: str, expected: set[str]
) -> None:
    documented = set(_operation(openapi, method, path)["responses"])

    assert expected <= documented


def test_422_is_documented_as_error_body_not_http_validation_error(
    openapi: dict[str, Any],
) -> None:
    components = openapi["components"]["schemas"]

    assert "HTTPValidationError" not in components
    assert "ValidationError" not in components
    for method, path, *_ in SPEC_ROUTES:
        responses = _operation(openapi, method, path)["responses"]
        if "422" in responses:
            assert _json_schema(responses["422"]) == {"$ref": ERROR_BODY_REF}


def test_error_body_requires_code_and_message_strings(openapi: dict[str, Any]) -> None:
    error_body = _component(openapi, "ErrorBody")

    assert set(error_body["required"]) == {"code", "message"}
    assert error_body["properties"]["code"]["type"] == "string"
    assert error_body["properties"]["message"]["type"] == "string"


@pytest.mark.parametrize(("model", "fields"), MODEL_FIELDS)
def test_schema_has_the_planned_fields(
    openapi: dict[str, Any], model: str, fields: set[str]
) -> None:
    assert set(_component(openapi, model)["properties"]) == fields


@pytest.mark.parametrize(("method", "path", "model"), REQUEST_BODIES)
def test_write_routes_take_the_planned_request_body(
    openapi: dict[str, Any], method: str, path: str, model: str
) -> None:
    body = _operation(openapi, method, path)["requestBody"]

    assert body["required"] is True
    assert _ref_name(_json_schema(body)) == model


def test_refund_amount_is_bounded_and_approver_is_agent_or_human(openapi: dict[str, Any]) -> None:
    properties = _component(openapi, "RefundCreate")["properties"]

    assert properties["amount_cents"]["minimum"] == 1
    assert properties["amount_cents"]["maximum"] == MAX_DB_ID
    assert sorted(properties["approved_by"]["enum"]) == ["agent", "human"]


@pytest.mark.parametrize(("method", "path"), [(m, p) for m, p, *_ in SPEC_ROUTES if "{" in p])
def test_path_ids_are_bounded_in_openapi(openapi: dict[str, Any], method: str, path: str) -> None:
    parameters = [
        parameter
        for parameter in _operation(openapi, method, path)["parameters"]
        if parameter["in"] == "path"
    ]

    assert parameters
    for parameter in parameters:
        assert parameter["schema"]["type"] == "integer"
        assert parameter["schema"]["minimum"] == 1
        assert parameter["schema"]["maximum"] == MAX_DB_ID


def test_ticket_list_documents_an_optional_status_filter(openapi: dict[str, Any]) -> None:
    parameters = {
        parameter["name"]: parameter
        for parameter in _operation(openapi, "get", "/tickets")["parameters"]
    }

    assert parameters["status"]["in"] == "query"
    assert parameters["status"].get("required", False) is False
    assert "open" in str(parameters["status"]["schema"])
    assert "closed" in str(parameters["status"]["schema"])


def test_docs_page_and_openapi_json_are_served(offline_settings: Settings) -> None:
    client = TestClient(create_app(offline_settings), base_url=STORE_TEST_URL)

    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_admin_routes_are_absent_from_openapi_when_disabled(
    offline_settings_admin_disabled: Settings,
) -> None:
    paths = create_app(offline_settings_admin_disabled).openapi()["paths"]

    assert not [path for path in paths if path.startswith("/admin")]


# Feature 12: passwords go in, never come out


def _refs(value: Any) -> set[str]:
    """Every component a schema fragment refers to, directly."""
    found: set[str] = set()
    if isinstance(value, dict):
        ref = value.get("$ref")
        if isinstance(ref, str):
            found.add(ref.rsplit("/", 1)[-1])
        for item in value.values():
            found |= _refs(item)
    elif isinstance(value, list):
        for item in value:
            found |= _refs(item)
    return found


def _response_components(openapi: dict[str, Any]) -> set[str]:
    """Every component reachable from any documented response."""
    components: dict[str, Any] = openapi["components"]["schemas"]
    pending = {
        name
        for path in openapi["paths"].values()
        for operation in path.values()
        for response in operation.get("responses", {}).values()
        for name in _refs(response)
    }
    reached: set[str] = set()
    while pending:
        name = pending.pop()
        if name in reached or name not in components:
            continue
        reached.add(name)
        pending |= _refs(components[name]) - reached
    return reached


def _property_names(schema: Any) -> set[str]:
    names: set[str] = set()
    if isinstance(schema, dict):
        names |= set(schema.get("properties", {}))
        for item in schema.values():
            names |= _property_names(item)
    elif isinstance(schema, list):
        for item in schema:
            names |= _property_names(item)
    return names


def test_openapi_never_mentions_a_password_hash(openapi: dict[str, Any]) -> None:
    assert "password_hash" not in json.dumps(openapi)


def test_no_response_schema_has_a_password_field(openapi: dict[str, Any]) -> None:
    components = openapi["components"]["schemas"]

    leaking = {
        name
        for name in _response_components(openapi)
        if {"password", "password_hash"} & _property_names(components[name])
    }

    assert leaking == set()


def test_no_inline_response_schema_has_a_password_field(openapi: dict[str, Any]) -> None:
    for path, operations in openapi["paths"].items():
        for method, operation in operations.items():
            for status, response in operation.get("responses", {}).items():
                names = _property_names(response)
                assert "password" not in names, (method, path, status)


@pytest.mark.parametrize("model", ["FixtureCustomer", "FixtureStaff"])
def test_fixture_passwords_are_write_only_secrets(openapi: dict[str, Any], model: str) -> None:
    password = _component(openapi, model)["properties"]["password"]

    assert '"writeOnly": true' in json.dumps(password), password
    assert '"format": "password"' in json.dumps(password), password


def test_a_fixture_customer_password_is_optional(openapi: dict[str, Any]) -> None:
    assert "password" not in _component(openapi, "FixtureCustomer").get("required", [])


def test_a_fixture_staff_password_is_required(openapi: dict[str, Any]) -> None:
    assert "password" in _component(openapi, "FixtureStaff")["required"]


def test_verified_account_roles_are_customer_or_staff(openapi: dict[str, Any]) -> None:
    role = _component(openapi, "VerifiedAccountOut")["properties"]["role"]

    assert sorted(role["enum"]) == ["customer", "staff"]


def test_credentials_are_bounded(openapi: dict[str, Any]) -> None:
    properties = _component(openapi, "CredentialsIn")["properties"]

    assert (properties["email"]["minLength"], properties["email"]["maxLength"]) == (1, 320)
    assert (properties["password"]["minLength"], properties["password"]["maxLength"]) == (1, 128)
