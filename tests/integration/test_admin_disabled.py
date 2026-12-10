"""Admin routes return 404 unless `ENABLE_ADMIN_ROUTES` is exactly "true" (AC7).

The env-var parsing itself is covered in `tests/unit/test_settings.py`.
"""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from tests.integration.factories import (
    STORE_TABLES,
    FixtureBuilder,
    assert_error,
    count_rows,
    load,
)

ADMIN_PATHS = ["/admin/reset", "/admin/load"]


@pytest.mark.parametrize("path", ADMIN_PATHS)
def test_admin_route_returns_404_not_found_when_disabled(
    client_admin_disabled: TestClient, path: str
) -> None:
    assert_error(client_admin_disabled.post(path, json={}), 404, "not_found")


@pytest.mark.parametrize("method", ["GET", "PUT", "DELETE"])
@pytest.mark.parametrize("path", ADMIN_PATHS)
def test_admin_paths_return_404_for_any_method_when_disabled(
    client_admin_disabled: TestClient, path: str, method: str
) -> None:
    # 405 would reveal that the route exists.
    assert_error(client_admin_disabled.request(method, path), 404, "not_found")


def test_disabled_reset_does_not_touch_the_data(
    client: TestClient, client_admin_disabled: TestClient, migrated_engine: Engine
) -> None:
    load(client, FixtureBuilder().customer(77).order(7001, 77).build())
    before = {table: count_rows(migrated_engine, table) for table in STORE_TABLES}

    client_admin_disabled.post("/admin/reset")

    assert {table: count_rows(migrated_engine, table) for table in STORE_TABLES} == before
    assert client_admin_disabled.get("/customers/77").status_code == 200


def test_disabled_load_does_not_touch_the_data(
    client: TestClient, client_admin_disabled: TestClient
) -> None:
    load(client, FixtureBuilder().customer(77).build())

    client_admin_disabled.post("/admin/load", json={})

    assert client_admin_disabled.get("/customers/77").status_code == 200


def test_admin_routes_are_absent_from_openapi_when_disabled(
    client_admin_disabled: TestClient,
) -> None:
    paths = client_admin_disabled.get("/openapi.json").json()["paths"]

    assert [path for path in paths if path.startswith("/admin")] == []


def test_admin_routes_are_present_in_openapi_when_enabled(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]

    assert set(ADMIN_PATHS) <= set(paths)


def test_store_routes_still_work_when_admin_is_disabled(
    client: TestClient, client_admin_disabled: TestClient
) -> None:
    load(client, FixtureBuilder().customer(1).build())

    assert client_admin_disabled.get("/health").status_code == 200
    assert client_admin_disabled.get("/customers/1").status_code == 200
