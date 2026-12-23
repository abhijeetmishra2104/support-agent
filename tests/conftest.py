"""Fixtures shared by unit and integration tests. Nothing here touches a database."""

from datetime import UTC, datetime

import pytest

from backend.config import Settings

# Helpers in factories.py use plain asserts; register them before any test imports the
# module so failures show the compared values instead of a bare AssertionError.
pytest.register_assert_rewrite("tests.integration.factories")

# Port 1 on loopback refuses connections at once, so code that touches the database
# when it should not fails fast instead of hanging. The password is a marker that
# tests look for in error bodies; it is not a real credential.
UNREACHABLE_DATABASE_URL = "postgresql+psycopg://nobody:not-a-secret@127.0.0.1:1/unreachable"

# The store answers only Host headers it knows (a defence against DNS rebinding), and
# TestClient's default host, "testserver", is not one of them. Store test clients use this.
STORE_TEST_URL = "http://localhost"

# The store's service token in tests (feature 12). Deliberately not the dev default, so a
# test passing proves the app uses the token it was given rather than a built-in one.
STORE_TEST_SERVICE_TOKEN = "store-test-service-token-0123456789abcdef"  # gitleaks:allow


def store_auth_headers(token: str = STORE_TEST_SERVICE_TOKEN) -> dict[str, str]:
    """The header the agent sends on every store call."""
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def fixed_now() -> datetime:
    return datetime(2026, 6, 15, 12, 0, 0, tzinfo=UTC)


@pytest.fixture
def unreachable_database_url() -> str:
    return UNREACHABLE_DATABASE_URL


@pytest.fixture
def offline_settings() -> Settings:
    """Settings for building an app whose OpenAPI and routing can be inspected without Postgres."""
    return Settings(
        database_url=UNREACHABLE_DATABASE_URL,
        enable_admin_routes=True,
        service_token=STORE_TEST_SERVICE_TOKEN,
    )


@pytest.fixture
def offline_settings_admin_disabled() -> Settings:
    return Settings(
        database_url=UNREACHABLE_DATABASE_URL,
        enable_admin_routes=False,
        service_token=STORE_TEST_SERVICE_TOKEN,
    )
