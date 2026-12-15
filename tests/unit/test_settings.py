"""Settings come from the environment; admin routes are on only for exactly "true" (AC7)."""

import dataclasses

import pytest
from fastapi.testclient import TestClient

from backend.config import DEFAULT_DATABASE_URL, Settings, load_settings
from backend.main import create_app
from tests.conftest import STORE_TEST_URL
from tests.integration.factories import assert_error


def test_default_database_url_points_at_the_local_store_database() -> None:
    assert DEFAULT_DATABASE_URL == "postgresql+psycopg://store:store@localhost:5432/store"


def test_database_url_defaults_when_env_is_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STORE_DATABASE_URL", raising=False)

    assert load_settings().database_url == DEFAULT_DATABASE_URL


def test_database_url_comes_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "postgresql+psycopg://user:pw@db.internal:5433/elsewhere"
    monkeypatch.setenv("STORE_DATABASE_URL", url)

    assert load_settings().database_url == url


def test_admin_routes_are_enabled_by_exact_true(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENABLE_ADMIN_ROUTES", "true")

    assert load_settings().enable_admin_routes is True


@pytest.mark.parametrize("value", ["True", "TRUE", "1", "yes", "on", "false", "", " true", "true "])
def test_admin_routes_are_disabled_for_any_value_other_than_true(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("ENABLE_ADMIN_ROUTES", value)

    assert load_settings().enable_admin_routes is False


def test_admin_routes_are_disabled_when_env_is_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENABLE_ADMIN_ROUTES", raising=False)

    assert load_settings().enable_admin_routes is False


def test_settings_cannot_be_changed_after_creation() -> None:
    settings = Settings(database_url="postgresql+psycopg://x/y", enable_admin_routes=False)

    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.enable_admin_routes = True  # type: ignore[misc]


def test_app_built_from_env_hides_admin_routes_by_default(
    monkeypatch: pytest.MonkeyPatch, unreachable_database_url: str
) -> None:
    monkeypatch.setenv("STORE_DATABASE_URL", unreachable_database_url)
    monkeypatch.delenv("ENABLE_ADMIN_ROUTES", raising=False)
    app = create_app()

    response = TestClient(app, base_url=STORE_TEST_URL).post("/admin/reset")

    assert_error(response, 404, "not_found")
    assert "/admin/reset" not in app.openapi()["paths"]


def test_app_built_from_env_exposes_admin_routes_when_true(
    monkeypatch: pytest.MonkeyPatch, unreachable_database_url: str
) -> None:
    monkeypatch.setenv("STORE_DATABASE_URL", unreachable_database_url)
    monkeypatch.setenv("ENABLE_ADMIN_ROUTES", "true")

    paths = create_app().openapi()["paths"]

    assert "/admin/reset" in paths
    assert "/admin/load" in paths


# The web UI's origin (feature 07): read from WEB_ORIGIN, checked, unset by default

WEB_ORIGIN = "http://localhost:5173"


def test_web_origin_defaults_to_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WEB_ORIGIN", raising=False)

    assert load_settings().web_origin is None


def test_web_origin_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEB_ORIGIN", WEB_ORIGIN)

    assert load_settings().web_origin == WEB_ORIGIN


@pytest.mark.parametrize("value", ["", "   "], ids=["empty", "blank"])
def test_an_empty_web_origin_counts_as_unset(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("WEB_ORIGIN", value)

    assert load_settings().web_origin is None


def test_settings_built_without_a_web_origin_have_none() -> None:
    settings = Settings(database_url="postgresql+psycopg://x/y", enable_admin_routes=False)

    assert settings.web_origin is None


@pytest.mark.parametrize(
    "value",
    ["*", "http://a.example,http://b.example", "localhost:5173", "http://pw-6612@host.example"],
    ids=["wildcard", "comma-list", "no-scheme", "userinfo"],
)
def test_an_invalid_web_origin_refuses_to_start_without_echoing_it(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    from backend.config import ConfigError

    monkeypatch.setenv("WEB_ORIGIN", value)

    with pytest.raises(ConfigError) as raised:
        load_settings()

    assert "WEB_ORIGIN" in str(raised.value)
    assert "6612" not in str(raised.value)
