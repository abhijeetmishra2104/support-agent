"""`GET /health` is a liveness check (AC1). The compose part of AC1 is checked by hand."""

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from tests.conftest import STORE_TEST_URL


def test_health_returns_200_with_status_ok(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_does_not_need_the_database(unreachable_database_url: str) -> None:
    app = create_app(Settings(database_url=unreachable_database_url, enable_admin_routes=False))

    response = TestClient(app, base_url=STORE_TEST_URL).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
