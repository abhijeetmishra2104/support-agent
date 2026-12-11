"""The agent's liveness check answers without a database."""

from fastapi.testclient import TestClient

from agent.api import create_app
from agent.config import AgentSettings
from agent.db import make_engine, make_sessionmaker
from agent.service import AgentService
from tests.agent_fakes import FAKE_MODEL, ScriptedModel, default_store, store_client
from tests.conftest import UNREACHABLE_DATABASE_URL


def test_health_answers_when_the_database_is_unreachable() -> None:
    settings = AgentSettings(
        database_url=UNREACHABLE_DATABASE_URL,
        backend_url="http://store.test",
        agent_model=FAKE_MODEL,
        openai_api_key="test-key-not-real",
    )
    engine = make_engine(UNREACHABLE_DATABASE_URL)
    service = AgentService(
        sessions=make_sessionmaker(engine),
        model=ScriptedModel(),
        store=store_client(default_store().transport),
    )

    with TestClient(create_app(settings, service=service), base_url="http://localhost") as client:
        response = client.get("/health")

    engine.dispose()
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
