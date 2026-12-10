"""The store's database engine never puts bound parameter values into error text.

Parameters carry customer data (addresses, refund reasons, transcripts). With them hidden,
a database error that reaches the log cannot leak that data.
"""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

from backend.config import Settings
from backend.main import create_app

MARKER = "PARAM-MARKER-5d1e"


def test_database_error_from_the_app_engine_does_not_contain_parameter_values(
    test_db_url: str,
) -> None:
    app = create_app(Settings(database_url=test_db_url, enable_admin_routes=False))
    with TestClient(app):
        engine = app.state.engine
        assert isinstance(engine, Engine)

        with pytest.raises(DBAPIError) as caught, engine.connect() as connection:
            connection.execute(text("SELECT CAST(:value AS integer)"), {"value": MARKER})

    assert MARKER not in str(caught.value)
