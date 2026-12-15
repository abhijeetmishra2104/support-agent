"""The store's database engine never puts bound parameter values into error text.

Parameters carry customer data (addresses, refund reasons, transcripts). With them hidden,
a database error that reaches the log cannot leak that data. A logged error carries its
whole chain of causes, so the driver's own exception must not carry the value either.
"""

import traceback

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

from backend.config import Settings
from backend.main import create_app
from tests.conftest import STORE_TEST_URL

MARKER = "PARAM-MARKER-5d1e"
# Postgres's code for "invalid text representation", raised by the failing cast below.
INVALID_TEXT_SQLSTATE = "SQLSTATE 22P02"


@pytest.fixture
def database_error(test_db_url: str) -> DBAPIError:
    """The error the app's own engine raises when Postgres rejects a bound value."""
    app = create_app(Settings(database_url=test_db_url, enable_admin_routes=False))
    with TestClient(app, base_url=STORE_TEST_URL):
        engine = app.state.engine
        assert isinstance(engine, Engine)

        with pytest.raises(DBAPIError) as caught, engine.connect() as connection:
            connection.execute(text("SELECT CAST(:value AS integer)"), {"value": MARKER})
    return caught.value


def test_database_error_from_the_app_engine_does_not_contain_parameter_values(
    database_error: DBAPIError,
) -> None:
    assert MARKER not in str(database_error)


def test_database_error_traceback_with_its_causes_does_not_contain_parameter_values(
    database_error: DBAPIError,
) -> None:
    logged = "".join(traceback.format_exception(database_error))

    assert MARKER not in logged


def test_database_error_names_the_sqlstate_so_it_stays_diagnosable(
    database_error: DBAPIError,
) -> None:
    assert INVALID_TEXT_SQLSTATE in str(database_error)
