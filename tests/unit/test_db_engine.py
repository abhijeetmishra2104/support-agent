"""The engine the store builds hides bound parameters from errors and logs."""

from backend.db import make_engine


def test_store_engine_hides_parameters(unreachable_database_url: str) -> None:
    engine = make_engine(unreachable_database_url)
    try:
        assert engine.hide_parameters is True
    finally:
        engine.dispose()
