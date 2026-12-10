"""Engine, session factory and the per-request session dependency."""

from collections.abc import Iterator

from fastapi import Request
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import ExceptionContext, make_url
from sqlalchemy.orm import Session, sessionmaker


def make_engine(database_url: str) -> Engine:
    # create_engine is lazy: no connection is opened until the first query, so building
    # the app (and its OpenAPI schema) works without a database. Bound parameters carry
    # customer data (addresses, reasons, transcripts), so they are kept out of error
    # messages and logs.
    engine = create_engine(
        database_url,
        pool_pre_ping=True,
        hide_parameters=True,
        connect_args=utc_session_connect_args(database_url),
    )
    event.listen(engine, "handle_error", _withhold_server_message)
    return engine


def utc_session_connect_args(database_url: str) -> dict[str, str]:
    """Connection arguments that start every session in UTC.

    Fixture timestamps are validated to fit years 1 to 9999 in UTC, but psycopg converts a
    timestamptz into the session's time zone on read, so under a server or database
    default east of UTC the latest valid instant would land in year 10000 and fail to load.
    Sending the setting as a startup option overrides those defaults without an extra
    round trip. Options already in the URL are kept, because connect_args replaces them.
    """
    existing = make_url(database_url).query.get("options")
    if isinstance(existing, tuple):
        existing = " ".join(existing)
    pinned = "-c TimeZone=UTC"
    return {"options": f"{existing} {pinned}" if existing else pinned}


def _withhold_server_message(context: ExceptionContext) -> None:
    """Replace the text of errors Postgres reported with a description that quotes no data.

    hide_parameters only hides SQLAlchemy's own parameter list. Postgres quotes offending
    values in its messages ('invalid input syntax for type integer: "<value>"', and the
    DETAIL of a unique violation names the duplicate key), and that text would reach the
    log through the exception and its cause. The SQLSTATE and the schema names that
    Postgres reports are kept, because they are what a debugger needs.
    """
    original = context.original_exception
    sqlstate = getattr(original, "sqlstate", None)
    # Only server-reported errors are rewritten. Errors without a SQLSTATE pass through
    # unchanged: connection failures quote no row data, but psycopg's client-side
    # conversion errors can quote the value they failed to load or dump (for example a
    # timestamp outside the range Python can hold). With sessions pinned to UTC, valid
    # fixture timestamps no longer reach that path; other conversion failures still could.
    if sqlstate is None:
        return
    description = _describe_server_error(original, sqlstate)
    original.args = (description,)
    wrapped = context.sqlalchemy_exception
    if wrapped is not None:
        wrapped.args = (f"({type(original).__module__}.{type(original).__name__}) {description}",)


def _describe_server_error(error: BaseException, sqlstate: str) -> str:
    diag = getattr(error, "diag", None)
    names = {
        "table": getattr(diag, "table_name", None),
        "column": getattr(diag, "column_name", None),
        "constraint": getattr(diag, "constraint_name", None),
    }
    located = "".join(f", {kind} {name}" for kind, name in names.items() if name)
    return f"SQLSTATE {sqlstate}{located} (server message withheld: it can quote row data)"


def make_sessionmaker(engine: Engine) -> sessionmaker[Session]:
    # Write routes read the returned objects after commit; keeping them loaded avoids a
    # reload query per attribute.
    return sessionmaker(bind=engine, expire_on_commit=False)


def get_session(request: Request) -> Iterator[Session]:
    """Yield one session per request. It never commits: write routes commit explicitly."""
    factory: sessionmaker[Session] = request.app.state.sessionmaker
    with factory() as session:
        yield session
