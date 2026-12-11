"""Engine and session factory for the agent database.

The same pattern as backend/db.py, copied rather than imported: the agent reaches the store
only over HTTP and must not depend on the backend package.
"""

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import ExceptionContext, make_url
from sqlalchemy.orm import Session, sessionmaker


def make_engine(database_url: str) -> Engine:
    # create_engine is lazy: no connection is opened until the first query, so building the
    # app works without a database. Bound parameters carry customer messages and model
    # output, so they are kept out of error messages and logs.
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

    psycopg converts a timestamptz into the session's time zone on read, so pinning UTC
    makes stored timestamps read back the same whatever the server or database default is.
    Sending the setting as a startup option costs no extra round trip. Options already in
    the URL are kept, because connect_args replaces them.
    """
    existing = make_url(database_url).query.get("options")
    if isinstance(existing, tuple):
        existing = " ".join(existing)
    pinned = "-c TimeZone=UTC"
    return {"options": f"{existing} {pinned}" if existing else pinned}


def _withhold_server_message(context: ExceptionContext) -> None:
    """Replace the text of errors Postgres reported with a description that quotes no data.

    hide_parameters only hides SQLAlchemy's own parameter list. Postgres quotes offending
    values in its messages (an invalid jsonb or integer literal, the key of a unique
    violation), and that text would reach the log through the exception and its cause. The
    SQLSTATE and the schema names Postgres reports are kept, because a debugger needs them.
    """
    original = context.original_exception
    sqlstate = getattr(original, "sqlstate", None)
    # Only server-reported errors are rewritten. Errors without a SQLSTATE pass through:
    # connection failures quote no row data.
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
    # Callers read the returned rows after commit; keeping them loaded avoids a reload query
    # per attribute.
    return sessionmaker(bind=engine, expire_on_commit=False)
