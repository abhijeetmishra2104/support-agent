"""Application factory for the mock store API."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import Settings, load_settings
from backend.db import make_engine, make_sessionmaker
from backend.errors import register_error_handlers
from backend.faults import WriteFaults
from backend.routes import admin, customers, health, orders, tickets


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield
    app.state.engine.dispose()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the app. No database connection is opened until a route needs one."""
    settings = settings or load_settings()
    app = FastAPI(
        title="Mock store API",
        version="0.1.0",
        description="The online store the support agent acts on.",
        lifespan=_lifespan,
    )
    engine = make_engine(settings.database_url)
    app.state.settings = settings
    app.state.engine = engine
    app.state.sessionmaker = make_sessionmaker(engine)
    # Orders whose writes WriteFaults fails; set by /admin/load, cleared by /admin/reset.
    app.state.failing_write_orders = frozenset()
    register_error_handlers(app)
    for router in (health.router, customers.router, orders.router, tickets.router):
        app.include_router(router)
    # Not registering the admin router (rather than guarding it) means a disabled route
    # is indistinguishable from one that never existed: 404 for every method, and absent
    # from the OpenAPI schema.
    if settings.enable_admin_routes:
        app.include_router(admin.router)
        # Same reasoning: without admin routes the store has no way to fail writes on
        # purpose, even if the in-memory list were somehow set.
        app.add_middleware(WriteFaults)
    _allow_web_origin(app, settings.web_origin)
    return app


def _allow_web_origin(app: FastAPI, web_origin: str | None) -> None:
    """Let the web UI, and only it, call the store from a browser.

    Added last so it is the outermost middleware: error responses and WriteFaults'
    injected failures still carry the allow-origin header, so the console can read them.
    Only the methods and header the UI uses; no credentials, since the store has none.
    """
    if web_origin is None:
        return
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[web_origin],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        allow_credentials=False,
        max_age=600,
    )
