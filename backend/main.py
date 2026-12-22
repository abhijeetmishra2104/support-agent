"""Application factory for the mock store API."""

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend.config import Settings, load_settings
from backend.db import make_engine, make_sessionmaker
from backend.errors import register_error_handlers
from backend.faults import WriteFaults
from backend.origin import OriginCheck
from backend.routes import admin, auth, customers, health, orders, tickets

# Host names the store answers to, any port: local use and the compose service name the
# agent calls it by.
DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = ("localhost", "127.0.0.1", "backend")


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield
    app.state.engine.dispose()


def create_app(
    settings: Settings | None = None, *, allowed_hosts: Sequence[str] | None = None
) -> FastAPI:
    """Build the app. No database connection is opened until a route needs one.

    `allowed_hosts` replaces the Host check's list; None means the defaults plus the
    settings' ALLOWED_HOSTS."""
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
    for router in (health.router, customers.router, orders.router, tickets.router, auth.router):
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
    # Just inside the Host check and outside CORS: a write from another site's page is
    # refused before CORS, WriteFaults or any route sees it.
    app.add_middleware(OriginCheck, web_origin=settings.web_origin)
    # Outermost: a page on another domain re-pointed at 127.0.0.1 (DNS rebinding) is
    # same-origin with the store and needs no CORS to read it, but its requests carry its
    # own Host, so they are refused before anything else runs.
    if allowed_hosts is None:
        allowed_hosts = (*DEFAULT_ALLOWED_HOSTS, *settings.allowed_hosts)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))
    return app


def _allow_web_origin(app: FastAPI, web_origin: str | None) -> None:
    """Let the web UI, and only it, call the store from a browser.

    Added after every other middleware but the origin and Host checks, so it wraps the
    app: error responses and WriteFaults' injected failures still carry the allow-origin
    header, so the console can read them. The origin check's 403 does not need it: only a
    foreign page gets one, and that page may not read it anyway.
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
