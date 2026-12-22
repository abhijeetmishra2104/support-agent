"""Application factory for the mock store API."""

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend.config import Settings, check_admin_routes, load_settings
from backend.db import make_engine, make_sessionmaker
from backend.errors import register_error_handlers
from backend.faults import WriteFaults
from backend.origin import OriginCheck
from backend.passwords import prepare_dummy_hash
from backend.routes import admin, auth, customers, health, orders, tickets
from backend.schemas.common import error_responses
from backend.service_token import ServiceTokenCheck

# Host names the store answers to, any port: local use and the compose service name the
# agent calls it by.
DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = ("localhost", "127.0.0.1", "backend")


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Before serving, so the first sign-in with an unknown email takes no longer than any
    # other failed one; built lazily, its extra hash would show that the email is unknown.
    prepare_dummy_hash()
    yield
    app.state.engine.dispose()


def create_app(
    settings: Settings | None = None, *, allowed_hosts: Sequence[str] | None = None
) -> FastAPI:
    """Build the app. No database connection is opened until a route needs one.

    `allowed_hosts` replaces the Host check's list; None means the defaults plus the
    settings' ALLOWED_HOSTS."""
    settings = settings or load_settings()
    check_admin_routes(enabled=settings.enable_admin_routes, production=settings.production)
    # Production publishes no map of the API: only the agent calls the store, and it
    # needs none. Development keeps the docs for exploring the routes.
    docs_off = settings.production
    app = FastAPI(
        title="Mock store API",
        version="0.1.0",
        description="The online store the support agent acts on.",
        lifespan=_lifespan,
        docs_url=None if docs_off else "/docs",
        redoc_url=None if docs_off else "/redoc",
        openapi_url=None if docs_off else "/openapi.json",
    )
    engine = make_engine(settings.database_url)
    app.state.settings = settings
    app.state.engine = engine
    app.state.sessionmaker = make_sessionmaker(engine)
    # Orders whose writes WriteFaults fails; set by /admin/load, cleared by /admin/reset.
    app.state.failing_write_orders = frozenset()
    register_error_handlers(app)
    app.include_router(health.router)
    # Every data route needs the service token (see ServiceTokenCheck), so each documents
    # the 401 a caller without it gets.
    for router in (customers.router, orders.router, tickets.router, auth.router):
        app.include_router(router, responses=error_responses(401))
    # Not registering the admin router (rather than guarding it) means a disabled route
    # is indistinguishable from one that never existed: 404 for every method, and absent
    # from the OpenAPI schema.
    if settings.enable_admin_routes:
        app.include_router(admin.router)
        # Same reasoning: without admin routes the store has no way to fail writes on
        # purpose, even if the in-memory list were somehow set.
        app.add_middleware(WriteFaults)
    _allow_web_origin(app, settings.web_origin)
    # Just inside the origin check and outside CORS: only the agent may use the store's
    # data routes, so a request without the token is refused before CORS, WriteFaults or
    # any route sees it. Its 401 carries no CORS headers: no page may read store data.
    app.add_middleware(ServiceTokenCheck, token=settings.service_token, docs_open=not docs_off)
    # Just inside the Host check: a write from another site's page is refused before the
    # token check, CORS, WriteFaults or any route sees it.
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

    The web UI calls the store for its health check alone: customer data, orders and the
    console's tickets all go through the agent, which checks the session. So only GET, with
    no extra request headers (the service token can never be sent from a page) and no
    credentials. Added after every other middleware but the token, origin and Host checks,
    so error responses from inside still carry the allow-origin header.
    """
    if web_origin is None:
        return
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[web_origin],
        allow_methods=["GET"],
        allow_headers=[],
        allow_credentials=False,
        max_age=600,
    )
