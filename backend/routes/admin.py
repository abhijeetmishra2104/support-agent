"""Reset and load the store's data. Registered only when ENABLE_ADMIN_ROUTES is "true"."""

from datetime import UTC, datetime

from fastapi import APIRouter, Request

from backend.routes import SessionDep
from backend.schemas.admin import AdminLoad, LoadResult
from backend.schemas.common import error_responses
from backend.seed.generate import build_seed_fixture
from backend.services.fixtures import load_fixture

router = APIRouter(prefix="/admin", tags=["admin"])


@router.post("/reset")
def reset_store(session: SessionDep, request: Request) -> LoadResult:
    """Replace all data with the seed data, dated relative to now. Clears injected faults."""
    result = load_fixture(session, build_seed_fixture(datetime.now(UTC)))
    session.commit()
    request.app.state.failing_write_orders = frozenset()
    return result


@router.post("/load", responses=error_responses(422))
def load_store(body: AdminLoad, session: SessionDep, request: Request) -> LoadResult:
    """Replace all data with the fixture. An invalid fixture is rejected before any write.

    `failing_write_orders` replaces any earlier list; leaving it out clears it.
    """
    result = load_fixture(session, body)
    session.commit()
    # Set only after the commit, so a failed load leaves the old faults with the old data.
    request.app.state.failing_write_orders = frozenset(body.failing_write_orders)
    return result
