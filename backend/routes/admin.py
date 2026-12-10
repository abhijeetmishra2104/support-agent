"""Reset and load the store's data. Registered only when ENABLE_ADMIN_ROUTES is "true"."""

from datetime import UTC, datetime

from fastapi import APIRouter

from backend.routes import SessionDep
from backend.schemas.admin import LoadResult
from backend.schemas.common import error_responses
from backend.schemas.fixtures import StoreFixture
from backend.seed.generate import build_seed_fixture
from backend.services.fixtures import load_fixture

router = APIRouter(prefix="/admin", tags=["admin"])


@router.post("/reset")
def reset_store(session: SessionDep) -> LoadResult:
    """Replace all data with the seed data, dated relative to now."""
    result = load_fixture(session, build_seed_fixture(datetime.now(UTC)))
    session.commit()
    return result


@router.post("/load", responses=error_responses(422))
def load_store(body: StoreFixture, session: SessionDep) -> LoadResult:
    """Replace all data with the fixture. An invalid fixture is rejected before any write."""
    result = load_fixture(session, body)
    session.commit()
    return result
