from fastapi import APIRouter

from backend.schemas.health import HealthOut

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> HealthOut:
    """Liveness only: it does not touch the database."""
    return HealthOut(status="ok")
