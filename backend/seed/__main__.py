"""Seed the store database: `python -m backend.seed [--if-empty]`.

The container runs this with --if-empty on every start, so a restart keeps whatever the
store holds and only a fresh database is seeded.
"""

import argparse
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.config import load_settings
from backend.db import make_engine
from backend.models import Customer
from backend.seed.generate import build_seed_fixture
from backend.services.fixtures import load_fixture


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replace the store's data with the seed data.")
    parser.add_argument(
        "--if-empty",
        action="store_true",
        help="do nothing if the store already has customers",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    engine = make_engine(load_settings().database_url)
    try:
        with Session(engine) as session:
            if args.if_empty and session.scalar(select(func.count()).select_from(Customer)):
                print("Store already has data; not seeding.")
                return
            result = load_fixture(session, build_seed_fixture(datetime.now(UTC)))
            session.commit()
        print(f"Seeded the store: {result.model_dump()}")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
