"""Declarative base shared by every store table."""

from sqlalchemy import MetaData
from sqlalchemy.orm import DeclarativeBase

# Fixed constraint names make the hand-written migration and the models agree. Alembic's
# compare_metadata checks indexes, unique and foreign keys but not CHECK constraints,
# so the migration tests compare CHECK names and expressions separately. The convention
# also applies inside migrations, so a migration that spells out a full CHECK name must
# wrap it in op.f() or the "ck_<table>_" prefix is added twice.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)
