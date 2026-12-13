"""Every SQL statement the memory system runs, and nothing else.

Each statement names the customer in its own WHERE clause. The caller passes a customer id,
never a bare memory id, so no code path can read, change or delete another customer's
memory by asking for the right id: a query for customer 1 with customer 2's memory id finds
nothing. The isolation tests seed two customers with near-identical memories to prove it.

The functions take an open session and never commit: the caller decides what one
transaction holds (an update inserts the new memory and retires the old one together).
"""

from collections.abc import Sequence
from typing import cast

from sqlalchemy import delete, exists, func, insert, or_, select, text, update
from sqlalchemy.orm import Session

from agent.memory.models import MemoryRow
from agent.memory.types import Memory, MemoryStatus, MemoryType

ACTIVE: MemoryStatus = "active"
SUPERSEDED: MemoryStatus = "superseded"
# The bulk UPDATE and DELETE statements need not refresh ORM objects: none are kept in the
# session between statements, since every read is turned into a plain `Memory` at once.
_NO_SESSION_SYNC = {"synchronize_session": False}


def insert_memory(
    session: Session,
    *,
    customer_id: int,
    memory_type: MemoryType,
    memory_text: str,
    embedding: Sequence[float],
    source_conversation_id: int | None,
) -> Memory:
    """Add one active memory; it is returned with its id and the database's timestamp."""
    row = session.scalars(
        insert(MemoryRow)
        .values(
            customer_id=customer_id,
            type=memory_type,
            text=memory_text,
            embedding=list(embedding),
            source_conversation_id=source_conversation_id,
            status=ACTIVE,
        )
        .returning(MemoryRow)
    ).one()
    return to_memory(row)


def supersede(session: Session, *, customer_id: int, old_id: int, new_id: int) -> bool:
    """Retire `old_id` in favour of `new_id`. False when it is not this customer's active
    memory any more (deleted or replaced since it was read), so the caller can undo."""
    result = session.execute(
        update(MemoryRow)
        .where(
            MemoryRow.id == old_id,
            MemoryRow.customer_id == customer_id,
            MemoryRow.status == ACTIVE,
        )
        .values(status=SUPERSEDED, superseded_by=new_id)
        .returning(MemoryRow.id),
        execution_options=_NO_SESSION_SYNC,
    )
    return result.first() is not None


def has_active(session: Session, customer_id: int) -> bool:
    """Whether the customer has any active memory: lets recall skip the embedding call and
    a turn know whether there are notes to search."""
    query = select(exists().where(MemoryRow.customer_id == customer_id, MemoryRow.status == ACTIVE))
    return bool(session.scalar(query))


def has_identical_active(session: Session, customer_id: int, memory_text: str) -> bool:
    """Whether the customer already has an active memory with exactly this text."""
    query = select(
        exists().where(
            MemoryRow.customer_id == customer_id,
            MemoryRow.status == ACTIVE,
            MemoryRow.text == memory_text,
        )
    )
    return bool(session.scalar(query))


def count_active(session: Session, customer_id: int) -> int:
    """How many active memories the customer has; superseded ones do not count."""
    query = select(func.count()).where(
        MemoryRow.customer_id == customer_id, MemoryRow.status == ACTIVE
    )
    return int(session.scalar(query) or 0)


def neighbours(
    session: Session, customer_id: int, embedding: Sequence[float], limit: int
) -> list[tuple[Memory, float]]:
    """The customer's active memories closest to `embedding`, closest first, with their
    cosine distance: what a new memory might repeat or correct."""
    return _nearest(session, customer_id, embedding, limit)


def candidates(
    session: Session, customer_id: int, embedding: Sequence[float], limit: int
) -> list[tuple[Memory, float]]:
    """The customer's active memories closest to a recall query, for ranking."""
    return _nearest(session, customer_id, embedding, limit)


def _nearest(
    session: Session, customer_id: int, embedding: Sequence[float], limit: int
) -> list[tuple[Memory, float]]:
    # The HNSW index walks the whole table's graph and filters afterwards. Without an
    # iterative scan it stops after `hnsw.ef_search` (40) entries, so a customer whose
    # memories sit far from the query in a large table would get fewer than `limit` rows,
    # or none. `strict_order` keeps scanning until enough rows pass the customer filter and
    # still returns them in exact distance order. SET LOCAL ends with the transaction.
    session.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))
    distance = MemoryRow.embedding.cosine_distance(list(embedding)).label("distance")
    # Ordered by distance alone: a second sort key would stop Postgres using the index.
    query = (
        select(MemoryRow, distance)
        .where(MemoryRow.customer_id == customer_id, MemoryRow.status == ACTIVE)
        .order_by(distance)
        .limit(limit)
    )
    return [(to_memory(row), float(dist)) for row, dist in session.execute(query).all()]


def list_active(
    session: Session, customer_id: int, ids: Sequence[int] | None = None
) -> list[Memory]:
    """The customer's active memories, newest first; only `ids` among them when given.

    An id that is someone else's, superseded or deleted is simply not returned.
    """
    query = select(MemoryRow).where(
        MemoryRow.customer_id == customer_id, MemoryRow.status == ACTIVE
    )
    if ids is not None:
        query = query.where(MemoryRow.id.in_(list(ids)))
    query = query.order_by(MemoryRow.created_at.desc(), MemoryRow.id.desc())
    return [to_memory(row) for row in session.scalars(query)]


def delete_one(session: Session, customer_id: int, memory_id: int) -> int:
    """Delete one of the customer's memories and the older versions it replaced.

    Forgetting "lives in Berlin" also removes the superseded "lives in Pune" behind it:
    the customer asked to forget the fact, not only its latest wording. The chain is
    followed through `superseded_by` by a recursive query, and both the walk and the delete
    name the customer, so a row of another customer is never reached even if it pointed at
    this one. Returns the rows deleted, the whole chain counted; 0 when the id is not this
    customer's.
    """
    chain = (
        select(MemoryRow.id)
        .where(MemoryRow.id == memory_id, MemoryRow.customer_id == customer_id)
        .cte("chain", recursive=True)
    )
    older = (
        select(MemoryRow.id)
        .join(chain, MemoryRow.superseded_by == chain.c.id)
        .where(MemoryRow.customer_id == customer_id)
    )
    chain = chain.union(older)
    deleted = session.scalars(
        delete(MemoryRow)
        .where(MemoryRow.customer_id == customer_id, MemoryRow.id.in_(select(chain.c.id)))
        .returning(MemoryRow.id),
        execution_options=_NO_SESSION_SYNC,
    ).all()
    return len(deleted)


def undo(session: Session, customer_id: int, memory_ids: Sequence[int]) -> int:
    """Delete exactly these memories of the customer, and make active again the memory
    each of them directly replaced: what an extraction saved is taken back as if it had
    never run. Older versions further down a chain stay as they are, and no chain is
    deleted. Returns the rows deleted.

    The reactivation runs first, since deleting a row clears `superseded_by` on the row it
    replaced. A row in `memory_ids` is never reactivated, so undoing an addition and the
    update that replaced it together removes both. A listed row brings its predecessor
    back only when it is still active or was replaced by another listed row: an extraction
    that replaced Pune with Berlin and then Berlin with London is undone as a whole, and
    Pune returns. A listed row replaced since by a memory not in the list does not: that
    newer one is the current fact, and reviving the older one would leave two active
    versions of it.

    One rare case is not covered. If another extraction of the same customer replaced the
    last listed row of a chain (London by Paris) before this undo, Berlin still counts as
    undone because London replaced it, so Pune comes back while Paris stays active: two
    active versions of one fact. It needs two extractions of one customer overlapping a
    forget; the next correction or forget settles it.
    """
    ids = list(memory_ids)
    if not ids:
        return 0
    undone = select(MemoryRow.id).where(
        MemoryRow.customer_id == customer_id,
        MemoryRow.id.in_(ids),
        or_(MemoryRow.status == ACTIVE, MemoryRow.superseded_by.in_(ids)),
    )
    session.execute(
        update(MemoryRow)
        .where(
            MemoryRow.customer_id == customer_id,
            MemoryRow.status == SUPERSEDED,
            MemoryRow.superseded_by.in_(undone),
            MemoryRow.id.not_in(ids),
        )
        .values(status=ACTIVE, superseded_by=None),
        execution_options=_NO_SESSION_SYNC,
    )
    deleted = session.scalars(
        delete(MemoryRow)
        .where(MemoryRow.customer_id == customer_id, MemoryRow.id.in_(ids))
        .returning(MemoryRow.id),
        execution_options=_NO_SESSION_SYNC,
    ).all()
    return len(deleted)


def rows_from_conversation(
    session: Session, customer_id: int, conversation_id: int
) -> list[Memory]:
    """Every memory of the customer saved from this conversation, superseded ones
    included, oldest first: what an extraction of it saved, even when it failed before it
    could say."""
    query = (
        select(MemoryRow)
        .where(
            MemoryRow.customer_id == customer_id,
            MemoryRow.source_conversation_id == conversation_id,
        )
        .order_by(MemoryRow.id)
    )
    return [to_memory(row) for row in session.scalars(query)]


def delete_all(session: Session, customer_id: int) -> int:
    """Delete every memory of the customer, superseded ones included; the rows deleted."""
    deleted = session.scalars(
        delete(MemoryRow).where(MemoryRow.customer_id == customer_id).returning(MemoryRow.id),
        execution_options=_NO_SESSION_SYNC,
    ).all()
    return len(deleted)


def to_memory(row: MemoryRow) -> Memory:
    # The table's check constraints hold type and status to these literals.
    return Memory(
        id=row.id,
        customer_id=row.customer_id,
        type=cast(MemoryType, row.type),
        text=row.text,
        source_conversation_id=row.source_conversation_id,
        created_at=row.created_at,
        status=cast(MemoryStatus, row.status),
        superseded_by=row.superseded_by,
    )
