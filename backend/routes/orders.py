from fastapi import APIRouter

from backend.routes import SessionDep
from backend.schemas.common import AddressIn, DbId, error_responses
from backend.schemas.orders import OrderDetail
from backend.schemas.refunds import RefundCreate, RefundOut
from backend.services import orders, refunds

router = APIRouter(prefix="/orders", tags=["orders"])


@router.get("/{order_id}", responses=error_responses(404, 422))
def get_order(order_id: DbId, session: SessionDep) -> OrderDetail:
    """The order with items, status, dates, shipping address, total and refunded amount."""
    return OrderDetail.model_validate(orders.get_order(session, order_id))


@router.post("/{order_id}/refunds", status_code=201, responses=error_responses(404, 409, 422))
def create_refund(order_id: DbId, body: RefundCreate, session: SessionDep) -> RefundOut:
    """Refund part or all of what was paid. 409 if it would exceed what is left to refund, or
    the limits that an agent refund carries. The same request sent again with the same
    idempotency_key returns the original refund; a key used for anything else is a 409."""
    refund = refunds.create_refund(session, order_id, body)
    session.commit()
    return RefundOut.model_validate(refund)


@router.patch("/{order_id}/shipping-address", responses=error_responses(404, 409, 422))
def change_shipping_address(order_id: DbId, body: AddressIn, session: SessionDep) -> OrderDetail:
    """Change where the order ships. 409 once it has shipped, or if it is cancelled."""
    order = orders.change_shipping_address(session, order_id, body)
    session.commit()
    return OrderDetail.model_validate(order)
