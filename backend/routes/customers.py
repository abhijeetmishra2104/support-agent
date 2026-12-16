from fastapi import APIRouter

from backend.routes import SessionDep
from backend.schemas.common import DbId, error_responses
from backend.schemas.customers import CustomerListItem, CustomerOut
from backend.schemas.orders import OrderSummary
from backend.schemas.refunds import RefundOut
from backend.services import customers

router = APIRouter(prefix="/customers", tags=["customers"])


@router.get("")
def list_customers(session: SessionDep) -> list[CustomerListItem]:
    """Every customer's id and name, ordered by id, for the web UI's customer picker."""
    return [CustomerListItem.model_validate(c) for c in customers.list_customers(session)]


@router.get("/{customer_id}", responses=error_responses(404, 422))
def get_customer(customer_id: DbId, session: SessionDep) -> CustomerOut:
    """The customer's profile and address book."""
    return CustomerOut.model_validate(customers.get_customer(session, customer_id))


@router.get("/{customer_id}/orders", responses=error_responses(404, 422))
def list_customer_orders(customer_id: DbId, session: SessionDep) -> list[OrderSummary]:
    """The customer's orders, newest first."""
    orders = customers.list_orders(session, customer_id)
    return [OrderSummary.model_validate(order) for order in orders]


@router.get("/{customer_id}/refunds", responses=error_responses(404, 422))
def list_customer_refunds(customer_id: DbId, session: SessionDep) -> list[RefundOut]:
    """Refunds on any of the customer's orders, newest first, with dates and approver."""
    refunds = customers.list_refunds(session, customer_id)
    return [RefundOut.model_validate(refund) for refund in refunds]
