from datetime import datetime

from backend.schemas.common import AddressOut, OutputModel


class CustomerAddressOut(AddressOut):
    id: int


class CustomerListItem(OutputModel):
    """One entry in the customer picker: no email or addresses, which the picker never shows."""

    id: int
    name: str


class CustomerOut(OutputModel):
    id: int
    name: str
    email: str
    created_at: datetime
    addresses: list[CustomerAddressOut]
