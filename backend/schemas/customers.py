from datetime import datetime

from backend.schemas.common import AddressOut, OutputModel


class CustomerAddressOut(AddressOut):
    id: int


class CustomerOut(OutputModel):
    id: int
    name: str
    email: str
    created_at: datetime
    addresses: list[CustomerAddressOut]
