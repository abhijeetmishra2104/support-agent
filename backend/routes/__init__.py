"""HTTP routes. Each one validates input, calls a service, commits if it wrote, and returns."""

from typing import Annotated

from fastapi import Depends
from sqlalchemy.orm import Session

from backend.db import get_session

SessionDep = Annotated[Session, Depends(get_session)]
