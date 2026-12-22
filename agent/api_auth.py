"""Signing in and out of the agent API, for customers and for staff.

The store checks the email and password (it keeps the accounts and their Argon2id hashes);
the agent keeps the session, as a signed cookie of the role's own name. A wrong email, a
wrong password and an account without a password all get one identical 401 with no cookie.
Both sign-ins share one per-address rate limit, counted before the body is read, so
guessing passwords costs the same whichever form is used.

Signing out clears only that role's cookie and always answers 204, signed in or not.
"""

from typing import Any

from fastapi import APIRouter, Depends, Request, Response

from agent.auth import (
    Role,
    SessionSigner,
    SessionUser,
    clear_session_cookie,
    set_session_cookie,
    signed_in,
)
from agent.deps import ServiceDep, rate_limit
from agent.schemas import AccountOut, ErrorBody, LoginIn, MeOut

router = APIRouter(prefix="/auth", tags=["auth"])


def _errors(*statuses: int) -> dict[int | str, dict[str, Any]]:
    return {status: {"model": ErrorBody} for status in statuses}


def _secure(request: Request) -> bool:
    secure: bool = request.app.state.secure_cookies
    return secure


def _sign_in(
    role: Role, body: LoginIn, request: Request, response: Response, service: ServiceDep
) -> AccountOut:
    # Raises InvalidCredentials (401) or StoreUnavailable (503); neither sets a cookie,
    # because the error handlers answer with a response of their own.
    account = service.sign_in(role, body.email, body.password.get_secret_value())
    signer: SessionSigner = request.app.state.session_signer
    set_session_cookie(response, role, signer.issue(account), secure=_secure(request))
    return AccountOut(id=account.id, name=account.name, role=account.role)


def _sign_out(role: Role, request: Request) -> Response:
    response = Response(status_code=204)
    clear_session_cookie(response, role, secure=_secure(request))
    return response


def _account(user: SessionUser | None) -> AccountOut | None:
    if user is None:
        return None
    return AccountOut(id=user.id, name=user.name, role=user.role)


@router.post(
    "/login",
    responses=_errors(401, 422, 429, 503),
    dependencies=[Depends(rate_limit("login"))],
)
def login(body: LoginIn, request: Request, response: Response, service: ServiceDep) -> AccountOut:
    """Sign a customer in and set the `customer_session` cookie for eight hours. 401
    invalid_credentials, the same for a wrong email or password; 429 when this address
    tried too often this minute."""
    return _sign_in("customer", body, request, response, service)


@router.post("/logout", status_code=204, response_class=Response)
def logout(request: Request) -> Response:
    """Clear the customer's session cookie. 204 whether or not anyone was signed in."""
    return _sign_out("customer", request)


@router.post(
    "/staff/login",
    responses=_errors(401, 422, 429, 503),
    dependencies=[Depends(rate_limit("login"))],
)
def staff_login(
    body: LoginIn, request: Request, response: Response, service: ServiceDep
) -> AccountOut:
    """Sign a staff member in to the console and set the `staff_session` cookie. Customer
    credentials never pass."""
    return _sign_in("staff", body, request, response, service)


@router.post("/staff/logout", status_code=204, response_class=Response)
def staff_logout(request: Request) -> Response:
    """Clear the staff session cookie, leaving any customer session alone."""
    return _sign_out("staff", request)


@router.get("/me")
def me(request: Request) -> MeOut:
    """Who is signed in, from the cookies alone: no store call. 200 with nulls when nobody
    is, so the web UI can ask before showing the sign-in page."""
    return MeOut(
        customer=_account(signed_in(request, "customer")),
        staff=_account(signed_in(request, "staff")),
    )
