# Feature 12: Real sign-in

Owners: `backend-builder` for `backend/`, `agent-builder` for `agent/` (except memory), `memory-builder` for any change inside `agent/memory/`, `frontend-builder` for `web/`, and `eval-builder` for the runner's sign-in. Security review is required.

## What it does

Today the customer is chosen from a list. Anyone can act as anyone, read anyone's memories, and call the store's write routes directly, bypassing the agent's policy checks. After this feature:

- A customer signs in with an email and password and can only ever reach their own conversations, orders and memories.
- A staff member signs in to the human console.
- The store's write routes accept only the agent, so every refund and address change has passed the policy layer.

This closes the first known limitation in the README.

## Behaviour

### Accounts

- Customers get a `password_hash`, using Argon2id through `argon2-cffi`. That is the one new dependency: Python's standard library has no memory-hard password hash.
- Staff accounts are a separate table with the same hashing and a `role` of `staff`.
- Demo passwords are set by the seed. They are listed on the sign-in page and in the README, so the public demo stays usable. Real passwords are never logged or returned.

### Sessions

- `POST /auth/login` on the agent API checks the email and password through the store and sets a session cookie: `HttpOnly`, `SameSite=Lax`, `Secure` when served over HTTPS, signed with `SESSION_SECRET`, expiring after 8 hours. `POST /auth/logout` clears it. `GET /auth/me` returns who is signed in.
- A wrong email and a wrong password give the same 401 response, and take the same time.
- Login is rate limited per client address, reusing the existing limiter, separately from messages.
- `SESSION_SECRET` is required and at least 32 bytes in production. The dev compose file sets a fixed dev value, and the agent refuses to start in production without it.

### Authorisation

- The agent API takes the customer from the session, never from the request.
  - `POST /conversations` no longer accepts a `customer_id` from the browser.
  - Every conversation and memory route checks that the conversation or memory belongs to the signed-in customer, and answers 404 otherwise, never 403, so it doesn't reveal what exists.
- The human console and the store's ticket routes it uses require a staff session.
- The store's write routes (refunds, shipping address, tickets) require the agent's service token: a `STORE_SERVICE_TOKEN` header, compared in constant time and required in production. Its read routes need the same token or a staff session, and the browser no longer calls the store directly for anything a customer could misuse.
- Admin routes and eval modes behave as now.

### Web UI

- A sign-in page with the demo accounts listed, a signed-in header with "Sign out", and a staff sign-in for the console.
- An expired session sends the user back to sign-in without losing the draft message.

### Evals

The runner signs in as each case's fixture customer. Fixture customers get passwords from the fixture loader, which needs admin routes as it does now. Eval results must not change because of sign-in alone; the smoke subset is run to confirm.

### Failure cases

- **Store down at login:** 503 with the existing services-down message.
- **Expired or tampered cookie:** 401, then the sign-in page.
- **Missing service token on a store write:** 401, logged without the token.

## Acceptance criteria

- [ ] Passwords are stored only as Argon2id hashes; a test checks that the seed and the fixture loader never store plain text
- [ ] Login with a wrong email and with a wrong password gives the same response body and status
- [ ] Login is rate limited per client address
- [ ] A customer cannot read, continue or end another customer's conversation, or list or delete their memories (404 each)
- [ ] `POST /conversations` ignores or refuses a `customer_id` in the body
- [ ] Every store write route refuses a request without the service token; the agent's store client sends it
- [ ] The console and the ticket routes refuse a non-staff session
- [ ] A tampered or expired session cookie is refused
- [ ] The production compose file refuses to start without `SESSION_SECRET` and `STORE_SERVICE_TOKEN`, and CI's prod-stack job checks that a write without the token gets 401
- [ ] The web UI's sign-in, sign-out and expiry flows are covered by tests
- [ ] The smoke eval shows no regression caused by sign-in
- [ ] The README's limitations section is updated: the "no real authentication" limitation is removed or narrowed to what is still true

## Out of scope

- Self-service sign-up, password reset, email verification, multi-factor authentication, single sign-on.
- Account lockout beyond the rate limit.

## Metrics

None. The smoke subset must not regress.

## Open questions

None.
