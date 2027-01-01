# 24: Refunds safe under concurrency and safe to retry

Owners: backend-builder (`backend/`), agent-builder (`agent/`). Security review: required (tools, policy, money).

## Problem

Both are known limits in `docs/walkthrough/03-policy-and-write-tools.md`.

1. **The agent's limits can be broken by two conversations at once.** At most $100 of agent-approved refunds per order, and at most two agent-approved refunds per customer in 30 days, are checked in `agent/policy/refunds.py` from a read made before the store takes its lock. Two conversations can both read "no earlier refunds", both be allowed, and together break a limit. Under its lock the store re-checks only cancelled, fully refunded and amount left.
2. **A refund cannot be retried safely.** If the store commits a refund and the response is lost, the agent cannot tell, and sending it again could pay twice.

## What changes

### The store checks the agent's limits under the lock

- The refund request carries the agent's limits: most cents per order, most refunds in the window, and the window's days. The values come from `agent/policy/limits.py`; the backend holds no copy of them.
- In one transaction the store locks the customer row, then the order row, always in that order. It then reads the refunds with fresh queries, checks its existing rules, then the agent's limits, and inserts.
- Only refunds with `approved_by` "agent" count towards the limits. The semantics are exactly the policy's: every earlier agent refund on the order counts, whatever its date; the window is counted in UTC calendar days with day 30 inside; a refund dated in the future counts. The store uses its own clock, read after both locks are held, and saves that time as the refund's `created_at`, so a wait across midnight is judged and recorded on the day the refund is made.
- An "agent" refund without all three limits is refused (422). A "human" refund that carries agent limits is refused too (422), so a limit someone sent is never silently ignored. Without them it skips the agent limits, takes both locks and obeys the store's existing rules.
- Each limit has its own 409 code, the same name the policy already uses for it: `refund_above_agent_limit` (per order) and `agent_refund_limit_reached` (per customer). The agent turns both into `MustEscalate`, so a ticket opens as after any `MustEscalate`, and never into `Denied`.
- The early check in `agent/policy/` stays. The store's check is the final guard, not a replacement.

### Locks must not deadlock with the rest of the store

- **Opening a ticket** inserts a row that references a customer and an order, for which Postgres takes a share lock on both rows. The refund's row locks must not conflict with those, so neither can wait for the other in a circle.
- **Loading a fixture** (`/admin/load`, `/admin/reset`) locks whole tables, customers first. The refund must not touch `orders` before `customers`, including when it looks up whose order it is.
- **An address change** locks only the order row, so it cannot form a circle with a refund.

### One key per refund request

- `refunds` gets a nullable `idempotency_key` column with a UNIQUE constraint, through an Alembic migration. Existing and loaded rows keep NULL.
- An "agent" refund without a key is refused (422). A "human" refund may leave it out.
- The agent's code, never the model, makes one random key per `create_refund` execution and reuses it for the retry of that request. The key is not in the tool's parameters, and the model never sees it.
- After taking both locks, and before any refund rule or limit, the store looks the key up:
  - same key, and the same order, amount, reason and approver: the original refund is returned, and nothing is inserted;
  - same key with any different detail: 409 `idempotency_key_reused`;
  - new key: the rules run, and the refund is inserted with its key.
- The same key arriving at the same moment for different orders or customers is not serialised by the row locks. The UNIQUE constraint stops the second insert, and the store answers 409 `idempotency_key_reused`, not a 500.
- In the agent, `idempotency_key_reused` can only mean a bug, so it gives the unknown result (`store_unavailable`), not a policy answer.

### One retry of the refund request

- The store client sends the refund POST once more, with the same key, after a connection failure or a timeout. An HTTP error answer is not retried. No other write is ever sent twice.
- If the retry fails too, the result is today's `store_unavailable` with `policy_allowed_cents`: nobody knows whether the refund went through, and the customer is not told that it did or did not.

## Acceptance criteria

On real Postgres:

- [ ] Two concurrent $100 agent refunds on a delivered $250 order: one succeeds, the other gets `refund_above_agent_limit`.
- [ ] A customer with one recent agent refund and two concurrent agent refunds on different orders: one succeeds, the other gets `agent_refund_limit_reached`.
- [ ] If the first transaction rolls back, the waiting refund succeeds.
- [ ] Refunds for different customers do not block each other.
- [ ] Human refunds are not blocked by the agent limits and do not count towards them.
- [ ] The store and the policy agree on both sides of the 30-day boundary and of the $100 limit, and on a refund dated in the future.
- [ ] An agent refund with a missing limit or a missing key is rejected, and nothing is inserted.
- [ ] Repeating a full refund with the same key returns the original refund, not `order_fully_refunded`, and leaves one row.
- [ ] Two simultaneous requests with the same key create one refund, and both get it back.
- [ ] The same key with a different order, amount, reason or approver is rejected with `idempotency_key_reused`.
- [ ] The same key at the same moment for two customers' orders: one refund, one 409, no 500.
- [ ] A refund at the same moment as a ticket for the same customer and order, and as a fixture load, ends without a deadlock.
- [ ] The migration upgrades a store that holds refunds, whose keys stay NULL, and downgrades cleanly.

In the agent:

- [ ] The limits sent are the constants of `agent/policy/limits.py`, and the backend holds no copy.
- [ ] The refund commits but the response is lost: the retry returns success, and there is one refund.
- [ ] The retry carries the same key; two executions of the tool carry different keys; a key in the model's arguments is ignored.
- [ ] Two failures give the same unknown result as before; no other write is retried.
- [ ] Each limit code from the store leads to `MustEscalate` and an opened ticket.

Everywhere:

- [ ] Existing tests keep what they assert, apart from request bodies and exact-field lists that gain the new fields, and these four, which said that a refund is never sent twice: three in `test_store_client_retry.py` stop covering refunds and still cover every other write, and one in `test_refund_guard.py` expects exactly two requests with the same key. New tests pin the refund to one retry and one row.
- [ ] Tests, lint and type checks pass, and the smoke subset shows no regression.

## Out of scope

Detecting the same refund asked for separately, in two conversations or by two tool calls. Those carry different keys, so within the agent's limits both may still succeed. No duplicate-detection rule is added; this stays a documented limit.

## Metrics

None should move: one customer at a time behaves as before. The smoke subset checks that nothing broke.

## Open questions

None.
