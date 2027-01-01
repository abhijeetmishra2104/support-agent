# 24: Refunds safe under concurrency and safe to retry

## What it does

Two things could go wrong with a refund before this feature:

1. **Two conversations at once could break the agent's limits.** The agent may approve at most $100 per order and at most two refunds per customer in 30 days. It checked this from a list of refunds it had read a moment earlier. Two conversations could both read "no earlier refunds" and both pay.
2. **A lost answer could not be retried.** If the store made the refund but its answer never arrived, the agent could not tell. Asking again might have paid twice.

Now the store checks the agent's limits itself, at the moment of the refund, while competing refunds wait their turn. And each refund request carries a random key, so sending the same request again returns the refund it already made.

One customer at a time sees no difference.

## The ideas, from zero

**Race condition.** The result depends on who happens to be faster. An order has no refunds and a limit of $100. Conversations A and B both look, both see $0, and both pay $100. Each check was right when it was made, and together they paid $200. The gap between checking and writing is the problem.

**Transaction.** A group of database statements that succeed or fail together. `COMMIT` saves them and makes them visible to others; `ROLLBACK` undoes them. A refund is one transaction.

**Row lock.** A transaction can lock a row, and another one that wants the same lock waits until the first commits or rolls back. Like one key to a fitting room: if A holds the lock on the customer, B's refund for that customer waits outside. Ordinary reads do not wait.

**Why the customer is locked, and not only the order.** The limit of two refunds in 30 days spans all of a customer's orders. Say a customer has one recent agent refund, and A refunds order 1 while B refunds order 2. With order locks alone they hold different locks, neither waits, and the customer ends with three. Both orders have the same customer, so the customer's lock makes them take turns. The order is locked too, because an address change locks only the order.

**Deadlock.** Two transactions each hold what the other needs, so neither can ever continue. A holds the customer and wants the order; B holds the order and wants the customer. Postgres notices and cancels one with an error. The cure is a fixed order: if everyone takes the customer first, then the order, whoever has the customer can always go on, and no circle can form.

**`FOR NO KEY UPDATE`, not `FOR UPDATE`.** Both are row locks, and both make two refunds take turns. They differ in how they treat foreign keys. A ticket row points to a customer and an order. When a ticket is inserted, Postgres makes sure those rows exist and stay, by taking a small lock on each (`FOR KEY SHARE`, "do not delete this or change its id"). `FOR UPDATE` means "I may delete this row or change its id", so it blocks that small lock: opening a ticket would wait for a $40 refund that has nothing to do with it, and an extra wait is an extra chance of a circle. `FOR NO KEY UPDATE` means "I will not touch the id", which is true here, so refund and ticket do not wait for each other.

**`READ COMMITTED`, and why the reads come after the locks.** This is Postgres's default mode: every statement sees what was committed just before *that statement* started. If B read the refunds first and then waited for the lock, its number would be old: "$0". B waits first and reads afterwards, so the read starts after A's commit and sees A's $100. In `REPEATABLE READ` the whole transaction would keep the view from its first statement, and this would not work.

**Idempotency key.** "Idempotent" means that doing it twice has the same effect as doing it once. The agent writes a random key on a $40 refund request. The answer is lost, so it sends the same request with the same key. The store finds the key and answers "that is refund 7, already made" instead of paying another $40.

**Savepoint.** A bookmark inside a transaction. After an error, Postgres refuses every further statement in that transaction until it is rolled back. With a savepoint, only the part after the bookmark is undone. If inserting a $40 refund fails because its key is already taken, just the insert is undone, and the code can answer with a clean refusal.

## Two conversations racing

The order was delivered, cost $250 and has no refunds. Conversations A and B belong to the same customer and each asks for $100.

Before:

| Time | Conversation A | Conversation B |
|---|---|---|
| 1 | reads the refunds: $0 | |
| 2 | | reads the refunds: $0 |
| 3 | policy: $0 + $100 is allowed | policy: $0 + $100 is allowed |
| 4 | store locks the order; $250 is left; inserts $100; commits | store waits for the order's lock |
| 5 | | store gets the lock; $150 is left, enough; inserts $100; commits |
| | | **$200 refunded: the $100 limit is broken** |

After:

| Time | Conversation A | Conversation B |
|---|---|---|
| 1 to 3 | the same: the policy allows it | the same: the policy allows it |
| 4 | store locks the customer, then the order | store waits for the customer's lock |
| 5 | agent refunds on the order: $0; $0 + $100 is within the limit; inserts; commits | still waiting |
| 6 | | store gets both locks, then reads: $100 already |
| 7 | | $100 + $100 is above $100: 409 `refund_above_agent_limit` |
| 8 | | the agent opens a ticket for a person |
| | | **$100 refunded** |

If A rolls back instead, B reads $0 and its refund succeeds.

## How a refund flows from file to file

1. **`agent/tools/refunds.py`, `create_refund`.** As before: check the arguments, read the order and the past refunds, ask `check_refund` in `agent/policy/refunds.py`. Only `Allowed` goes on. This early check still gives most refusals, without a write request.
2. **`agent/tools/store_client.py`, `StoreClient.create_refund`.** Builds the body: the amount, the reason, `approved_by: "agent"`, the limits and the key.

   ```json
   {"amount_cents": 10000, "reason": "Arrived broken", "approved_by": "agent",
    "agent_limits": {"max_cents_per_order": 10000, "max_refunds_in_window": 2, "window_days": 30},
    "idempotency_key": "<32 random hex characters>"}
   ```

   The limits are the constants of `agent/policy/limits.py`. The key is a new `uuid4` for each call. Neither is a parameter of the tool, so the model never sets or sees them.
3. **`_request` in the same file.** Sends the POST. After a broken connection or a timeout it sends the same body, with the same key, once more. An HTTP error answer is never retried, and no other write is sent twice.
4. **`backend/schemas/refunds.py`, `RefundCreate`.** An agent refund without all three limits or without a key is a 422. So is a human refund that carries limits.
5. **`backend/services/refunds.py`, `create_refund`.** One transaction, in this order:
   1. `lock_customer_of_order` (`backend/services/orders.py`) locks the customer who placed the order.
   2. `lock_order` locks the order.
   3. `_refund_already_made` looks the key up. Same order, amount, reason and approver: return the original refund and stop. Any difference: 409 `idempotency_key_reused`.
   4. `_check_refund_allowed` applies the store's own rules: not cancelled, not fully refunded, no more than is left.
   5. `store_now` reads the database's clock.
   6. For an agent refund, `_check_order_limit` adds up the agent refunds on the order, and `_check_customer_limit` counts the customer's agent refunds in the window. Refunds approved by a person do not count.
   7. `_insert` saves the refund with its key, inside a savepoint.
6. **`backend/routes/orders.py`.** Commits, which releases both locks, and answers 201 with the refund, whether it is new or the original.
7. **Back in `agent/tools/refunds.py`, `_write`.** `_STORE_REFUSALS` turns the store's code into a decision. `refund_above_agent_limit` and `agent_refund_limit_reached` become `MustEscalate`, and the loop opens a ticket as after any `MustEscalate`. The store's own three rules stay `Denied`.

The key's column and its UNIQUE constraint come from the migration `backend/migrations/versions/0004_refund_idempotency_key.py`. Older refunds keep NULL, and a UNIQUE constraint allows any number of NULLs.

### The same key for two customers

The locks make requests for one customer take turns, but two customers have different locks. If both requests carried the same key, both would look it up and find nothing. The UNIQUE constraint is the last guard: the second insert waits for the first transaction, then fails if that one committed. `_insert` recognises that one constraint by name and answers 409 `idempotency_key_reused`, not a 500. Any other constraint error is still raised as the bug it is.

The agent makes a random key per request, so it should never see this code. If it does, it is a bug, and the model is told `store_unavailable`, not a rule about the customer's refund.

### The rest of the store

| Other work | Why it cannot form a circle with a refund |
|---|---|
| Opening a ticket | Its foreign key locks do not conflict with `FOR NO KEY UPDATE`, so neither waits |
| Changing an address | It locks the order and never asks for the customer |
| Loading a fixture | It locks whole tables, `customers` first, and the refund touches `customers` first too |

The last row is why `lock_customer_of_order` starts its query from `customers` and joins `orders`. Reading the order first, to see whose it is, would touch the tables in the opposite order.

## Decisions

- **The store checks again; the policy check stays.** The early check gives the reasons and knows rules the store does not, such as the 30 days since delivery. The store's check is the only one made under the lock.
- **The agent sends its limits.** A copy of $100 in the store could drift from the policy. Rejected: constants in the backend.
- **Row locks.** Rejected: `SERIALIZABLE`, where Postgres aborts one of two clashing transactions and the code must retry; advisory locks, which need their own numbering that every writer must remember.
- **The key is looked up before any rule.** A repeated full refund would otherwise be told "already fully refunded", which is true but is the wrong answer to "did my refund work?"
- **A different request with a used key is refused.** Returning the old refund would tell the caller that something happened which did not.
- **A human refund with limits is refused.** Ignoring them would let the caller believe a limit was applied.
- **The time is read after the locks and saved as `created_at`.** The column's default is the start of the transaction. A refund that waited across midnight would be judged on one day and dated the day before.
- **A refund is retried after a timeout, a read is not.** A read that timed out can simply fail. After a refund, asking again with the same key is how the agent finds out what happened.
- **One retry, at once.** More would keep the customer waiting, and a store that fails twice in a row is probably down.
- **A limit found by the store is `MustEscalate`.** The same limit in the policy means a person may still approve it, so the answer does not depend on which check noticed.

## Known limits

- **The same refund asked for twice can be paid twice.** Two conversations, or two tool calls, make two requests with two keys. Two $20 refunds on one order are both within the limits, and the store cannot know that the customer meant one. No rule looks for this.
- **After two lost answers, nobody knows.** The refund may or may not have been made. The tool's result is the same `store_unavailable` with `policy_allowed_cents` as before this feature, but nothing may state it as a fact either way. The prompt has the model say that the refund could not be confirmed. Code does not rely on that: when the turn ends in text while a refund in it is still unknown, `agent/loop.py` sends "I could not confirm whether a refund went through" instead of the model's words, or the usual handoff message if a ticket opens. This is tracked per order: if order 1001 got no answer, only a later decision on order 1001 settles it, and a refund made or refused on order 1002 does not (one that was made is confirmed in the same reply). The ticket (`agent/handoff.py`) says "outcome unknown" and to check the order's refunds first, not "not done". What is left: the fixed reply names only refunds, so if the customer also asked for an address change that has not been made, or asked anything else in the same message, they are not told and have to ask again. The customer can also ask for the refund again, which is a new tool call with a new key. The policy reads the refunds again first, so the limits hold, but within them the customer can be paid twice. Some fixed messages do not know about it either: when the model fails, the step limit is reached, a tool fails twice or another refund needs a person, and the ticket cannot be opened, the customer is asked to try again. The reply check also looks at one turn only, so in a later turn just the prompt covers it.
- **The store sets no lock timeout.** A refund waits for the customer's row for as long as another transaction holds it. The agent gives up after its 5 seconds, but the store does not notice: its request keeps waiting and can still make the refund later. So "could not be confirmed" may mean "not yet", and a check of the order's refunds right afterwards can miss it.
- **Stuck refunds can use up the connection pools.** Each waiting refund holds one of the store's database connections, and in the agent the conversation's locked row holds another until the store client gives up. Both services use SQLAlchemy's default pool, at most 15 connections, so enough stuck refunds make unrelated requests wait for a connection, and then fail.
- **The store trusts the limits it is sent.** Whoever holds the service token could send larger ones, or say that a person approved the refund. The token is what protects the route. The store's own rule, never more than was paid, holds for everyone.
- **A retry can add about 5 seconds.** The store client's timeout is 5 seconds for each network step, so a refund that times out twice takes about 10 seconds instead of 5. The conversation's row lock in the agent's database is held during that time, so another change in the same conversation waits.
- **One customer's refunds queue.** That is the purpose, and it does not touch other customers.
- **The two services must be updated together.** An agent from before this feature sends no limits and no key, so the new store refuses its refunds with a 422. No money moves.

## Tests

The locking tests run on real Postgres with two connections. They hold one transaction open and ask Postgres whether the other one is waiting, so they do not depend on timing.

- `tests/integration/test_refund_concurrency.py`: the two limits under a race, a rollback, different customers, human refunds.
- `tests/integration/test_refund_agent_limits.py`: missing limits and keys, and what counts towards each limit.
- `tests/integration/test_refund_limits_match_policy.py`: gives the store and the policy the same cases, including both sides of day 30 and of $100, and compares their answers.
- `tests/integration/test_refund_idempotency.py`: repeated, simultaneous and reused keys.
- `tests/integration/test_refund_lock_order.py`: the order of the locks, and refunds next to tickets, address changes and fixture loads.
- `tests/unit/agent/test_store_client_refund_retry.py`: what is retried, how often, and with which key.
- `tests/unit/agent/test_unknown_refunds.py`: what the prompt, the customer and the ticket say when no answer arrives.
- `tests/integration/agent/test_safe_refunds_against_store.py`: the real tool and store with a lost answer, and with another refund arriving between the policy's read and the write.

Played live on `qwen3:30b-instruct` on 2027-01-02, one run each: the four demo requests worked 3 times out of 3, and the smoke subset showed no regression against the baseline (14 of 15 cases passed, no policy violations, no errors). The case that failed, `esc-019`, is an exchange the agent refused without opening a ticket; it failed in runs before this feature too. Fifteen cases show that nothing obvious broke, not how good the agent is.

## Interview questions

1. *Two conversations refund the same order at the same moment. What happens?* Both may pass the agent's early check. In the store, the first locks the customer and the order. The second waits, then reads the refunds again, sees the first one and is refused if the two together break a limit. The agent turns that refusal into a ticket.
2. *Why lock the customer as well as the order?* The limit of two refunds in 30 days covers all of a customer's orders. Refunds on two orders hold two different order locks and would never meet. The customer is what they share. The order of the locks is always the same, so there is no deadlock.
3. *The store made the refund, but the answer was lost. How do you avoid paying twice?* The request carries a random key made by the code, not the model. The agent sends the same request once more, and the store finds the key and returns the original refund. If the second answer is lost too, the result is unknown: the customer is told that it could not be confirmed, and a ticket says to check the order's refunds first. Nothing may claim that the refund was made, or that it was not.
4. *You look the key up under a lock. Why is a UNIQUE constraint needed too?* The locks belong to a customer and an order. The same key for two customers would not share a lock, and both lookups would find nothing. The constraint covers the whole table, so the second insert fails, and the code turns that into a 409.
5. *Can a customer still be refunded twice for the same thing?* Yes, within the limits. A key marks one request, not one intention. Two separate requests for $20 look like two real refunds, and guessing that they are one would refuse some honest ones. The limits cap the damage at $100 per order and two agent refunds in 30 days.
