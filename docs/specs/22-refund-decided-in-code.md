# 22: Refund eligibility decided in code

Owner: agent-builder. Security review: required (tools, policy, customer input).

## Problem

In the demo recording of 2026-12-24 (conversation 9483) a customer asked for a refund on order 1001: $45, delivered 6 days earlier. The model looked the order up and refused in words, twice: it said the 30-day window had passed and that $45 was above the $100 limit. It never called `create_refund`, so the policy code, which would have allowed the refund, never ran. Feature 17 escalates an over-limit request the model never tried; nothing covered an in-policy request the model wrongly refused.

The small local model cannot be trusted with date arithmetic or comparisons. The fix takes those judgements away from it.

## What changes

1. **The policy's answer in every order lookup.** `get_order` adds a `refund_check` line to the order, written by the policy code from the same facts `create_refund` checks: whether the agent can refund the order now and up to how much, or why not (cancelled, fully refunded, not delivered, past the 30-day window), and how much more would need a person. The amount it gives never exceeds what `create_refund` would allow on that order (earlier refunds on the order all count against the $100, so it errs low). The prompt tells the model to go by it and never work out the window or the limit itself.
2. **A refund the customer asked for is made, not refused.** When a turn ends in text without a `create_refund` call, the model's reply turns a refund down, the customer's message in that turn asks for one specific amount (refund wording tied to the amount, not negated, put off or a price, and no other amount in the message), and exactly one order is meant, the loop calls `create_refund` itself through the normal tool path (ownership check, open-ticket guard, full policy). The call and its result are saved and shown like the model's own. Allowed: the reply says the refund was made, with the amount and order. MustEscalate: a ticket opens, as after any MustEscalate. Denied or any error: the model's reply goes out as before.
3. **A wrong refusal is corrected.** When a turn ends in text without a `create_refund` call, the model's reply turns a refund down, the customer's message asks about a refund without an amount, exactly one order is meant, no person has the case, and the policy says the agent can refund that order now, the model's reply is replaced with a fixed one: the order can be refunded, up to the amount the policy gives, and how much would they like back.

Both act only on a reply that refuses a refund: a reply that does anything else goes out as before, so the earlier features' behaviour (an empty reply, a held-back draft, a lookup answered in text) is unchanged. A refund above $100 is left to feature 17's check. A refund already tried on the same order earlier in the conversation is never made again this way.

The order meant is: the one order the customer's message names; else the one order this turn looked up with `get_order`; else the one order the previous turn looked up, but only when this turn looked nothing up, the message mentions no order, the previous customer message asked about a refund and, when an amount is asked for, the previous reply named that same amount (the customer is answering "how much would you like back?"). Any doubt is no order, and nothing happens.

The loop makes no refund on an order that already has money refunded on it (the customer may be talking about that refund), and reads no amount from a question about a refund ("Where is my $45 refund?"), a conditional ("If it breaks again, refund the $45"), or a refund only named ("thanks for the $45 refund"). A correction is offered only when `check_refund` would allow the amount it names, with the customer's refunds and the split rule counted. A full refund of an order with no more than $100 left is corrected like any other refund question; one above $100 is feature 17's. A customer who asked for a person gets no refund from code.

Checks 2 and 3 run after feature 17's over-limit check and the request for a person, so those still come first.

To keep the order lookup within the local model's 4,096-token budget (the demo turn's size test has no room left), `refund_check` is one short sentence, and every order view leaves out a refunded amount of 0, as it already leaves out an empty date.

## Acceptance criteria

- `refund_check` for each case: allowed in full, allowed in part with the rest needing a person, past the window, not delivered, cancelled, fully refunded; the amount never above what `check_refund` allows for the order without other refunds.
- The customer's amount is read for "refund the $45", "refund my $45", "a $45 refund", "$45 back", "refund of $45"; not for a negated, put-off or price mention, nor when two different amounts are asked for.
- Order resolution as above, including: none when the message names two orders, when this turn looked up two, or when the message mentions an order without a number.
- The loop makes the refund for "Yes, please refund the $45." after a turn that looked up order 1001, when the model only answered in text; nothing is refunded when the policy denies it, when a ticket is open, or when the order is someone else's.
- The wrong refusal in conversation 9483 is replaced with the fixed reply; a refusal on an order the agent may not refund is left alone.
- Played live on the local model, the demo script's pen refund ends with $45 refunded on order 1001.
- Existing tests pass unchanged, except the order-view tests that list an order's exact fields (`refund_check` added; a refunded amount of 0 left out, like an empty date, to pay for it within the 4,096-token budget).

## Metrics

No eval run on rented GPUs (no credits left). The smoke subset runs locally at $0 if time allows.
