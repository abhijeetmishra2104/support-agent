# 22: Refund eligibility decided in code

## What it does

The refund rules were always enforced in code, but only at one gate: `create_refund`. The model decided whether to reach that gate. In the demo of 2026-12-24 the local model looked up a $45 pen delivered 6 days earlier, worked the rules out in its head, decided that 6 days was past the 30-day window and that $45 was above the $100 limit, and refused, twice. The gate never ran.

This feature takes those judgements away from the model in three places:

1. **The answer comes with the order.** `get_order` returns `refund_check`, one sentence written by the policy code: "The agent may refund up to $45.00 now." or "Only a person can approve a refund: it was delivered 31 days ago, past the 30-day window." The prompt tells the model to go by it and never work out dates or limits itself.
2. **A refused refund the customer asked for is made anyway, if the policy allows it.** If the model's reply turns a refund down without calling `create_refund`, and the customer's message asked for one amount on one clear order, the loop calls `create_refund` itself. The policy decides, exactly as for the model's own call.
3. **A wrong refusal is corrected.** If the customer asked about a refund without an amount and the model refused one the policy allows, the reply is replaced with a fixed one: "Order 1001 can be refunded: I can refund up to $45.00 on it right now. How much would you like back?"

## How the code flows

- `agent/policy/refunds.py`: `refund_room(order, now)` applies the same rules as `check_refund`, in the same order, without an amount. It returns how much the agent may refund now, how much a person could approve, and the sentence. It counts every earlier refund on the order against the agent's $100, because the order alone does not say who made them, so it can only err low.
- `agent/tools/orders.py`: `get_order` adds `data["refund_check"]`. `agent/tools/compact.py` now leaves out `refunded_cents` when it is 0, as it already left out empty dates; that pays for the new sentence within the 4,096-token budget.
- `agent/customer_requests.py`: `requested_refund_cents(text)` reads the one amount the customer asks to have refunded, with the same negation, put-off and price checks as the over-limit reader from feature 15. Two different amounts anywhere in the message means none. `asks_about_refund(text)` says whether the message brings up a refund at all.
- `agent/refund_guard.py`: `refund_guard(...)` decides between `MakeRefund`, `CorrectRefusal` and nothing. `refuses_refund` reads the model's reply only to answer yes or no; `order_meant` picks the order from the customer's message, this turn's lookups, or the previous turn's single lookup when that turn was about a refund and, if money is to move, its reply named the same amount; any doubt is no order. `_refund_to_make` skips an order that already has money refunded on it, and `_correction` offers a refund only when `check_refund` itself would allow the amount it names.
- `agent/loop.py`: `_final_events` (formerly `_final_reply`, now a generator) runs feature 17's over-limit check, then the request for a person, then the guard. `_make_refund` builds a `function_call` item, runs it through `run_tool` (ownership, open-ticket guard, policy), saves the call and its output like the model's own, and yields the same tool events, so the web UI's "what Harbor did" panel shows the refund.

## Decisions

- **Act only on a refusal.** The guard could have made every explicit refund request the model left undone. That would change what earlier features deliberately pinned (an empty reply writes nothing; a held-back draft writes nothing). The failure seen was a refusal, so only a refusal is acted on, and no earlier test changed.
- **Through `run_tool`, not a direct store write.** The loop's call gets the same ownership check, open-ticket guard, split rule and limits as the model's. Nothing is granted by the guard itself.
- **Err towards doing nothing.** A question about a refund, a conditional, a refund only mentioned, an order that already had a refund, or a customer who asked for a person: in each, the model's reply goes out as before. A missed refund costs a retry; a wrong one costs money.
- **Fixed wording for the loop's replies.** The correction and "Done: I've refunded…" texts are code, with the policy's amounts. No model or customer text is in them.
- **Pay for the tokens, not raise the budget.** The demo turn's size test had no room left. Leaving out a zero refunded amount costs the model nothing it needs (`refund_check` says what can still be refunded) and keeps the turn inside 4,096 tokens.
- **Rejected:** a second model call with the policy's verdict (it can fail the same way on a small model); forcing a tool call with `tool_choice` (not reliably supported by the local server); making the customer confirm again (the loop the demo got stuck in).

## Interview questions

1. *The policy was already in code. Why did the model still refuse a valid refund?* Code enforced the rules only when the model called the refund tool; the model judged eligibility first, in its head, and got the arithmetic wrong. Now the judgement is code at every point the customer hears an answer.
2. *Isn't it risky for code to issue refunds the model did not ask for?* It runs only on the customer's explicit amount, for one unambiguous order, through the same tool path, so the ownership check, the open-ticket guard and every policy rule still apply. A refused or failed call writes nothing.
3. *How do you know which order "refund the $45" means?* The order the message names; else the one this turn looked up; else the previous turn's one order, but only if that turn was about a refund and its reply named $45, so the customer is answering the agent's offer. "Now refund $30 for the headphones" after looking at the pen moves no money. Two candidates at any step means none.
4. *Why does `refund_room` count all earlier refunds against the agent's $100?* The order does not say who approved them. Counting them all can only understate what the agent may do, never overstate it; `create_refund` still makes the exact decision.
5. *How did you keep the prompt within the local model's context?* The new sentence is short, the prompt rule replaced an existing line, and a zero `refunded_cents` is left out of every order view; the size tests for the demo turn and the no-notes request both still pass.
