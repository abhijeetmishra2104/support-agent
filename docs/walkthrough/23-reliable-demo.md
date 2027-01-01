# 23: Fix the known mistakes, then use a larger model

## What it does

The agent's rules were already safe: no refund or address change could break the policy. But it often failed to finish requests the policy allows, or told the customer something untrue. This feature fixes those mistakes in code, so the fixes help whichever model is used. The agent can then also run on a larger model for a live demo.

The mistakes come from the recorded conversations of the last full evaluation (the 4B model, before feature 22):

| Mistake | How often |
|---|---|
| Refused a refund the policy allows | 23 failed conversations |
| Asked "shall I go ahead?" and never changed the address | 17 failed conversations |
| Sent a broken reply: blank start, missing text or a raw `<tool_call>` tag | 46 of 432 conversations |
| Said a person had the case when no ticket existed | about 10 conversations |
| Opened no ticket for a fraud or safety report | 14 failed conversations |

The larger model then showed the opposite of the first mistake: it agreed to a refund, never made it, and once told the customer it was done.

Three terms used below:

- **Tool call:** the model's request that our code run a function, such as `create_refund`. The model only writes text; a change happens only when a tool runs.
- **Turn:** one customer message and everything done to answer it.
- **Guard:** a check in code that runs when the model has finished its answer, before the customer sees it.

## How a turn flows

1. `agent/loop.py`, `run_turn`, calls the model and runs the tools it asks for, until the model answers in text.
2. `_extra_call_reason` looks at that text. If it is broken, or announces an action nobody took ("Let me check your order"), it is held back and the model is asked once more. Both reasons share one extra call per turn. The extra call is skipped when the draft announces a refund the loop can already make itself (`_refund_is_ready`).
3. `_reply_to_send` picks the reply: the model's answer if it is usable, otherwise a fallback.
4. `_final_events` runs the checks below, in this order.

| Order | Check | If it applies |
|---|---|---|
| 1 | A refund only a person may approve, which the model never tried (feature 17) | Open a ticket |
| 2 | The customer asked for a person | Open a ticket |
| 3 | The customer reported fraud or a safety problem | Open a ticket |
| 4 | Refund guard: wrongly refused, or only agreed to | Make the refund, or correct the refusal |
| 5 | Address change asked for and not made | Make the change |
| 6 | The reply claims a refund that does not exist | Replace the reply |
| 7 | The reply claims a handoff and no ticket is open | Open the ticket |

The order matters. Tickets come first because, once a case is for a person, code makes no refund or change in it, even if opening the ticket failed. If check 4 acts, check 5 waits for a later turn. Checks 6 and 7 read the model's reply only if nothing replaced it. A conversation never gets a second ticket while one is open.

Which file does what:

- `agent/customer_requests.py` reads the customer's words: amounts, order numbers, a plain yes, address requests, fraud and safety reports.
- `agent/refund_replies.py` and `agent/announcements.py` read the model's words: whether it agreed, claimed, announced or broke.
- `agent/refund_guard.py` and `agent/address_guard.py` combine the two and decide.
- `agent/loop.py` carries the decision out. `_own_call` runs the tool through `run_tool`, the same path as the model's own calls, then saves it and shows it in the web UI like any other.

## How each guard works

### Refund amounts

`requested_refund_cents` finds the one amount the customer asks for. It now also reads "I'd like exactly $26.00 back", "I'm requesting a full refund of $100.00" and "I was wondering if you could offer a partial refund of $20.00". It returns nothing for a question about a refund, a condition, a negation, two different amounts, or a request the same message takes back ("Actually, never mind").

"A refund for the candle, which is $26.00" is special, because $26.00 may be only a price. It counts when the model's reply names it as the refund. If the model refused, it counts only when the reply names no other amount and the price can belong to one thing only.

### Refunds the model only agreed to

`agreed_refund` acts when the reply offers, announces, asks to confirm or claims the refund, and `create_refund` was not called. It covers two cases:

- **This message asked for it.** The customer named the amount, and one order is meant.
- **The message before asked for it, and the model agreed to it then.** Now the customer says yes to the model's question, or the model claims the refund is done and nothing in the customer's message may call it off.

The amount always comes from the customer. The model's words can only stop the refund: naming another amount or order, asking for something else, or setting a condition means the loop does nothing. It also does nothing if the order already has a refund, or one was tried on it earlier in the conversation. Otherwise `create_refund` runs and the policy decides. If the policy refuses, the customer is told that no refund was made.

### False refund claims

`claim_correction` looks for sentences that say a refund was made, was approved or is on its way. It then looks for proof: a refund in this conversation's tool results, or one the store has on the order the claim is about. Without proof, a fixed message says that no refund has been made. If an earlier attempt failed halfway, or the store cannot be reached and the conversation shows no refund, the message says the refund could not be confirmed, because that is the truth.

A true statement about an older refund may stay. If the sentence names no order and speaks of the past ("last month"), or a saved note about a refund was read in this turn, a refund on any of the customer's orders is proof enough.

### Address changes

1. **Did the customer ask?** `address_request` needs a clear request in this message, or a plain yes to the model's question about the request just before. Exactly one order must be meant, with no earlier attempt to change it.
2. **Is it allowed?** `changeable_address` checks for an open ticket, the owner and the shipping rule first, so no model call is wasted.
3. **Split the address.** One extra model call returns the street, city, region, postal code and country as JSON, a fixed format code can read. No simple rule can split every address, so the model does this part.
4. **Check the split.** `checked_arguments` does not trust it. Every field must be whole words the customer typed, in order, with nothing lost and no second address, order or unit nearby. A missing country means the order's current one.
5. **Make the change.** `change_shipping_address` checks the policy again. The fixed reply gives the address as the store saved it.

If any step fails, nothing changes and the model's reply goes on to checks 6 and 7.

The request check is an **allow-list**: every other sentence in the message must be of a kind known to be harmless, such as "I just moved." or "Is that possible?". A forwarded message ("My ex wrote: please change...") is left to the model.

### Broken replies

`is_broken_reply` is true when the first line is blank or the text holds a raw tool tag. The broken text is never sent, saved or shown to the model again. If the extra call gives no usable answer either, the customer gets the first of these that fits:

1. a confirmation of any refund or address change the turn already made, because asking them to repeat the message could repeat the change;
2. the earlier reply, if it was held back only for announcing something;
3. a fixed message asking them to send it again.

### Fraud and safety reports

`reports_fraud_or_safety` is a tested list of phrases such as "someone is using my account" or "the charger sparked". Denials, "what if" sentences and general questions do not count. Legal threats are not on the list: they stay with the model.

### Handoff claims

`claims_handoff` finds replies that say the case was escalated, passed on or is under review. If no ticket is open, the loop opens one, which makes the sentence true. If that fails, a fixed message replaces the reply. Offers and plans ("I can escalate this") are not claims.

## The larger model

`qwen3:30b-instruct` is from the same family as the 4B model and runs on a rented GPU, started with a local start script. Settings choose it, not code: `AGENT_MODEL`, the server address (`AGENT_OPENAI_BASE_URL`) and the context size (`MODEL_CONTEXT_TOKENS`, how much text the model can read at once). Both price files list it at 0, because the GPU is billed by time, not by token. The simulated customer, the judges and the embeddings keep their models. The 4B model stays as the free offline backup.

## Decisions

- **Act on the customer's own words, then let the policy decide.** The loop's calls go through `run_tool`, so the ownership check, the open-ticket check and every limit still apply. Rejected: asking the model again, which can fail the same way, or writing to the store directly, which would skip the rules.
- **An allow-list for address requests.** The first versions listed what to block, such as quoted or forwarded requests. Each review found another wording that got through. Listing what is allowed fails safely: an unknown sentence means no change.
- **Phrase lists that miss unusual wordings on purpose.** A missed phrase leaves the turn as it was before this feature. A wrong match could move money or a parcel. Rejected: a second model as the judge, which is slower and harder to test.
- **Never show a broken reply.** An honest "please send that again" is better than half an answer or internal markup.
- **Change only the agent's model.** If the simulated customer or the judges changed too, nobody could tell which change made the difference.
- **No full evaluation.** A demo does not need one, so 58.3% stays the published number: the 4B model, before these fixes.

## Results

To be added after the next run. The chosen cases were picked because they used to fail, so their score is not a resolution rate and must not be quoted as one.

## Known limits

- Unusual wordings are missed. The model may still handle them, but no guard steps in.
- The address check is strict. "One Main Street" has no digit in its house number, so the loop leaves it to the model.
- Only claims are corrected, not promises. If the model says "I'll process that refund" and the loop finds a reason to do nothing, such as an earlier refund on the order, that promise can still go out.
- A turn that needs both a refund and an address change from the loop gets only the refund.
- The guards read English only.

## Interview questions

1. *Why not just use a better model?* It makes different mistakes, not none: the larger model agreed to refunds and never made them. The guards hold whichever model is used, and they can be tested without one.
2. *Is it safe for code to issue a refund the model did not call for?* The amount and the request come from the customer, one order must be clear, and the call goes through the same policy check as the model's own. Any doubt means doing nothing.
3. *You use a model to split the address. Why trust it?* I don't. Code checks that every field is in the customer's own words, in order, with nothing left out. The model only suggests where to cut the text.
4. *Why phrase lists instead of a model that understands meaning?* Every wording is a test, the answer is the same every time, and it costs nothing. The price is missed wordings, which I accept because a miss changes nothing and a wrong match could cost money.
5. *How much did this improve the resolution rate?* I have not measured that. The published 58.3% is from before these fixes, and the chosen cases were selected because they failed. A fair number needs a full evaluation.
