# 25: Ask for a missing postal code

## What it does

A customer writes "change order 1003 to 42 Elm Street, Springfield" and gives no postal code. The model used to fill one in and save it: it did so in all nine recorded tries of the demo's "Change the address" button. The parcel would have gone to an address nobody gave.

Now the address tool saves a postal code only when the customer typed it in this conversation. Otherwise nothing is written, and the result tells the model to ask for it. There is one exception: when the city and region stay the same, the order's own postal code may stay too ("the house number is 14, not 12").

## How the code flows

1. `agent/loop.py`, `run_turn`: collects every message the customer typed in this conversation, oldest first, with this turn's message last, and puts them on the `ToolContext` as `customer_texts`. They come from the whole saved history, so a message left out of the model's request to fit its context still counts. Saved notes, tool results, the model's replies and past conversations are not in it.
2. `agent/tools/addresses.py`, `change_shipping_address`: checks the arguments, the order's owner and the shipping rule as before. Only then does `_postal_code_given` look at the postal code, so someone else's order or a shipped one answers exactly as it did.
3. `agent/postal_codes.py`, `typed_postal_code`: looks for the code in each message, as whole words, without case, spaces or hyphens. "sw1a1aa" matches "SW1A 1AA". It skips a number that is part of a longer one ("800-62704") and a number tied to the word "order".
4. When the code is the same number as the order's, `_marked` needs a sign that it is a postal code: "ZIP" in front, the new city or region next to it, or a state's letters ("NY 12305"). The number alone as a whole message also counts once the order was named in an earlier one.
5. No code found: the tool returns `address_incomplete` with a fixed message. It carries no policy decision and is not in the loop's list of tool failures, so it opens no ticket, however often it comes back.
6. The model reads the message and asks. The customer's answer is in `customer_texts` on the next turn, and the change goes through.

If the model keeps guessing until the turn's round limit, the loop sends its own fixed question instead of handing the conversation to a person.

`agent/address_guard.py`, which makes the change when the model only talks about it, calls the same tool, so the same check covers it. Its word-matching helpers moved to `agent/customer_requests.py`, where both files use them.

## Decisions

- **Code checks, not the prompt.** The prompt already says never to invent details. A small model does it anyway.
- **The words come from the loop.** An argument such as "the customer typed this" would be the model's own claim.
- **An error, not a refusal.** A `Denied` result would be explained to the customer as policy. Here something is only missing.
- **When in doubt, ask.** A wrong no costs one more question. A wrong yes sends a parcel to the wrong place.
- **The prompt is unchanged.** The result's message already says what to do, and the prompt has no room to spare in the local model's context.
- **Rejected:** an address lookup service (a new dependency, and out of scope); a second model call that judges the address (it can make the same mistake); accepting a code after the customer says yes to the model's guess (people say yes without checking).

## Checked against recorded conversations

Every saved address change in the recorded evaluation runs was checked again with the new rule. 466 of them were the change the case expected:

- **425 would still be saved**, including every one in a single-session case.
- **41 would now be refused**, all in three memory cases (mem-001, mem-002 and mem-003). There the customer gave the address in an earlier conversation and now says "send it to my new address". The code is in a saved note, which the spec does not accept as the customer's words.

One made-up code among the other changes would be refused too ("Anytown 12345").

## Known limits

- An address known only from a saved note needs its postal code typed again, as in the three cases above.
- Only the postal code is checked. A made-up street or city is not caught.
- Any whole word the customer typed can pass as the code, so a house number sent as a postal code would be accepted.
- A country without postal codes has no good answer: the store requires the field.
- The model's own text is not checked for "I changed your address" when nothing was changed. Only the loop's own replies are certain to be true.

## Interview questions

1. *Why not just tell the model to ask?* It was told never to invent details and still did. A rule in code holds whatever the model does; the message only helps it recover.
2. *How do you know the customer typed it?* The loop passes the customer's own messages to the tool. The model has no argument that reaches that field, and notes, tool results and its own replies are never in it.
3. *What if the old message no longer fits in the model's context?* Fitting only shortens the request. The list is built from the full saved history, so the code still counts.
4. *What if the order number looks like a postal code?* A number tied to "order" never counts. The same number elsewhere counts only when the words around it mark it as a postal code, or when it is the whole answer after the order was named.
5. *Why does it not open a ticket when it fails twice?* Tickets open when the store is down, a tool breaks or the policy needs a person. Here only the customer can help, so the right step is a question.
