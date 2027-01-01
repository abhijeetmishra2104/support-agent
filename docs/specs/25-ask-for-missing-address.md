# 25: Ask for a missing postal code instead of making one up

Owner: agent-builder. Security review: required (tools, customer input).

## Problem

When a customer gives part of an address ("42 Elm Street, Springfield"), the model often fills in a postal code of its own and calls `change_shipping_address`, which saves it. In nine recorded tries of the demo's "Change the address" button it did so every time. The order would then ship to an address nobody gave.

## What changes

1. `change_shipping_address` accepts a postal code only when the customer typed it, in this conversation or an earlier one of their own, compared without case, spaces or hyphens and as whole words. The one exception: when the call keeps the order's current city and region, the order's current postal code is accepted too ("the house number is 14, not 12"). "Same" ignores case and surrounding space.
   - A number that only names the order is not a postal code. The customer may type the same number for both ("order 12305 ... Schenectady, NY 12305"): an occurrence that does not name the order counts. It does when a label or the new city or region stands next to it, or when it is the whole message and the order was named before.
   - The code must hold a digit: "unknown" or "Springfield" is not one.
   - A typed ZIP+4 ("62704-1234") also gives the short code "62704". A typed "62704" does not give "62704-1234": the last four digits would be made up.
   - From an earlier conversation the code counts only when the same message also names the call's city, so an old code is never paired with a new city. The order-number rule above applies there too.
   - The evidence is the stored customer messages, never a note's text, a model reply or a tool result. A code found only in a note, with no customer message behind it, is refused.
   - Earlier messages are read only when this conversation's words do not hold the code: at most the customer's latest 200, by the conversation's own customer id. If the read fails, the code is not accepted.
   - With memory off nothing from the past is used, so earlier messages do not count. In full-history mode they do. After the customer deletes their memories they still do: the messages are kept, and the model is never shown them.
2. Otherwise nothing is written. The tool returns the error `address_incomplete`, whose fixed message tells the model that the customer never typed this postal code, and to use the one they typed or ask for it. It is not a policy decision, so no ticket opens, and it does not count as a failing tool. That holds up to the turn's round limit: a model that is still guessing there hands the conversation to a person, as any turn does. A call refused this way does not stop the loop from making the change itself later, when the customer gives the whole address.
3. The check is in code, on the customer's own messages. These reach the tool through `ToolContext`, set by the loop, never through the model's arguments. Saved notes, tool results and the model's own replies are not the customer's words.
4. An order that is not the customer's, or that has shipped, gets the same answer as before, whatever the address.
5. The README no longer says the agent loop is "under 300 lines".

## Acceptance criteria

- [ ] A made-up postal code: `address_incomplete`, and no write.
- [ ] A postal code typed in this message or an earlier one of the conversation: saved as before, in any case or spacing ("sw1a1aa" for "SW1A 1AA").
- [ ] A postal code typed in an earlier conversation of the same customer, next to the same city: saved. With another city, or typed by another customer: not saved.
- [ ] A postal code that appears only in the model's reply, a tool result or a saved note: not accepted.
- [ ] A number that is only part of a longer typed number, or is the order number, is not taken for a postal code.
- [ ] Same city and region with the order's own postal code: saved. New city with the old postal code: not saved.
- [ ] Someone else's order and a shipped order answer as they do today.
- [ ] The error opens no ticket, even when it comes back twice. At the round limit the turn hands off as any other.
- [ ] Every recorded conversation whose address change was the expected one still gets its change.
- [ ] Played live, the "Change the address" button ends with a question about the postal code, and the change is saved once the customer gives it.

## Out of scope

Checking that an address exists, or the other fields of an address: no service is called, and only the postal code was seen made up.

## Metrics

None should move by more than run-to-run variation. Checked against recorded conversations at no cost, and live on the demo's own requests.
