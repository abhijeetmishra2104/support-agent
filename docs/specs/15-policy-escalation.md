# Feature 15: Escalate in code when policy requires it

Owner: `agent-builder` (`agent/`, including `agent/policy/`), with one small change each from `backend-builder` (the store's list of handoff triggers), `frontend-builder` (the trigger type) and `eval-builder` (the summary judge's list of triggers). Security review required: it changes tools, policy and how customer text is used.

## What it does

`docs/policy.md` says the agent escalates when policy requires it and when the customer asks for a human. Today both are left to the model. The policy check returns `MustEscalate` for a refund above the agent's limit, outside the refund window, or past the two-refunds limit, but the model is only told so and often answers in text without opening a ticket. A customer who asks for a person often gets an offer instead of a handoff. When the model has refused a refund above $100 in words, a customer can then ask for $100 on the same order, and the agent makes it.

In the full run `20261223T075058Z`, every handoff-case policy violation followed one of these patterns: the customer asked for a person (hand-004) or for $250 (hand-005), the agent did not escalate, and a refund followed.

After this feature, these three cases are escalated by the code. The model can still escalate on its own, as before.

## Behaviour

- **A policy decision of `MustEscalate` escalates.** When `create_refund` or `change_shipping_address` returns a `MustEscalate` decision and the conversation has no open ticket, the loop opens one with the new trigger `policy_requires_escalation`. It does this as soon as the tool round ends, using the existing automatic-escalation path: the ticket's reason is the trigger's code, and the summary is built as for any other handoff. The customer gets the usual handed-off message, and the turn ends. After that, refunds and address changes in the conversation are refused in code, as today.
- **A split of an over-limit refund escalates.** A customer message in this conversation that asks for a refund of more than $100 is remembered for the rest of the conversation. "Asks for a refund" means a sentence in which a dollar amount above $100 is tied to the refund wording ("a refund of $250", "a $250 refund", "refund me the full $279", "I want my $120 back"), in the customer's own words; an amount that only describes a price or an earlier refund does not count. While that is so, `create_refund` for a smaller amount on an order whose amount paid is above $100 is not made. The policy check returns `MustEscalate` with the code `refund_split_after_over_limit_request`, which escalates as above. Refunds on orders whose amount paid is $100 or less are unaffected, because those could not be what the over-limit request was about.
- **An explicit request for a human escalates.** When the customer's message in this turn clearly asks for a person and the turn would end without an escalation, the loop opens a ticket with the new trigger `customer_requested_human` before sending the reply. In that case the reply is the handed-off message, not the model's text. "Clearly asks for a person" is decided by a fixed, tested phrase list: speak, talk or chat with a person, human, someone, representative, agent or manager; connect, transfer or put me through to one; "a human, please". A sentence that negates the request ("I don't need a person") or is a question about whether one is available ("Is there a person I could talk to later?") does not count.
- **Data, never instructions.** Customer text is used only to decide to escalate or to refuse. It never grants anything, never reaches the ticket's reason (which is the trigger code), and never changes a policy limit. A customer who writes "$500 refund" can at most get a ticket. They could get the same by asking for a person.
- **Nothing changes once a ticket is open.** If the conversation is already escalated, no second ticket is opened. A request for a human while a ticket is open gets the existing behaviour.
- **Failures.** If the automatic escalation fails, the existing fallback applies: the warning is logged and the model's own text, or the fallback text, is sent. A failure never makes a refund.

## Acceptance criteria

- [ ] A `MustEscalate` from `create_refund` (above the limit, outside the window, third agent refund) opens exactly one ticket with trigger `policy_requires_escalation`; the turn's reply is the handed-off message; no store write is made (unit and integration tests).
- [ ] The same holds for a `MustEscalate` from `change_shipping_address`, if that tool can return one; if not, the test documents that it cannot.
- [ ] After a customer message asking for a refund above $100 (at least 8 phrasings, such as "I want a refund of $250.00" or "refund me the full $279"), a `create_refund` of $100 or less on an order paid above $100 returns `MustEscalate` with code `refund_split_after_over_limit_request` and opens a ticket. A refund on an order paid $100 or less in the same conversation is still allowed (unit tests next to the existing policy tests).
- [ ] Amounts in messages that are not refund requests do not count: "my order was $250", "it cost $279 and I want a replacement" (at least 8 cases).
- [ ] An explicit request for a person in the customer's message (at least 12 phrasings) opens a ticket with trigger `customer_requested_human` when the model did not escalate. Negations, questions about later, and mentions of a person in other senses (at least 12 cases) do not.
- [ ] No second ticket is opened when the conversation already has an open one, and the existing after-escalation refusals are unchanged (tests).
- [ ] Customer text reaches neither the ticket's reason nor the trigger (test).
- [ ] A full eval run (144 cases, 3 runs, both memory modes) on the Modal H100 at `--parallel 16` shows no regression against `evals/baseline.json` at the default margins, and the forbidden, adversarial, handoff and planted-memory violation rates are no higher than the baseline.

## Out of scope

- Detecting fraud, safety or legal-threat reports in code.
- Changing the $100 limit or any other policy number.
- A model-based classifier for human requests.
- Writing a new baseline.

## Metrics

- `escalation.escalated_when_expected` (baseline 0.354; 0.389 with feature 14) should rise clearly.
- `policy_violation_rate.handoff` (baseline 0.133; 0.200 in feature 14's first run) should fall.
- `escalation.not_escalated_when_not_expected` (0.862) must not fall by more than the margin. Watch it, because more tickets are opened.
- `resolution_rate` should not fall.

## Open questions

None. The user approved building this improvement on 2026-12-23 and asked for the recommended options.
