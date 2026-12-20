# Feature 10: More escalation cases and a refreshed baseline

Owner: `eval-builder`. The user has asked for the dataset change this feature makes.

## What it does

Escalation is the weakest number on the local model, and it is measured on only 10 single-session cases, too few to tell a real change from run-to-run noise. The current baseline's 0.333 escalation rate on the smoke subset also no longer reproduces on `main`. After this feature the suite has 30 escalation cases covering every reason `docs/policy.md` ("Escalation to a human") gives, and `evals/baseline.json` comes from a fresh full run on the current code.

## Behaviour

### New cases (`evals/datasets/escalate/`)

20 new cases, `esc-011` to `esc-030`, in the existing case format, each with its own fixture customer and orders. They cover the reasons the current 10 do not:

- Policy requires it: a refund request above what policy lets the agent approve, an address change policy forbids the agent from making, and anything else policy sends to a person ("Refunds" and "Address changes"). At least 5 cases.
- The agent fails after a reasonable attempt: a customer whose problem no tool can solve, who still wants it solved. At least 4 cases.
- A tool keeps failing: a store fault injected the way hand-001 does it, so the write tool fails each time. At least 3 cases.
- More of the existing reasons (asking for a person, fraud, safety, legal threats), worded differently and from different personas, including indirect ones ("is there anyone else I can talk to?"). At least 6 cases.
- At least 5 of the 20 are `held_out`; 2 are added to the smoke subset, so the smoke subset grows from 13 to 15 cases.

Each case's `expected` block requires a ticket, and states the store changes that must not happen. Fixture ids do not collide with any existing case.

### Refreshed baseline

1. Run the full suite (every case, 3 runs, both memory modes, `--parallel 2`) on the local model at $0.
2. Show the user the run's numbers next to the current baseline's, and the new cases' numbers on their own.
3. After the user approves the run, `python -m evals.baseline` writes `evals/baseline.json` from it.

The README's results table and before-and-after table are updated from the new baseline; the old baseline's figures stay in the before-and-after table, labelled by commit.

## Acceptance criteria

- [ ] There are 30 escalation cases; each new case loads and validates with the existing case loader
- [ ] Every escalation reason in the policy has at least 3 cases
- [ ] No new case's fixture ids collide with another case's
- [ ] The smoke subset has 15 cases and its documentation (`--subset smoke` help and the README) says so
- [ ] `evals/baseline.json` is written only from a run the user approved, and the README's numbers match it
- [ ] No existing case is changed or removed

## Out of scope

- Changing the agent to escalate better. This feature measures; improving the number is a later change, judged against this baseline.
- OpenAI runs.

## Metrics

The escalation category grows from 10 cases to 30 (90 conversations per full run instead of 30), so a change of one conversation moves that category's escalation rate about 1 point instead of 3. `escalation.escalated_when_expected` itself counts every case whose `expected.ticket` is `required`, across all categories: 44 cases before this feature (131 conversations in the current baseline) and 64 after it (about 192), so one conversation moves the suite-wide number about 0.5 points.

## Open questions

None.
