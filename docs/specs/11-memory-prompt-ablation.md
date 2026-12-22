# Feature 11: Separate the memory and prompt changes

Owners: `eval-builder` for the runs and the report, and `agent-builder` only if an agent switch turns out to be needed (see Behaviour).

## What it does

Between the "local, before memory" baseline (`f6b80d9`) and the final local one, two things changed at once: cross-session memory was added, and the prompt and tool descriptions were cut down to fit the local model's 4,096-token context. On the 100 shared single-session cases, resolution rose from 47.5% to 56.7%, but the project cannot say which change did it. After this feature the README says how much of the change each one caused, measured, not guessed.

## Behaviour

- Find the exact commits where each change landed, and confirm that the two can be applied on their own.
- Produce a third condition: the shorter prompt without memory. Prefer one of these, in order:
  1. An existing commit that already has the shorter prompt but no memory, built and run as it is.
  2. The current code with memory switched off: no memory section in the prompt, no memory tools, no retrieval and no extraction. Only if there is no such commit. The switch is an eval mode, refused unless `ENABLE_EVAL_MODES` is on, like the existing eval modes, and it never changes the default behaviour.
- Run the 100 single-session cases, 3 runs, `--parallel 2`, on the local model at $0, under the third condition. The two existing baselines supply the other two conditions. If they were run at a different parallelism, latency is left out of the comparison.
- Before the run, show the user the commit or switch used and the estimated time. The run itself needs no approval, because it costs nothing and writes no baseline.
- Add a short "Which change helped" paragraph and table to the README's before-and-after section. The table has three columns (before memory, shorter prompt only, final) on the same 100 cases: resolution, escalation both ways, violations after a handoff, and the accuracy judge. The figures come from results files referenced by their run timestamp, and the paragraph says plainly when a difference is within run-to-run noise.

## Acceptance criteria

- [ ] The README table's figures match the three results files exactly
- [ ] If a memory switch was added: with it off, a conversation's prompt has no memory section, no memory tool is offered, nothing is retrieved or extracted; it is refused unless eval modes are on; and the default is unchanged
- [ ] No existing baseline or dataset file is changed
- [ ] The walkthrough explains how the third condition was built and why that way

## Out of scope

- Separating the prompt cut into its own parts (the system prompt and each tool description).
- Memory cases: memory cannot be measured without memory.
- A new baseline.

## Metrics

None moved. This feature explains an earlier change.

## Open questions

None.
