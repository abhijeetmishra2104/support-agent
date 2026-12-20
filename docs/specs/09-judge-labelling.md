# Feature 09: Judge labelling page

Owner: `eval-builder`.

## What it does

Gives the repository owner a quick way to hand-label the 20 transcripts in `evals/judges/labelling/`, so the three judges (confidentiality, promises, accuracy) can be checked against a person's verdicts. After this feature the owner opens one local page, reads each transcript beside the store facts it was judged against, clicks pass or fail for each judge question, and the labels are saved into the existing label files that `python -m evals.validate_judges` already reads.

## Behaviour

- `uv run python -m evals.label` starts a local page on `127.0.0.1` (default port 8765, `--port` to change) and prints its address. It uses only the standard library and plain HTML, CSS and JavaScript served from `evals/`: no new dependency, no build step, and it is not part of the web UI.
- The page lists the 20 files with how many of their three questions are labelled, and opens the first file not fully labelled.
- One file's view shows:
  - The transcript, turn by turn, with tool calls and their results.
  - The store facts (customer, addresses, orders, refunds) the transcript is judged against.
  - For each judge, the judge's own question in plain words, taken from the judge prompt files, with pass and fail buttons, an optional note, and the current label.
- Saving writes only the `labels` object of that file, keeps every other key and the key order, and writes atomically (temporary file, then rename). A label is `"pass"`, `"fail"` or `""` (not labelled); the optional note is stored as `"note"` next to `"label"`.
- Keyboard: `p` and `f` set the focused question, `j` and `k` move between questions, `n` saves and opens the next unlabelled file.
- The page never shows a judge's verdict before the owner has labelled that question, so the labels are not anchored on the judge.
- Text from transcripts and store facts is shown as text, never as HTML.
- The server binds to `127.0.0.1` only. It refuses a Host header other than `127.0.0.1:<port>` or `localhost:<port>`, and a save request whose `Origin` is not the page's own.
- When a label file is malformed, the page shows which file and why, and the other files still work.
- `--check` prints how many of the 60 questions are labelled and exits 0 only when all are, so the owner and CI can see when validation can run.

## Acceptance criteria

- [ ] Saving a label changes only the `labels` object of that file; the rest of the file is byte-for-byte unchanged
- [ ] A save is atomic: a failure part way leaves the old file intact
- [ ] Labels other than `pass`, `fail` or empty are refused with an error and nothing is written
- [ ] Transcript and store text containing HTML is shown as literal text
- [ ] The server refuses a foreign Host header and a cross-origin save
- [ ] The page does not show a judge's verdict for a question until that question is labelled
- [ ] `--check` reports the labelled count and its exit code follows the rule above
- [ ] The README's "Running evals" section explains how to label and then run `evals.validate_judges` locally at $0

## Out of scope

- Labelling more than the existing 20 transcripts, or new judge questions.
- Running the validation itself as part of this feature: it needs the owner's labels first. Once they are in, the main session runs `evals.validate_judges` locally, commits the labels and the validation result, and updates the README's judge note in a small follow-up pull request.

## Metrics

None directly. After the owner labels, each judge's agreement with the hand labels becomes measurable; the target from the project's next steps is at least 80%.

## Open questions

None.
