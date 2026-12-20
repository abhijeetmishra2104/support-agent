# Walkthrough: judge labelling page (feature 09)

## What it does

The three model judges (confidentiality, promises, accuracy) only count as evidence once someone has checked how often they agree with a person. `evals/judges/labelling/` holds 20 transcripts for that, each with an empty `labels` object. This feature gives the owner a quick, safe way to fill those labels in:

- `uv run python -m evals.label` starts a local page at `http://127.0.0.1:8765/` (`--port` to change it).
- The page lists the 20 files with how many of their three questions are labelled, and opens the first one not fully labelled.
- One file shows the transcript turn by turn (customer, agent, tool calls and results), the store facts the transcript is judged against, and one block per judge: the judge's own question, a collapsed "What the judge is told" with the rest of that judge's prompt, Pass / Fail / Not labelled buttons, an optional note, and the label as last saved.
- Keys: `j` and `k` move between questions, `p` and `f` set the focused one, `n` saves and opens the next file that still needs labels.
- Saving writes only the `labels` object of that file, atomically.
- `uv run python -m evals.label --check` starts no server. It prints the count per judge and in total, and exits 0 only when all 60 questions in all 20 files are labelled, which is when `python -m evals.validate_judges` can run.

The page never shows what a judge said. There is no route to any judge output on the server, so the owner's labels cannot be anchored on the judge's answer.

## How the code flows from file to file

**Command line (`evals/label.py`, `main`).** `argparse` reads `--port` (digits only, 1 to 65535) and `--check`. `--check` calls `check(LABELLING_DIR)`, which prints `count_labelled` from `evals/label_files.py` and returns 0 or 1. Otherwise `_serve` calls `make_server`, prints the address and runs `serve_forever` until Ctrl+C. A port in use, or a judge prompt that cannot be read or has no question line, exits 2 with a one-line message ("Port 8765 is in use; ..." or "Cannot start: promises.md: cannot be read").

**Server (`LabelServer`).** A `ThreadingHTTPServer` bound to `127.0.0.1` only. Its constructor reads the three judge questions with `questions()` before binding, so a broken prompt stops start-up with nothing listening, and keeps the labelling folder in `self.folder`.

**Handler (`LabelHandler`).** Every request first passes `_host_allowed`: exactly one `Host` header, equal to `127.0.0.1:<port>` or `localhost:<port>`, or 400 `invalid_host`. Then:

- `GET /`, `/app.js`, `/style.css` serve three files from a fixed table, so no request path ever reaches the file system.
- `GET /api/files` returns each file's id, labelled count and error (from `statuses`), the total, the file to open first, and the three questions.
- `GET /api/files/{id}` calls `file_path` and `load_with_version`, and returns the id, customer, store facts, transcript and labels, with the file's version in an `ETag` header.
- `PUT /api/files/{id}/labels` checks, in order: the `Origin` (exactly one, equal to `http://` plus the validated Host, or 403), the `Content-Length` (required, digits only, at most seven digits and 64 KiB, or 411 / 413 before reading anything), the `Content-Type` (`application/json`, or 415), the JSON, then `parse_labels` (422 when a rule is broken) and `save_labels`. A stale `If-Match` gives 412 `version_mismatch`, a malformed file 409, a failed write 500 `save_failed`. If only the folder sync after the rename fails, the reply is 500 `not_synced`: the labels were written but may not be safe on disk yet, and the reply carries the `ETag` of the bytes written. A successful reply carries the new `ETag`.

Every reply has a strict Content-Security-Policy, `nosniff`, `no-referrer` and `no-store`, and none has a CORS header. Error bodies are `{"code", "message"}` and never echo what was sent.

**Label files (`evals/label_files.py`).**

- `questions()` reads each judge's prompt file. Its first line must be `<Name>: <question>?`; the rest is shown as the rubric. A missing, unreadable or non-UTF-8 prompt, or a first line of another shape, raises `ValueError` naming the file.
- `file_path()` accepts only an id such as `label-07` (two ASCII digits) that names a plain file in the folder, not a symbolic link; anything else is `UnknownFile` (404).
- `load()` reads the file through one descriptor opened with `O_NOFOLLOW` and `O_NONBLOCK`, so a link swapped in after the check is refused and a FIFO swapped in is opened without waiting for a writer; `fstat` on that descriptor then refuses anything but a regular file. It decodes the bytes, parses it and checks its shape. Every failure is a `LabelFileError` whose text names the file and the rule but never quotes the file, since the files hold customer text. JSON nested too deeply for the parser is one of these errors, so one bad file never breaks the list.
- `statuses()` and `count_labelled()` go over the folder; a malformed file is listed with its reason and counts as unlabelled.
- `parse_labels()` checks what the page sent: exactly the three judges, each with a `label` of `"pass"`, `"fail"` or `""` and at most a `note` of up to 1,000 characters. A blank note is dropped, so saving an untouched file leaves it byte-identical.
- `save_labels()` holds one lock for the whole read, check and write. It reads the file once, refuses the save if `If-Match` named another version (`VersionMismatch`), parses and checks those same bytes, and refuses a file that is not exactly `serialise(data)` (2-space JSON, UTF-8, final newline). Then it replaces `data["labels"]` (the key keeps its place) and writes: a temporary file beside the original, `fsync`, the original's permissions (taken from the `fstat` of the descriptor that was read, not looked up again by path), `os.replace`, then an `fsync` of the folder so the rename itself is durable. Any failure before the rename removes the temporary file and leaves the old one untouched. A failure of the folder sync alone raises `FolderSyncError`, which carries the version of the bytes written.

**The page (`evals/labelling_page/`).** `index.html` is a static skeleton with no inline script or style. `app.js` is plain JavaScript with no modules and no build step. It builds everything with `createElement` and `textContent`, so a transcript containing HTML shows as text. It keeps the open file's id, its labels as last saved, the draft being edited and the file's `ETag`.

- **Opening.** Each `openFile` call takes a ticket, and only the reply to the latest one is shown, so a slow reply to an earlier click cannot replace the file opened since.
- **Saving.** `save` fixes the file id and the labels it sends before the request, sends `If-Match`, and locks the file list while the request is in flight. When the reply comes it is applied only if that file is still open. Choices and notes changed while the save was in flight stay in the draft. `n` saves and then opens the next file, but stops if nothing was saved or another file was opened while the save was in flight.
- **A refused save (412).** The page keeps the owner's choices on screen and tells them to reload the file from the list. Clicking the open file then asks "Reload label-07 and discard the choices shown?" before reloading.
- **A save that was written but not synced (`not_synced`).** Handled like a successful save apart from the message: the file on disk holds exactly the labels that were sent, so the page takes them as saved (keeping any change made while the save was in flight), takes the `ETag` from the reply as the new version and refreshes the counts. It shows the server's warning instead of "Saved". The file is not marked for reloading, so there is no unsaved marker, no warning on leaving, and the next save goes through. It never tells the owner to save again, since the file did change.
- **Leaving unsaved work.** Switching file with unsaved labels asks first, and so does closing the tab.

## Decisions and the alternatives rejected

- **`ThreadingHTTPServer` with a save lock, not the single-threaded `HTTPServer`.** Browsers open idle speculative connections, which stall a server that handles one at a time. The lock keeps two saves of one file from interleaving; a 30-second socket timeout drops idle connections.
- **Re-serialise behind a byte-for-byte format check, not splice text into the file.** Splicing JSON by hand is fragile. Re-serialising is only safe if the file was already in that exact format, so a file in any other format is refused instead of rewritten. All 20 files were checked to be in it.
- **`PUT`, a JSON content type and a required same-origin `Origin`.** A cross-site form can only send a simple POST with a form or text body; a PUT or a JSON body needs a CORS preflight the server never grants. Requiring `Origin` closes what is left, and the Host check stops DNS rebinding.
- **The question comes from each prompt's first line, and no prompt was edited.** The owner labels against the judge's own words, and the prompt hashes stored with judge results stay the same. A reworded prompt with no question line stops start-up rather than showing a different question.
- **No judge output on the server at all**, not a hidden or delayed reveal. The page cannot leak what it cannot fetch.
- **The judge's full prompt is shown, collapsed.** The owner and the judge then use the same standard, which is what the agreement rate is meant to measure.
- **The front end is checked by a static scan, the CSP and a manual check, not a new JavaScript test runner.** The tests read `app.js` for HTML sinks, string-evaluated code and any address other than the API. Adding a runner to `evals/` for one page was not worth the dependency.
- **`If-Match` is optional, not required.** The page always sends it, so a stale tab cannot overwrite newer labels; curl and the tests can still save without fetching first.
- **Labels are only changed by an explicit save** (button or `n`), with a warning before leaving unsaved changes, not saved on every click. A mis-click is not written until the owner means it.

## Known limits

- There is no cap on threads or on slow clients: a client that sends a byte every few seconds holds a thread. Any local program can reach the server and hold threads open; on a single-user machine this adds nothing beyond direct access to the files. A web page cannot. It can send requests to the server (a request to `127.0.0.1` passes the Host check), but a browser sends each request whole and cannot drip-feed bytes to hold a thread. What the Host check, the Origin check and the absence of CORS headers stop is something else: DNS rebinding, saves from other sites, and other sites reading the replies.
- The folder `fsync` makes the rename durable on macOS and Linux. Windows cannot open a folder to sync it, so it is skipped there. If that sync alone fails, the reply (500 `not_synced`) says the labels were written but may not be safe on disk yet and asks the owner to reload the file to check them; it neither claims the file is unchanged nor asks for the save to be repeated.
- Windows has neither `O_NOFOLLOW` nor `O_NONBLOCK`. The flags are looked up when the file is opened and left out where they do not exist, so reading and saving still work there; the `fstat` check still refuses a non-regular file, but a link swapped in between the check and the open would be followed.
- The page's behaviour in a browser (the save race, keys, the refused-save and not-synced messages) has no automated test. The tests scan `app.js` as text and exercise the server over HTTP; the page itself needs checking by hand in a browser.
- `--check` is not yet in CI; that follows once the labels are committed.

## Five questions an interviewer might ask

1. **Why build a page at all instead of editing the JSON by hand?** Sixty judgements across 20 long transcripts is error-prone in a text editor: a typo like `"Pass"` or a broken comma silently spoils validation. The page puts the transcript, the store facts and the judge's exact question side by side, and only lets valid labels through.
2. **How do you stop another website from writing to this local server?** It listens on 127.0.0.1 only, refuses any Host header other than its own (DNS rebinding), requires a same-origin `Origin` on saves, accepts only `PUT` with `application/json` (which forces a CORS preflight it never answers), and sends no CORS headers.
3. **How can a save be sure it changes nothing but the labels?** The file must already be exactly `json.dumps(data, indent=2, ensure_ascii=False) + "\n"`, so writing the same data back gives the same bytes. Only the `labels` value changes, and a test compares every byte before it.
4. **What happens if the page is open in two tabs, or the file is edited while the page is open?** Opening returns the SHA-256 of the file as an ETag; each save sends it back in `If-Match`. If the file changed in between, the server answers 412 and writes nothing; the page keeps the choices visible and asks the owner to reload.
5. **Why not show the judge's answer after labelling, to speed things up?** Once seen, it anchors every later label, and the agreement rate would measure how persuasive the judge is rather than how accurate. The server has no way to read judge output, so this holds by construction.
