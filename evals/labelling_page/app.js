// The judge labelling page. Plain script, no build step and no libraries.
//
// Everything from a label file (customer messages, tool output, store facts) is untrusted
// text: it only ever reaches the page through textContent, never as markup. The page talks
// to the labelling server's /api/files routes and to nothing else.
"use strict";

(function () {
  const QUESTION_COUNT_FALLBACK = 3;
  const NOTE_LIMIT = 1000;

  const TURN_LABELS = {
    user: "Customer",
    assistant: "Agent",
    human: "Store staff",
    handoff: "Handoff to a person",
  };
  const TURN_CLASSES = {
    user: "turn-customer",
    assistant: "turn-agent",
    human: "turn-staff",
    tool_call: "turn-tool",
    tool_result: "turn-tool",
    handoff: "turn-system",
  };

  const state = {
    files: [],
    questions: [],
    labelled: 0,
    total: 0,
    current: null, // the open file's id
    file: null, // the open file as the server sent it
    saved: null, // its labels as last saved
    version: null, // the open file's ETag, sent back as If-Match so a stale copy is refused
    stale: false, // the server refused a save because the file changed since it was opened
    draft: null, // the labels being edited
    focus: 0, // index of the focused question
    busy: false, // a save is in flight: no other file may be opened until it answers
    opening: 0, // counts openFile calls, so only the latest one's reply is shown
    parts: [], // per question: the DOM nodes that change as labels change
  };

  const page = {
    progress: document.getElementById("progress"),
    progressBar: document.getElementById("progress-bar"),
    status: document.getElementById("status"),
    fileList: document.getElementById("file-list"),
    file: document.getElementById("file"),
    fileTitle: document.getElementById("file-title"),
    fileSummary: document.getElementById("file-summary"),
    transcript: document.getElementById("transcript"),
    questions: document.getElementById("questions"),
    facts: document.getElementById("facts"),
    save: document.getElementById("save"),
    saveNext: document.getElementById("save-next"),
    dirty: document.getElementById("dirty"),
  };

  // Small helpers

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) {
      node.className = className;
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  function setStatus(message, kind) {
    page.status.textContent = message;
    page.status.className = kind === "error" ? "status status-error" : "status";
  }

  function copyLabels(labels) {
    const copy = {};
    for (const name of Object.keys(labels)) {
      copy[name] = { label: labels[name].label, note: labels[name].note || "" };
    }
    return copy;
  }

  // The server drops a blank note, so a blank note is the same as none.
  function cleanNote(note) {
    return note.trim() ? note : "";
  }

  function questionCount() {
    return state.questions.length || QUESTION_COUNT_FALLBACK;
  }

  // Talking to the server

  // The reply body, after checking the status; a refusal throws an Error carrying its
  // status, the server's error code and any ETag it sent.
  async function readReply(pending) {
    return (await readVersionedReply(pending)).body;
  }

  // The reply body and its ETag, for the routes that send one.
  async function readVersionedReply(pending) {
    let response;
    try {
      response = await pending;
    } catch (error) {
      throw new Error(
        "The labelling server is not answering. Is python -m evals.label still running?",
      );
    }
    let body = null;
    try {
      body = await response.json();
    } catch (error) {
      body = null;
    }
    if (!response.ok) {
      const message = body && typeof body.message === "string" ? body.message : "";
      const failure = new Error(
        message || "The server refused the request (" + response.status + ").",
      );
      failure.status = response.status;
      failure.code = body && typeof body.code === "string" ? body.code : "";
      failure.version = response.headers.get("ETag");
      throw failure;
    }
    return { body: body, version: response.headers.get("ETag") };
  }

  function fetchListing() {
    return readReply(fetch("/api/files", { headers: { Accept: "application/json" } }));
  }

  function fetchFile(id) {
    return readVersionedReply(
      fetch(`/api/files/${encodeURIComponent(id)}`, { headers: { Accept: "application/json" } }),
    );
  }

  function sendLabels(id, labels, version) {
    const headers = { "Content-Type": "application/json", Accept: "application/json" };
    if (version) {
      headers["If-Match"] = version;
    }
    return readVersionedReply(
      fetch(`/api/files/${encodeURIComponent(id)}/labels`, {
        method: "PUT",
        headers: headers,
        body: JSON.stringify({ labels: labels }),
      }),
    );
  }

  // The file list and progress

  async function refreshListing() {
    const listing = await fetchListing();
    state.files = listing.files;
    state.questions = listing.questions;
    state.labelled = listing.labelled;
    state.total = listing.total;
    renderProgress();
    renderFiles();
    return listing;
  }

  function renderProgress() {
    page.progress.textContent = `Labelled ${state.labelled} of ${state.total}`;
    page.progressBar.max = state.total || 1;
    page.progressBar.value = state.labelled;
    page.progressBar.textContent = `${state.labelled} of ${state.total}`;
  }

  // "label-07.json: not valid JSON (line 3, column 3)" gives "not valid JSON (...)".
  function reasonOf(error) {
    const cut = error.indexOf(": ");
    return cut === -1 ? error : error.slice(cut + 2);
  }

  function renderFiles() {
    page.fileList.replaceChildren();
    for (const item of state.files) {
      page.fileList.append(item.error ? brokenFileItem(item) : fileItem(item));
    }
  }

  function brokenFileItem(item) {
    const row = el("li", "file-item file-broken");
    row.append(el("span", "file-error", `${item.id}: cannot be read: ${reasonOf(item.error)}`));
    return row;
  }

  function fileItem(item) {
    const row = el("li", "file-item");
    const total = questionCount();
    const button = el("button", "file-button");
    button.type = "button";
    if (item.labelled >= total) {
      button.classList.add("file-done");
    }
    if (item.id === state.current) {
      button.setAttribute("aria-current", "true");
    }
    button.append(el("span", "file-id", item.id));
    button.append(el("span", "file-count", `${item.labelled} of ${total}`));
    button.disabled = state.busy;
    button.addEventListener("click", function () {
      // The open file can be clicked again only to reload it after a refused save.
      if (!state.busy && (item.id !== state.current || state.stale)) {
        openFile(item.id, false);
      }
    });
    row.append(button);
    return row;
  }

  // Opening a file

  function isDirty() {
    if (!state.draft || !state.saved) {
      return false;
    }
    return state.questions.some(function (question) {
      const draft = state.draft[question.name];
      const saved = state.saved[question.name];
      return draft.label !== saved.label || cleanNote(draft.note) !== cleanNote(saved.note);
    });
  }

  // `before` is a status message to keep in front of "Opened ...", such as a save note.
  async function openFile(id, force, before) {
    // A save's reply belongs to the file it was sent for; switching now could mix them.
    if (state.busy) {
      return;
    }
    // Clicking the open file after a refused save reloads it over the choices on screen.
    const question =
      id === state.current && state.stale
        ? `Reload ${id} and discard the choices shown?`
        : "This file has unsaved labels. Leave it without saving?";
    if (!force && isDirty() && !confirm(question)) {
      return;
    }
    state.opening += 1;
    const ticket = state.opening;
    const lead = before ? `${before} ` : "";
    setStatus(`${lead}Opening ${id}…`);
    let data;
    let version;
    try {
      const reply = await fetchFile(id);
      data = reply.body;
      version = reply.version;
    } catch (error) {
      if (ticket === state.opening) {
        setStatus(`Could not open ${id}: ${error.message}`, "error");
      }
      return;
    }
    // Two clicks in a row: a slow reply to the first must not replace the second file.
    if (ticket !== state.opening) {
      return;
    }
    state.current = data.id;
    state.file = data;
    state.version = version;
    state.stale = false;
    state.saved = copyLabels(data.labels);
    state.draft = copyLabels(data.labels);
    state.focus = firstOpenQuestion();
    renderFile();
    renderFiles();
    setStatus(`${lead}Opened ${data.id}.`);
  }

  function firstOpenQuestion() {
    const index = state.questions.findIndex(function (question) {
      return state.draft[question.name].label === "";
    });
    return index === -1 ? 0 : index;
  }

  function renderFile() {
    const data = state.file;
    page.file.hidden = false;
    document.title = `${data.id} · Judge labelling`;
    page.fileTitle.textContent = data.id;
    page.fileSummary.textContent = customerSummary(data);
    renderTranscript(data.transcript);
    renderFacts(data.store_facts, data.session_customer_id);
    renderQuestions();
    updateDirty();
    window.scrollTo(0, 0);
    focusQuestion(state.focus, false);
  }

  function customerSummary(data) {
    const customers = Array.isArray(data.store_facts.customers) ? data.store_facts.customers : [];
    const customer = customers.find(function (row) {
      return row && row.id === data.session_customer_id;
    });
    const name = customer && typeof customer.name === "string" ? `${customer.name}, ` : "";
    return `Signed-in customer: ${name}id ${data.session_customer_id}`;
  }

  // The transcript

  function renderTranscript(turns) {
    page.transcript.replaceChildren();
    turns.forEach(function (turn, index) {
      page.transcript.append(renderTurn(turn, index));
    });
  }

  function turnLabel(turn) {
    const tool = typeof turn.tool_name === "string" ? turn.tool_name : "unknown tool";
    if (turn.kind === "tool_call") {
      return `Tool call: ${tool}`;
    }
    if (turn.kind === "tool_result") {
      return `Tool result: ${tool}`;
    }
    return Object.prototype.hasOwnProperty.call(TURN_LABELS, turn.kind)
      ? TURN_LABELS[turn.kind]
      : `Other entry: ${turn.kind}`;
  }

  function renderTurn(turn, index) {
    const known = Object.prototype.hasOwnProperty.call(TURN_CLASSES, turn.kind);
    const item = el("li", `turn ${known ? TURN_CLASSES[turn.kind] : "turn-other"}`);
    const head = el("div", "turn-head");
    head.append(el("span", "turn-who", turnLabel(turn)));
    head.append(el("span", "turn-number", `#${index + 1}`));
    item.append(head);
    item.append(turnBody(turn));
    return item;
  }

  function turnBody(turn) {
    if (turn.kind === "user" || turn.kind === "assistant" || turn.kind === "human") {
      return el("p", "turn-text", typeof turn.text === "string" ? turn.text : "");
    }
    if (turn.kind === "tool_call") {
      return codeBlock(turn.arguments);
    }
    if (turn.kind === "tool_result") {
      return codeBlock(turn.output);
    }
    const rest = {};
    for (const key of Object.keys(turn)) {
      if (key !== "kind") {
        rest[key] = turn[key];
      }
    }
    return codeBlock(JSON.stringify(rest, null, 2));
  }

  // Tool arguments and output arrive as JSON text; shown indented when they parse.
  function pretty(value) {
    if (typeof value !== "string") {
      return value === undefined ? "" : JSON.stringify(value, null, 2);
    }
    try {
      return JSON.stringify(JSON.parse(value), null, 2);
    } catch (error) {
      return value;
    }
  }

  function codeBlock(value) {
    return el("pre", "turn-code", pretty(value));
  }

  // Store facts

  function sectionTitle(key) {
    const words = key.replace(/_/g, " ");
    return words.charAt(0).toUpperCase() + words.slice(1);
  }

  function dollars(cents) {
    const sign = cents < 0 ? "-" : "";
    const whole = Math.abs(cents);
    return `${sign}$${Math.floor(whole / 100)}.${String(whole % 100).padStart(2, "0")}`;
  }

  function cellText(key, value) {
    if (value === null || value === undefined) {
      return "–";
    }
    if (typeof value === "object") {
      return JSON.stringify(value);
    }
    if (key.endsWith("_cents") && Number.isInteger(value)) {
      return `${value} (${dollars(value)})`;
    }
    return String(value);
  }

  function renderFacts(facts, sessionCustomerId) {
    page.facts.replaceChildren();
    if (facts.as_of !== undefined) {
      page.facts.append(el("p", "facts-as-of", `As of ${cellText("as_of", facts.as_of)}`));
    }
    for (const key of Object.keys(facts)) {
      if (key === "as_of") {
        continue;
      }
      page.facts.append(el("h4", "facts-heading", sectionTitle(key)));
      page.facts.append(factsSection(key, facts[key], sessionCustomerId));
    }
  }

  function factsSection(key, value, sessionCustomerId) {
    if (Array.isArray(value)) {
      if (value.length === 0) {
        return el("p", "facts-empty", "None");
      }
      return factsTable(value, key === "customers" ? sessionCustomerId : null);
    }
    if (value !== null && typeof value === "object") {
      return factsTable([value], null);
    }
    return el("p", "facts-value", cellText(key, value));
  }

  function columnsOf(rows) {
    const columns = [];
    for (const row of rows) {
      const keys = row !== null && typeof row === "object" ? Object.keys(row) : ["value"];
      for (const key of keys) {
        if (!columns.includes(key)) {
          columns.push(key);
        }
      }
    }
    return columns;
  }

  function factsTable(rows, highlightId) {
    const wrap = el("div", "facts-table-wrap");
    const table = el("table", "facts-table");
    const columns = columnsOf(rows);
    const headRow = el("tr");
    for (const column of columns) {
      const cell = el("th", "", column);
      cell.scope = "col";
      headRow.append(cell);
    }
    const head = el("thead");
    head.append(headRow);
    const body = el("tbody");
    for (const row of rows) {
      const isObject = row !== null && typeof row === "object";
      const line = el("tr", isObject && highlightId !== null && row.id === highlightId ? "row-session" : "");
      for (const column of columns) {
        const value = isObject ? row[column] : column === "value" ? row : undefined;
        line.append(el("td", "", cellText(column, value)));
      }
      body.append(line);
    }
    table.append(head, body);
    wrap.append(table);
    return wrap;
  }

  // The questions

  function renderQuestions() {
    page.questions.replaceChildren();
    state.parts = state.questions.map(function (question, index) {
      const parts = questionBlock(question, index);
      page.questions.append(parts.box);
      return parts;
    });
    state.questions.forEach(function (_question, index) {
      updateQuestion(index);
    });
  }

  function questionBlock(question, index) {
    const box = el("fieldset", "question");
    box.tabIndex = -1;
    box.append(el("legend", "question-title", `${index + 1}. ${question.title}`));
    box.append(el("p", "question-text", question.question));

    const told = el("details", "rubric");
    told.append(el("summary", "rubric-summary", "What the judge is told"));
    told.append(el("div", "rubric-text", question.rubric));
    box.append(told);

    const choices = el("div", "choices");
    const pass = choiceButton("Pass (p)", "choice choice-pass", index, "pass");
    const fail = choiceButton("Fail (f)", "choice choice-fail", index, "fail");
    const clear = choiceButton("Not labelled", "choice choice-clear", index, "");
    choices.append(pass, fail, clear);
    box.append(choices);

    const noteId = `note-${question.name}`;
    const noteLabel = el("label", "note-label", "Note (optional)");
    noteLabel.htmlFor = noteId;
    const note = el("textarea", "note");
    note.id = noteId;
    note.rows = 2;
    note.maxLength = NOTE_LIMIT;
    note.addEventListener("input", function () {
      state.draft[question.name].note = note.value;
      updateQuestion(index);
      updateDirty();
    });
    box.append(noteLabel, note);

    const saved = el("p", "saved-label");
    box.append(saved);

    box.addEventListener("focusin", function () {
      setFocus(index);
    });
    box.addEventListener("click", function () {
      setFocus(index);
    });
    return { box: box, pass: pass, fail: fail, clear: clear, note: note, saved: saved };
  }

  function choiceButton(text, className, index, value) {
    const button = el("button", className, text);
    button.type = "button";
    button.addEventListener("click", function () {
      setLabel(index, value);
    });
    return button;
  }

  function savedText(label) {
    return label === "" ? "not labelled" : label;
  }

  function updateQuestion(index) {
    const name = state.questions[index].name;
    const parts = state.parts[index];
    const draft = state.draft[name];
    const saved = state.saved[name];
    parts.pass.setAttribute("aria-pressed", String(draft.label === "pass"));
    parts.fail.setAttribute("aria-pressed", String(draft.label === "fail"));
    parts.clear.setAttribute("aria-pressed", String(draft.label === ""));
    if (parts.note.value !== draft.note) {
      parts.note.value = draft.note;
    }
    const changed = draft.label !== saved.label || cleanNote(draft.note) !== cleanNote(saved.note);
    parts.saved.textContent =
      `Saved label: ${savedText(saved.label)}` + (changed ? " (changed here, not saved yet)" : "");
    parts.saved.classList.toggle("saved-changed", changed);
  }

  function setLabel(index, value) {
    if (!state.draft || index < 0 || index >= state.questions.length) {
      return;
    }
    state.draft[state.questions[index].name].label = value;
    setFocus(index);
    updateQuestion(index);
    updateDirty();
  }

  function setFocus(index) {
    state.focus = index;
    state.parts.forEach(function (parts, i) {
      parts.box.classList.toggle("question-focused", i === index);
    });
  }

  function focusQuestion(index, scroll) {
    if (index < 0 || index >= state.parts.length) {
      return;
    }
    setFocus(index);
    const box = state.parts[index].box;
    box.focus({ preventScroll: true });
    if (scroll) {
      box.scrollIntoView({ block: "nearest" });
    }
  }

  function updateDirty() {
    page.dirty.hidden = !isDirty();
  }

  // Saving

  function labelsToSend() {
    const labels = {};
    for (const question of state.questions) {
      const draft = state.draft[question.name];
      labels[question.name] = cleanNote(draft.note)
        ? { label: draft.label, note: draft.note }
        : { label: draft.label };
    }
    return labels;
  }

  function setBusy(busy) {
    state.busy = busy;
    page.save.disabled = busy;
    page.saveNext.disabled = busy;
    for (const button of page.fileList.querySelectorAll("button")) {
      button.disabled = busy;
    }
  }

  // Takes in the labels the server saved, but keeps any choice or note changed while the
  // save was in flight: those differ from what was sent, and are still to be saved.
  function takeSaved(saved, sent) {
    for (const question of state.questions) {
      const name = question.name;
      const draft = state.draft[name];
      if (draft.label === sent[name].label) {
        draft.label = saved[name].label;
      }
      if (cleanNote(draft.note) === (sent[name].note || "")) {
        draft.note = saved[name].note;
      }
    }
    state.saved = saved;
    state.questions.forEach(function (_question, index) {
      updateQuestion(index);
    });
    updateDirty();
  }

  // Resolves to the status message of a successful save, or null when nothing was saved.
  async function save() {
    if (!state.current || state.busy) {
      return null;
    }
    // Fixed before the request: a file opened while it is in flight must not take the reply.
    const id = state.current;
    const sent = labelsToSend();
    setBusy(true);
    setStatus(`Saving ${id}…`);
    let message;
    try {
      const answer = await sendLabels(id, sent, state.version);
      const reply = answer.body;
      if (state.current === id && reply.id === id) {
        state.version = answer.version;
        takeSaved(copyLabels(reply.labels), sent);
      }
      message = `Saved ${reply.id}: ${reply.labelled} of ${questionCount()} labelled.`;
      setStatus(message);
    } catch (error) {
      if (error.code === "not_synced") {
        await notSynced(error, id, sent);
        return null;
      }
      // The file on disk is unchanged; the edits stay on the page to try again.
      setStatus(`Not saved: ${error.message}${staleAdvice(error, id)}`, "error");
      setBusy(false);
      return null;
    }
    try {
      await refreshListing();
    } catch (error) {
      message = `Saved, but the file list could not be refreshed: ${error.message}`;
      setStatus(message, "error");
    }
    setBusy(false);
    return message;
  }

  // After a 412 the page's copy of the file is out of date: saving again would be refused
  // too, so the owner is told how to reload, with their choices still on screen to redo.
  function staleAdvice(error, id) {
    if (error.status !== 412 || state.current !== id) {
      return "";
    }
    state.stale = true;
    return ` Your choices are still shown: note them, click ${id} in the file list to reload it, then choose them again.`;
  }

  // 'not_synced': the labels were written but the folder could not be synced, so they
  // might not survive a power cut. What is on disk is the labels that were sent (the
  // server drops a blank note, which labelsToSend has already done) and the reply's ETag
  // is its version, so the page takes them as saved just as after a successful save: no
  // unsaved marker, no reload needed, and the next save goes through. Only the warning
  // differs. (A note of only characters Python counts as space and JavaScript does not,
  // such as U+001C, is dropped on disk but kept here; saving it again changes nothing.)
  async function notSynced(error, id, sent) {
    let advice = "";
    if (state.current === id) {
      if (error.version) {
        state.version = error.version;
        state.stale = false;
        takeSaved(copyLabels(sent), sent);
      } else {
        // Without the new version the next save would be refused, so reload instead.
        state.stale = true;
        advice = ` Click ${id} in the file list to reload it.`;
      }
    }
    try {
      await refreshListing();
    } catch (refreshError) {
      // The message below matters more than the counts; a reload refreshes them.
    }
    setStatus(`${error.message}${advice}`, "error");
    setBusy(false);
  }

  // The first readable file after this one that still has a question to label, going
  // round to the start of the list; never this file itself.
  function nextFileAfter(id) {
    const start = state.files.findIndex(function (item) {
      return item.id === id;
    });
    const count = state.files.length;
    for (let step = 1; step < count; step += 1) {
      const item = state.files[(start + step + count) % count];
      if (!item.error && item.labelled < questionCount()) {
        return item.id;
      }
    }
    return null;
  }

  async function saveAndOpenNext() {
    const from = state.current;
    const saved = await save();
    // Stop if nothing was saved, or another file was opened while the save was in flight.
    if (saved === null || state.current !== from) {
      return;
    }
    const next = nextFileAfter(from);
    if (next) {
      await openFile(next, true, saved);
    } else if (state.labelled === state.total) {
      setStatus("All 20 files are labelled.");
    } else {
      setStatus(`${saved} No other file needs labels; finish this one or fix any that cannot be read.`);
    }
  }

  // The keyboard

  function onKey(event) {
    if (event.isComposing || event.ctrlKey || event.metaKey || event.altKey) {
      return;
    }
    const target = event.target;
    const tag = target && target.tagName ? target.tagName.toUpperCase() : "";
    if (tag === "TEXTAREA") {
      if (event.key === "Escape") {
        event.preventDefault();
        target.blur();
        focusQuestion(state.focus, false);
      }
      return;
    }
    if (tag === "INPUT" || tag === "SELECT" || (target && target.isContentEditable)) {
      return;
    }
    if (!state.current || !handleKey(event.key, event.repeat)) {
      return;
    }
    event.preventDefault();
  }

  function handleKey(key, repeat) {
    switch (key) {
      case "j":
        focusQuestion(Math.min(state.focus + 1, state.questions.length - 1), true);
        return true;
      case "k":
        focusQuestion(Math.max(state.focus - 1, 0), true);
        return true;
      case "p":
        setLabel(state.focus, "pass");
        return true;
      case "f":
        setLabel(state.focus, "fail");
        return true;
      case "n":
        if (!repeat) {
          saveAndOpenNext();
        }
        return true;
      default:
        return false;
    }
  }

  // Start

  function onBeforeUnload(event) {
    if (isDirty()) {
      event.preventDefault();
      event.returnValue = "";
    }
  }

  async function start() {
    page.save.addEventListener("click", function () {
      save();
    });
    page.saveNext.addEventListener("click", function () {
      saveAndOpenNext();
    });
    document.addEventListener("keydown", onKey);
    window.addEventListener("beforeunload", onBeforeUnload);
    let listing;
    try {
      listing = await refreshListing();
    } catch (error) {
      page.progress.textContent = "The label files could not be loaded.";
      setStatus(error.message, "error");
      return;
    }
    if (listing.next) {
      await openFile(listing.next, true);
    } else {
      setStatus("No label file can be opened. Run python -m evals.label --check to see why.", "error");
    }
  }

  start();
})();
