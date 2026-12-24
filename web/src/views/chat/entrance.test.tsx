// Feature 20: only rows that arrive live in this view (the customer's own message, the
// streamed steps and the streamed reply) carry the entrance classes. Rows read from the
// transcript, including support-team replies found by polling, never do, so nothing
// animates again when the thread is reloaded or the view is shown again.

import { act, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  CONVERSATION_ID,
  type FakeApi,
  assistantEntry,
  controlledStream,
  createFakeApi,
  escalatedTranscript,
  findAlert,
  findStatus,
  findTrace,
  humanEntry,
  jsonResponse,
  mainRegion,
  renderApp,
  selectView,
  sendMessage,
  sseEvent,
  startConversation,
  toolCallEntry,
  toolResultEntry,
  transcript,
  userEntry,
} from "../../test/fixtures.ts";

const MESSAGES = `/conversations/${CONVERSATION_ID}/messages`;
const TRANSCRIPT = `/conversations/${CONVERSATION_ID}`;

const QUESTION = "Where is order 1002?";
const ORDER_ARGS = '{"order_id":1002}';
const ANSWER = "Order 1002 was delivered on 4 December.";
const REFUND_REQUEST = "I want a full refund on order 1002, the headphones arrived broken";
const ESCALATION_REPLY = "I have passed this to a colleague who can approve the refund.";
const HUMAN_REPLY = "Hi, this is Sam from support. I have approved your refund.";

const MESSAGE_ENTER = "message-enter";
const STEPS_ENTER = "live-steps-enter";

function orderTurnTranscript(): ReturnType<typeof transcript> {
  return transcript([
    userEntry(QUESTION),
    toolCallEntry("call_1", "get_order", ORDER_ARGS),
    toolResultEntry("call_1", "get_order", JSON.stringify({ data: { id: 1002, status: "delivered" }, ok: true })),
    assistantEntry(ANSWER),
  ]);
}

const TOOL_CALL = sseEvent("tool_call", { call_id: "call_1", name: "get_order", arguments: ORDER_ARGS });
const TOOL_RESULT = sseEvent("tool_result", { call_id: "call_1", name: "get_order", ok: true, error: null });
const REPLY = sseEvent("reply", { text: ANSWER, outcome: "answered" });

/** The thread row (<li>) that shows `text`. */
function rowOf(text: string): HTMLElement {
  const row = screen.getByText(text).closest("li");
  expect(row, `no thread row shows ${text}`).not.toBeNull();
  return row as HTMLElement;
}

/** The row that holds the live tool steps while a turn streams. */
function liveStepsRow(): HTMLElement {
  const row = screen.getByRole("status", { name: "Agent progress" }).closest("li");
  expect(row, "the live steps sit in no thread row").not.toBeNull();
  return row as HTMLElement;
}

function enteringRows(): Element[] {
  return Array.from(document.querySelectorAll(`.${MESSAGE_ENTER}, .${STEPS_ENTER}`));
}

let api: FakeApi;

beforeEach(() => {
  api = createFakeApi();
});

describe("rows that arrive live", () => {
  it("marks the customer's own message as entering while the turn streams", async () => {
    const stream = controlledStream();
    api.on("POST", "agent", MESSAGES, stream.handler);
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);

    expect(await screen.findByText(QUESTION)).toBeTruthy();
    expect(rowOf(QUESTION).classList.contains(MESSAGE_ENTER)).toBe(true);
  });

  it("marks the streamed tool steps as entering", async () => {
    const stream = controlledStream();
    api.on("POST", "agent", MESSAGES, stream.handler);
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    stream.push(TOOL_CALL);

    await screen.findByText(/Checking get_order/);
    expect(liveStepsRow().classList.contains(STEPS_ENTER)).toBe(true);
  });

  it("marks the streamed reply as entering before the transcript is read", async () => {
    const stream = controlledStream();
    api.on("POST", "agent", MESSAGES, stream.handler);
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    stream.push(TOOL_CALL + TOOL_RESULT + REPLY);

    expect(await screen.findByText(ANSWER)).toBeTruthy();
    expect(rowOf(ANSWER).classList.contains(MESSAGE_ENTER)).toBe(true);
  });
});

describe("rows read from the transcript", () => {
  it("drop the entrance once the turn's transcript is read", async () => {
    const stream = controlledStream();
    api.on("POST", "agent", MESSAGES, stream.handler);
    api.json("GET", "agent", TRANSCRIPT, orderTurnTranscript());
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    await screen.findByText(QUESTION);
    expect(rowOf(QUESTION).classList.contains(MESSAGE_ENTER)).toBe(true);

    stream.push(TOOL_CALL + TOOL_RESULT + REPLY);
    stream.close();
    await findTrace("get_order");
    await waitFor(() => expect(api.callsTo("GET", "agent", TRANSCRIPT).length).toBeGreaterThan(0));

    expect(screen.getByText(QUESTION)).toBeTruthy();
    expect(screen.getByText(ANSWER)).toBeTruthy();
    expect(enteringRows()).toEqual([]);
  });

  it("show a finished turn whose transcript could not be read without an entrance", async () => {
    const stream = controlledStream();
    api.on("POST", "agent", MESSAGES, stream.handler);
    api.error("GET", "agent", TRANSCRIPT, 503, "service_unavailable", "The agent is unavailable right now.");
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    stream.push(TOOL_CALL);
    await screen.findByText(/Checking get_order/);
    expect(liveStepsRow().classList.contains(STEPS_ENTER)).toBe(true);

    stream.push(TOOL_RESULT + REPLY);
    stream.close();
    await findAlert(mainRegion());

    // The turn stays on screen as it was streamed, with its tool steps, but no longer live.
    expect(screen.getByText(QUESTION)).toBeTruthy();
    expect(screen.getByText(ANSWER)).toBeTruthy();
    expect(screen.getByRole("list", { name: "Tools used" })).toBeTruthy();
    expect(enteringRows()).toEqual([]);
  });

  it("render no entrance when the chat is shown again after the Memory view", async () => {
    const stream = controlledStream();
    api.on("POST", "agent", MESSAGES, stream.handler);
    api.json("GET", "agent", TRANSCRIPT, orderTurnTranscript());
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    await screen.findByText(QUESTION);
    expect(rowOf(QUESTION).classList.contains(MESSAGE_ENTER)).toBe(true);
    stream.push(TOOL_CALL + TOOL_RESULT + REPLY);
    stream.close();
    await findTrace("get_order");

    await selectView(user, "Memory");
    await selectView(user, "Chat");

    expect(await screen.findByText(ANSWER)).toBeTruthy();
    await findTrace("get_order");
    expect(enteringRows()).toEqual([]);
  });

  it("never mark a support-team reply found by polling as entering", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const state = { body: escalatedTranscript() };
    const stream = controlledStream();
    api.on("POST", "agent", MESSAGES, stream.handler);
    api.on("GET", "agent", TRANSCRIPT, () => jsonResponse(state.body));
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, REFUND_REQUEST);
    await screen.findByText(REFUND_REQUEST);
    expect(rowOf(REFUND_REQUEST).classList.contains(MESSAGE_ENTER)).toBe(true);

    stream.push(sseEvent("reply", { text: ESCALATION_REPLY, outcome: "answered" }));
    stream.close();
    await findStatus(/Passed to a person: ticket #7/);

    state.body = escalatedTranscript([humanEntry(HUMAN_REPLY, 7)]);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(4_500);
    });

    expect(await screen.findByText(HUMAN_REPLY)).toBeTruthy();
    expect(rowOf(HUMAN_REPLY).classList.contains(MESSAGE_ENTER)).toBe(false);
    expect(enteringRows()).toEqual([]);
  });
});
