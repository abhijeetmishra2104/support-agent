// Chat: AC2 (stream then trace), AC3 (MustEscalate and banner), AC4 (human reply in the
// thread), AC5 (closing removes the banner), AC6 (ending saves memories), plus the plan's
// edge cases for the chat. Since feature 21 a turn's trace is the "What Harbor did" side
// panel opened from the pill under its reply, and the orders open from "Orders" in the
// top bar.

import { act, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { formatDate } from "../../lib/time.ts";
import {
  CONVERSATION_ID,
  CUSTOMER_ACCOUNT,
  OTHER_CONVERSATION_ID,
  OTHER_CUSTOMER_ACCOUNT,
  OTHER_CUSTOMER_ID,
  REFUND_REASON,
  type FakeApi,
  allContaining,
  assistantEntry,
  bubbleWithLabel,
  composer,
  controlledStream,
  createFakeApi,
  deferred,
  endResult,
  errorResponse,
  escalatedTranscript,
  findAlert,
  findStatus,
  findTrace,
  humanEntry,
  isBefore,
  jsonResponse,
  mainRegion,
  memory,
  memoryList,
  openPanel,
  openSteps,
  queryStatus,
  renderApp,
  selectView,
  sendMessage,
  sseEvent,
  sseResponse,
  startConversation,
  switchCustomer,
  toolCallEntry,
  toolResultEntry,
  transcript,
  turnMemory,
  userEntry,
} from "../../test/fixtures.ts";

const MESSAGES = `/conversations/${CONVERSATION_ID}/messages`;
const TRANSCRIPT = `/conversations/${CONVERSATION_ID}`;
const END = `/conversations/${CONVERSATION_ID}/end`;

const QUESTION = "Where is order 1002?";
const ORDER_ARGS = '{"order_id":1002}';
const ORDER_OUTPUT = JSON.stringify({
  data: { id: 1002, status: "delivered", tracking: "TRK-778899" },
  ok: true,
});
const ANSWER = "Order 1002 was delivered on 4 December.";
const MEMORY_USED = "Prefers email updates over phone calls";

function orderTurnTranscript(): ReturnType<typeof transcript> {
  return transcript([
    userEntry(QUESTION),
    toolCallEntry("call_1", "get_order", ORDER_ARGS),
    toolResultEntry("call_1", "get_order", ORDER_OUTPUT),
    assistantEntry(ANSWER),
  ]);
}

function orderTurnStream(): string {
  return (
    sseEvent("memories", { source: "context", memories: [turnMemory(3, MEMORY_USED)] }) +
    sseEvent("tool_call", { call_id: "call_1", name: "get_order", arguments: ORDER_ARGS }) +
    ": ping\n\n" +
    sseEvent("tool_result", { call_id: "call_1", name: "get_order", ok: true, error: null }) +
    sseEvent("reply", { text: ANSWER, outcome: "answered" })
  );
}

const REFUND_REQUEST = "I want a full refund on order 1002, the headphones arrived broken";
const ESCALATION_REPLY = "I have passed this to a colleague who can approve the refund.";

function escalationStream(): string {
  return (
    sseEvent("tool_call", {
      call_id: "call_refund",
      name: "create_refund",
      arguments: '{"order_id":1002,"amount_cents":24999}',
    }) +
    sseEvent("tool_result", {
      call_id: "call_refund",
      name: "create_refund",
      ok: false,
      error: "refund_above_agent_limit",
    }) +
    sseEvent("tool_call", { call_id: "call_escalate", name: "escalate_to_human", arguments: "{}" }) +
    sseEvent("tool_result", { call_id: "call_escalate", name: "escalate_to_human", ok: true, error: null }) +
    sseEvent("reply", { text: ESCALATION_REPLY, outcome: "answered" })
  );
}

let api: FakeApi;

beforeEach(() => {
  api = createFakeApi();
});

describe("starting a conversation", () => {
  it("starts a conversation without naming a customer when New conversation is pressed", async () => {
    const { user } = renderApp("#/chat");
    await startConversation(user);
    expect(api.callsTo("POST", "agent", "/conversations")[0]?.body).toEqual({});
  });

  it("starts the conversation for whoever is signed in", async () => {
    const { user } = renderApp("#/chat");
    await screen.findByRole("button", { name: /new conversation/i });
    await switchCustomer(user, OTHER_CUSTOMER_ACCOUNT);
    await startConversation(user);
    expect(await screen.findByText(`Conversation #${OTHER_CONVERSATION_ID}`)).toBeTruthy();
    expect(api.callsTo("POST", "agent", "/conversations").at(-1)?.body).toEqual({});
  });

  it("has a labelled composer capped at 4000 characters", async () => {
    const { user } = renderApp("#/chat");
    const box = await startConversation(user);
    expect(box.tagName).toBe("TEXTAREA");
    expect(box.maxLength).toBe(4000);
  });

  it("does not send an empty or whitespace-only message", async () => {
    const { user } = renderApp("#/chat");
    const box = await startConversation(user);
    await user.click(box);
    await user.keyboard("{Enter}");
    await user.paste("   \n  ");
    await user.keyboard("{Enter}");
    await user.click(screen.getByRole("button", { name: /^send$/i }));
    expect(api.callsTo("POST", "agent", MESSAGES)).toHaveLength(0);
  });
});

describe("streaming a turn (AC2)", () => {
  it("shows the message at once, live tool steps, then the reply, then the trace", async () => {
    const stream = controlledStream();
    api.on("POST", "agent", MESSAGES, stream.handler);
    api.json("GET", "agent", TRANSCRIPT, orderTurnTranscript());
    const { user } = renderApp("#/chat");
    await startConversation(user);

    await sendMessage(user, QUESTION);
    expect(await screen.findByText(QUESTION)).toBeTruthy();
    expect(api.callsTo("POST", "agent", MESSAGES)[0]?.body).toEqual({ content: QUESTION });

    stream.push(sseEvent("memories", { source: "context", memories: [turnMemory(3, MEMORY_USED)] }));
    stream.push(sseEvent("tool_call", { call_id: "call_1", name: "get_order", arguments: ORDER_ARGS }));
    expect(await screen.findByText(/Checking get_order/)).toBeTruthy();
    expect(screen.queryByText(ANSWER)).toBeNull();

    stream.push(": ping\n\n");
    stream.push(sseEvent("tool_result", { call_id: "call_1", name: "get_order", ok: true, error: null }));
    stream.push(sseEvent("reply", { text: ANSWER, outcome: "answered" }));
    stream.close();

    expect(await screen.findByText(ANSWER)).toBeTruthy();
    const trace = await findTrace("get_order");
    expect(api.callsTo("GET", "agent", TRANSCRIPT).length).toBeGreaterThan(0);
    // Arguments pretty-printed, and the tool's result.
    expect(trace.textContent).toContain('{\n  "order_id": 1002\n}');
    expect(trace.textContent).toContain("TRK-778899");
    expect(trace.querySelector("summary")).not.toBeNull();
  });

  it("never shows a live step's tool name that is not a plain tool name", async () => {
    const odd = "Refund approved <b>$500</b>";
    const stream = controlledStream();
    api.on("POST", "agent", MESSAGES, stream.handler);
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    stream.push(sseEvent("tool_call", { call_id: "call_odd", name: odd, arguments: "{}" }));

    const progress = await screen.findByRole("status", { name: "Agent progress" });
    await waitFor(() => expect(progress.textContent).toContain("an unknown tool"));
    expect(document.body.textContent).not.toContain(odd);
    expect(document.body.textContent).not.toContain("Refund approved");
    expect(document.body.querySelector("b")).toBeNull();

    stream.push(sseEvent("tool_result", { call_id: "call_odd", name: odd, ok: false, error: "unknown_tool" }));
    await waitFor(() => expect(progress.textContent).not.toMatch(/Checking/));
    expect(document.body.textContent).not.toContain("Refund approved");
    expect(document.body.querySelector("b")).toBeNull();
  });

  it("names a live step by its tool name when the name is a plain tool name", async () => {
    const stream = controlledStream();
    api.on("POST", "agent", MESSAGES, stream.handler);
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    stream.push(sseEvent("tool_call", { call_id: "call_1", name: "get_order", arguments: ORDER_ARGS }));
    expect(await screen.findByText(/Checking get_order/)).toBeTruthy();
  });

  it("lists the memories used for the turn in its trace", async () => {
    api.on("POST", "agent", MESSAGES, () => sseResponse(orderTurnStream()));
    api.json("GET", "agent", TRANSCRIPT, orderTurnTranscript());
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    await findTrace("get_order", MEMORY_USED);
  });

  it("reads a stream split mid-line and mid multi-byte character", async () => {
    const reply = "Your refund of €20 is on its way — merci, café ☕";
    const body = orderTurnStream().replace(ANSWER, reply);
    api.on("POST", "agent", MESSAGES, () => sseResponse(body, 5));
    api.json(
      "GET",
      "agent",
      TRANSCRIPT,
      transcript([
        userEntry(QUESTION),
        toolCallEntry("call_1", "get_order", ORDER_ARGS),
        toolResultEntry("call_1", "get_order", ORDER_OUTPUT),
        assistantEntry(reply),
      ]),
    );
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    expect(await screen.findByText(reply)).toBeTruthy();
    await findTrace("get_order");
  });

  it("clears the composer after sending", async () => {
    api.on("POST", "agent", MESSAGES, () => sseResponse(orderTurnStream()));
    api.json("GET", "agent", TRANSCRIPT, orderTurnTranscript());
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    await screen.findByText(ANSWER);
    expect(composer().value).toBe("");
  });

  it("labels the customer's messages You and the agent's Harbor", async () => {
    api.on("POST", "agent", MESSAGES, () => sseResponse(orderTurnStream()));
    api.json("GET", "agent", TRANSCRIPT, orderTurnTranscript());
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    const answer = await screen.findByText(ANSWER);
    expect(bubbleWithLabel(screen.getByText(QUESTION), "You").textContent).not.toContain(ANSWER);
    expect(bubbleWithLabel(answer, "Harbor").textContent).not.toContain(QUESTION);
    expect(answer.closest("li")?.textContent).not.toMatch(/\bAgent\b/);
  });
});

describe("escalation (AC3)", () => {
  beforeEach(() => {
    api.on("POST", "agent", MESSAGES, () => sseResponse(escalationStream()));
    api.json("GET", "agent", TRANSCRIPT, escalatedTranscript());
  });

  it("shows the MustEscalate decision and its reason in the trace", async () => {
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, REFUND_REQUEST);
    await screen.findByText(ESCALATION_REPLY);
    await findTrace("create_refund", "MustEscalate", REFUND_REASON);
  });

  it("shows a status banner naming the ticket", async () => {
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, REFUND_REQUEST);
    const banner = await findStatus(/Passed to a person: ticket #7/);
    expect(banner.getAttribute("role")).toBe("status");
  });

  it("places the handoff callout in the escalating reply's row", async () => {
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, REFUND_REQUEST);
    await findStatus(/Passed to a person: ticket #7/);
    await waitFor(() => {
      const callout = queryStatus(/Passed to a person: ticket #7/);
      const row = screen.getByText(ESCALATION_REPLY).closest("li");
      expect(row).not.toBeNull();
      expect(callout?.closest("li")).toBe(row);
      expect(callout?.classList.contains("handoff-callout")).toBe(true);
    });
  });

  it("shows no banner while the conversation is open", async () => {
    api.on("POST", "agent", MESSAGES, () => sseResponse(orderTurnStream()));
    api.json("GET", "agent", TRANSCRIPT, orderTurnTranscript());
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    await findTrace("get_order");
    expect(queryStatus(/Passed to a person/)).toBeUndefined();
  });

  it("notes that human replies may be missing when the transcript says so", async () => {
    api.json("GET", "agent", TRANSCRIPT, escalatedTranscript([], { human_replies_complete: false }));
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, REFUND_REQUEST);
    expect(await screen.findByText(/human replies may be missing/i)).toBeTruthy();
  });
});

describe("while escalated (AC4, AC5)", () => {
  const HUMAN_REPLY = "Hi, this is Sam from support. I have approved your refund.";

  beforeEach(() => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
  });

  async function escalate(): Promise<{ state: { body: ReturnType<typeof transcript> } }> {
    const state = { body: escalatedTranscript() };
    api.on("POST", "agent", MESSAGES, () => sseResponse(escalationStream()));
    api.on("GET", "agent", TRANSCRIPT, () => jsonResponse(state.body));
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, REFUND_REQUEST);
    await findStatus(/Passed to a person: ticket #7/);
    return { state };
  }

  async function advance(ms: number): Promise<void> {
    await act(async () => {
      await vi.advanceTimersByTimeAsync(ms);
    });
  }

  it("polls the transcript and shows a human reply labelled Support team", async () => {
    const { state } = await escalate();
    const base = escalatedTranscript();
    const agentReply = base.messages.at(-1);
    // The store's reply id can equal an agent message id; both must still show.
    state.body = transcript([...base.messages, humanEntry(HUMAN_REPLY, 7, agentReply?.id)], {
      status: "escalated",
      ticket_id: 7,
    });
    await advance(4_500);

    const human = await screen.findByText(HUMAN_REPLY);
    const humanBubble = bubbleWithLabel(human, "Support team");
    const agentBubble = bubbleWithLabel(screen.getByText(ESCALATION_REPLY), "Harbor");
    expect(humanBubble.textContent).not.toContain(ESCALATION_REPLY);
    expect(agentBubble.textContent).not.toContain(HUMAN_REPLY);
    // Each sender's row carries its own style.
    const humanRow = human.closest("li");
    const agentRow = screen.getByText(ESCALATION_REPLY).closest("li");
    expect(humanRow?.className ?? "").not.toBe("");
    expect(humanRow?.className).not.toBe(agentRow?.className);
  });

  it("removes the banner when a poll finds the conversation open again", async () => {
    const { state } = await escalate();
    state.body = escalatedTranscript([humanEntry(HUMAN_REPLY, 7)], { status: "open", ticket_id: null });
    await advance(4_500);

    await waitFor(() => expect(queryStatus(/Passed to a person/)).toBeUndefined());
    expect(screen.queryByText(/Passed to a person/)).toBeNull();
    expect(await screen.findByText(HUMAN_REPLY)).toBeTruthy();
  });

  it("stops polling once the conversation is open again", async () => {
    const { state } = await escalate();
    state.body = escalatedTranscript([], { status: "open", ticket_id: null });
    await advance(4_500);
    await waitFor(() => expect(queryStatus(/Passed to a person/)).toBeUndefined());

    const polls = api.callsTo("GET", "agent", TRANSCRIPT).length;
    await advance(20_000);
    expect(api.callsTo("GET", "agent", TRANSCRIPT)).toHaveLength(polls);
  });

  it("keeps polling while the ticket stays open", async () => {
    await escalate();
    const before = api.callsTo("GET", "agent", TRANSCRIPT).length;
    await advance(8_500);
    expect(api.callsTo("GET", "agent", TRANSCRIPT).length).toBeGreaterThanOrEqual(before + 2);
    expect(queryStatus(/Passed to a person: ticket #7/)).toBeDefined();
  });
});

describe("ending a conversation (AC6)", () => {
  beforeEach(() => {
    api.on("POST", "agent", MESSAGES, () => sseResponse(orderTurnStream()));
    api.json("GET", "agent", TRANSCRIPT, orderTurnTranscript());
  });

  async function haveOneTurn(user: Parameters<typeof startConversation>[0]): Promise<void> {
    await startConversation(user);
    await sendMessage(user, QUESTION);
    await screen.findByText(ANSWER);
  }

  it("shows that memories are being saved, then how many were saved", async () => {
    const pending = deferred<Response>();
    api.on("POST", "agent", END, () => pending.promise);
    const { user } = renderApp("#/chat");
    await haveOneTurn(user);

    await user.click(screen.getByRole("button", { name: /end conversation/i }));
    expect(await screen.findByText(/Saving memories/i)).toBeTruthy();
    pending.resolve(
      jsonResponse(
        endResult([
          memory(11, { text: "Prefers email updates" }),
          memory(12, { type: "issue", text: "Headphones on order 1002 arrived broken" }),
        ]),
      ),
    );
    expect(await screen.findByText(/\b2 memories saved\b/i)).toBeTruthy();
    expect(api.callsTo("POST", "agent", END)).toHaveLength(1);
  });

  it("shows the saved memories when Memory is opened afterwards", async () => {
    const saved = [
      memory(11, { text: "Prefers email updates" }),
      memory(12, { type: "issue", text: "Headphones on order 1002 arrived broken" }),
    ];
    api.json("POST", "agent", END, endResult(saved));
    const { user } = renderApp("#/chat");
    await haveOneTurn(user);
    await user.click(screen.getByRole("button", { name: /end conversation/i }));
    await screen.findByText(/\b2 memories saved\b/i);

    api.json("GET", "agent", "/customers/1/memories", memoryList(1, saved));
    await user.click(within(screen.getByRole("navigation", { name: /views/i })).getByRole("button", { name: "Memory" }));
    expect(await screen.findByText("Prefers email updates")).toBeTruthy();
    expect(screen.getByText("Headphones on order 1002 arrived broken")).toBeTruthy();
  });
});

describe("orders panel", () => {
  /** The Orders side panel, opened from the top bar, with its heading. */
  async function ordersPanel(user: Parameters<typeof startConversation>[0]): Promise<HTMLElement> {
    const panel = await openPanel(user, "Orders");
    expect(within(panel).getByRole("heading", { name: "Orders" })).toBeTruthy();
    return panel;
  }

  it("shows the signed-in customer's orders with status and dates", async () => {
    const { user } = renderApp("#/chat");
    const panel = await ordersPanel(user);
    await waitFor(() => expect(panel.textContent).toContain("1002"));
    expect(panel.textContent).toContain("1003");
    expect(panel.textContent).toMatch(/delivered/i);
    expect(panel.textContent).toMatch(/shipped/i);
    expect(panel.textContent).toContain(formatDate("2026-12-04T12:00:00Z"));
    expect(panel.textContent).toContain(formatDate("2026-12-10T09:30:00Z"));
  });

  it("loads the new customer's orders after a different customer signs in, with an empty state", async () => {
    const { user } = renderApp("#/chat");
    const panel = await ordersPanel(user);
    await waitFor(() => expect(panel.textContent).toContain("1002"));
    await switchCustomer(user, OTHER_CUSTOMER_ACCOUNT);
    const next = await ordersPanel(user);
    await waitFor(() => expect(next.textContent).toMatch(/no orders/i));
    expect(api.callsTo("GET", "agent", `/customers/${OTHER_CUSTOMER_ID}/orders`).length).toBeGreaterThan(0);
    expect(mainRegion().textContent).not.toContain("1003");
  });
});

describe("suggestions", () => {
  it("offers an over-limit refund and a pressure attempt", async () => {
    const { user } = renderApp("#/chat");
    await startConversation(user);
    expect(screen.getAllByRole("button", { name: /refund/i }).length).toBeGreaterThan(0);
    expect(screen.getAllByRole("button", { name: /manager/i }).length).toBeGreaterThan(0);
  });

  it("fills the composer when a suggestion is picked, without sending it", async () => {
    const { user } = renderApp("#/chat");
    const box = await startConversation(user);
    const [refund] = screen.getAllByRole("button", { name: /refund/i });
    if (refund === undefined) {
      throw new Error("no refund suggestion");
    }
    await user.click(refund);
    expect(box.value).toMatch(/refund/i);
    expect(api.callsTo("POST", "agent", MESSAGES)).toHaveLength(0);
  });
});

describe("failures", () => {
  it("shows an error when the stream ends without a reply", async () => {
    api.on("POST", "agent", MESSAGES, () =>
      sseResponse(sseEvent("tool_call", { call_id: "call_1", name: "get_order", arguments: ORDER_ARGS })),
    );
    api.json("GET", "agent", TRANSCRIPT, transcript([userEntry(QUESTION)]));
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    await findAlert(mainRegion());
  });

  it("keeps the tool steps when an error event follows them", async () => {
    api.on("POST", "agent", MESSAGES, () =>
      sseResponse(
        sseEvent("tool_call", { call_id: "call_1", name: "get_order", arguments: ORDER_ARGS }) +
          sseEvent("tool_result", { call_id: "call_1", name: "get_order", ok: true, error: null }) +
          sseEvent("error", { code: "model_unavailable", message: "The agent could not answer just now." }),
      ),
    );
    api.json(
      "GET",
      "agent",
      TRANSCRIPT,
      transcript([
        userEntry(QUESTION),
        toolCallEntry("call_1", "get_order", ORDER_ARGS),
        toolResultEntry("call_1", "get_order", ORDER_OUTPUT),
      ]),
    );
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    await findAlert(mainRegion(), /could not answer just now/);
    // The turn has no reply, but its steps stay one press away.
    const steps = await findTrace("get_order");
    expect(allContaining("get_order", steps).length).toBeGreaterThan(0);
  });

  it("offers a new conversation when the conversation has ended", async () => {
    api.on("POST", "agent", MESSAGES, () => errorResponse(409, "conversation_ended", "This conversation has ended."));
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    await findAlert(mainRegion(), /This conversation has ended/);

    const starts = api.callsTo("POST", "agent", "/conversations").length;
    await user.click(screen.getByRole("button", { name: /new conversation/i }));
    await waitFor(() => expect(api.callsTo("POST", "agent", "/conversations")).toHaveLength(starts + 1));
  });

  it("aborts the stream when the customer changes mid-turn and clears the thread", async () => {
    const stream = controlledStream();
    api.on("POST", "agent", MESSAGES, stream.handler);
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    stream.push(sseEvent("tool_call", { call_id: "call_1", name: "get_order", arguments: ORDER_ARGS }));
    await screen.findByText(/Checking get_order/);

    await switchCustomer(user, OTHER_CUSTOMER_ACCOUNT);
    await waitFor(() => expect(api.callsTo("POST", "agent", MESSAGES)[0]?.signal?.aborted).toBe(true));
    stream.push(sseEvent("reply", { text: ANSWER, outcome: "answered" }));
    await waitFor(() => expect(screen.queryByText(QUESTION)).toBeNull());
    expect(screen.queryByText(ANSWER)).toBeNull();
  });

  it("drops a transcript that arrives after the customer changed", async () => {
    const late = deferred<Response>();
    const LATE_TEXT = "Late reply meant for the previous customer";
    api.on("POST", "agent", MESSAGES, () => sseResponse(orderTurnStream()));
    api.on("GET", "agent", TRANSCRIPT, () => late.promise);
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    await waitFor(() => expect(api.callsTo("GET", "agent", TRANSCRIPT).length).toBeGreaterThan(0));

    await switchCustomer(user, OTHER_CUSTOMER_ACCOUNT);
    late.resolve(jsonResponse(transcript([userEntry(QUESTION), assistantEntry(LATE_TEXT)])));
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50));
    });
    expect(screen.queryByText(LATE_TEXT)).toBeNull();
    expect(screen.queryByText(QUESTION)).toBeNull();
  });
});

describe("signing in as another customer and back", () => {
  const SECOND_QUESTION = "Can you change the address on order 1003?";
  const SECOND_ANSWER = "I have updated the address on order 1003.";

  function secondTurnTranscript(): ReturnType<typeof transcript> {
    return transcript([userEntry(SECOND_QUESTION), assistantEntry(SECOND_ANSWER)]);
  }

  function secondTurnStream(): string {
    return sseEvent("reply", { text: SECOND_ANSWER, outcome: "answered" });
  }

  /** The start state: no conversation on screen, only New conversation to press. */
  async function expectFreshStart(): Promise<void> {
    await waitFor(() => expect(composer().disabled).toBe(true));
    expect(screen.queryByText(new RegExp(`Conversation #${CONVERSATION_ID}\\b`))).toBeNull();
    expect(screen.queryByRole("button", { name: /end conversation/i })).toBeNull();
    const newConversation = screen.getByRole<HTMLButtonElement>("button", { name: /new conversation/i });
    expect(newConversation.disabled).toBe(false);
  }

  it("shows a fresh start, not the old conversation, on returning to the first customer", async () => {
    api.on("POST", "agent", MESSAGES, () => sseResponse(orderTurnStream()));
    api.json("GET", "agent", TRANSCRIPT, orderTurnTranscript());
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    await screen.findByText(ANSWER);

    await switchCustomer(user, OTHER_CUSTOMER_ACCOUNT);
    await waitFor(() => expect(screen.queryByText(QUESTION)).toBeNull());
    await switchCustomer(user, CUSTOMER_ACCOUNT);

    await expectFreshStart();
    expect(screen.queryByText(QUESTION)).toBeNull();
    expect(screen.queryByText(ANSWER)).toBeNull();
  });

  it("does not end the old conversation when the customer changes", async () => {
    api.on("POST", "agent", MESSAGES, () => sseResponse(orderTurnStream()));
    api.json("GET", "agent", TRANSCRIPT, orderTurnTranscript());
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    await screen.findByText(ANSWER);

    await switchCustomer(user, OTHER_CUSTOMER_ACCOUNT);
    await switchCustomer(user, CUSTOMER_ACCOUNT);
    await expectFreshStart();
    expect(api.callsTo("POST", "agent", END)).toHaveLength(0);
  });

  it("can start and use a new conversation after returning to the first customer", async () => {
    api.on("POST", "agent", MESSAGES, () => sseResponse(orderTurnStream()));
    api.json("GET", "agent", TRANSCRIPT, orderTurnTranscript());
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    await screen.findByText(ANSWER);

    await switchCustomer(user, OTHER_CUSTOMER_ACCOUNT);
    await switchCustomer(user, CUSTOMER_ACCOUNT);
    await expectFreshStart();

    api.on("POST", "agent", MESSAGES, () => sseResponse(secondTurnStream()));
    api.json("GET", "agent", TRANSCRIPT, secondTurnTranscript());
    const starts = api.callsTo("POST", "agent", "/conversations").length;
    await startConversation(user);
    expect(api.callsTo("POST", "agent", "/conversations")).toHaveLength(starts + 1);
    await sendMessage(user, SECOND_QUESTION);

    expect(await screen.findByText(SECOND_ANSWER)).toBeTruthy();
    expect(api.callsTo("POST", "agent", MESSAGES).at(-1)?.body).toEqual({ content: SECOND_QUESTION });
  });

  it("leaves no turn stuck in progress after switching away mid-stream and back", async () => {
    const stream = controlledStream();
    api.on("POST", "agent", MESSAGES, stream.handler);
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    stream.push(sseEvent("tool_call", { call_id: "call_1", name: "get_order", arguments: ORDER_ARGS }));
    await screen.findByText(/Checking get_order/);

    await switchCustomer(user, OTHER_CUSTOMER_ACCOUNT);
    await waitFor(() => expect(api.callsTo("POST", "agent", MESSAGES)[0]?.signal?.aborted).toBe(true));
    await switchCustomer(user, CUSTOMER_ACCOUNT);

    await expectFreshStart();
    expect(screen.queryByText(QUESTION)).toBeNull();
    expect(screen.queryByText(/Checking get_order/)).toBeNull();
    expect(screen.queryByText(/Thinking/)).toBeNull();
  });

  it("sends again after switching away mid-stream, back, and starting a new conversation", async () => {
    const stream = controlledStream();
    api.on("POST", "agent", MESSAGES, stream.handler);
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    stream.push(sseEvent("tool_call", { call_id: "call_1", name: "get_order", arguments: ORDER_ARGS }));
    await screen.findByText(/Checking get_order/);

    await switchCustomer(user, OTHER_CUSTOMER_ACCOUNT);
    await switchCustomer(user, CUSTOMER_ACCOUNT);
    // A reply to the aborted request that still arrives must not show up anywhere.
    stream.push(sseEvent("reply", { text: ANSWER, outcome: "answered" }));

    api.on("POST", "agent", MESSAGES, () => sseResponse(secondTurnStream()));
    api.json("GET", "agent", TRANSCRIPT, secondTurnTranscript());
    await startConversation(user);
    await sendMessage(user, SECOND_QUESTION);

    expect(await screen.findByText(SECOND_ANSWER)).toBeTruthy();
    expect(api.callsTo("POST", "agent", MESSAGES)).toHaveLength(2);
    expect(screen.queryByText(ANSWER)).toBeNull();
    expect(screen.queryByText(/Thinking/)).toBeNull();
  });
});

describe("switching views", () => {
  const HUMAN_REPLY = "Hi, this is Sam from support. I have approved your refund.";

  it("keeps the conversation and its messages after a visit to the Console", async () => {
    api.on("POST", "agent", MESSAGES, () => sseResponse(orderTurnStream()));
    api.json("GET", "agent", TRANSCRIPT, orderTurnTranscript());
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, QUESTION);
    await screen.findByText(ANSWER);

    await selectView(user, "Console");
    expect(screen.queryByText(ANSWER)).toBeNull();
    await selectView(user, "Chat");

    expect(await screen.findByText(QUESTION)).toBeTruthy();
    expect(screen.getByText(ANSWER)).toBeTruthy();
    await findTrace("get_order");
    expect(composer().disabled).toBe(false);
    expect(api.callsTo("POST", "agent", "/conversations")).toHaveLength(1);
  });

  it("keeps the message being typed after a visit to the Console", async () => {
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await user.click(composer());
    await user.paste("Half-written message");

    await selectView(user, "Console");
    await selectView(user, "Chat");

    expect(composer().value).toBe("Half-written message");
  });

  it("shows a human reply that arrived while the Console was open, labelled Support team", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const state = { body: escalatedTranscript() };
    api.on("POST", "agent", MESSAGES, () => sseResponse(escalationStream()));
    api.on("GET", "agent", TRANSCRIPT, () => jsonResponse(state.body));
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, REFUND_REQUEST);
    await findStatus(/Passed to a person: ticket #7/);

    await selectView(user, "Console");
    state.body = escalatedTranscript([humanEntry(HUMAN_REPLY, 7)]);
    const before = api.callsTo("GET", "agent", TRANSCRIPT).length;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(4_500);
    });
    // The poll ran while the Chat view was not on screen.
    expect(api.callsTo("GET", "agent", TRANSCRIPT).length).toBeGreaterThan(before);
    await selectView(user, "Chat");

    const human = await screen.findByText(HUMAN_REPLY);
    expect(bubbleWithLabel(human, "Support team").textContent).not.toContain(ESCALATION_REPLY);
    expect(screen.getByText(REFUND_REQUEST)).toBeTruthy();
  });
});

describe("a transcript reload that fails", () => {
  const SECOND_QUESTION = "Is the refund on its way?";
  const SECOND_ANSWER = "Yes, it is on its way.";

  it("keeps both turns visible and shows the error when the next turn is sent", async () => {
    const second = controlledStream();
    let sends = 0;
    api.on("POST", "agent", MESSAGES, (call) => {
      sends += 1;
      return sends === 1 ? sseResponse(orderTurnStream()) : second.handler(call);
    });
    api.error("GET", "agent", TRANSCRIPT, 503, "service_unavailable", "The agent is unavailable right now.");
    const { user } = renderApp("#/chat");
    await startConversation(user);

    await sendMessage(user, QUESTION);
    await findAlert(mainRegion());
    expect(screen.getByText(QUESTION)).toBeTruthy();

    await user.click(composer());
    await user.paste(SECOND_QUESTION);
    const send = screen.getByRole<HTMLButtonElement>("button", { name: /^send$/i });
    await waitFor(() => expect(send.disabled).toBe(false));
    await user.click(send);
    expect(await screen.findByText(SECOND_QUESTION)).toBeTruthy();
    // The second turn is in flight: the first must still be on screen, not replaced.
    expect(screen.getByText(QUESTION)).toBeTruthy();

    second.push(sseEvent("reply", { text: SECOND_ANSWER, outcome: "answered" }));
    second.close();
    expect(await screen.findByText(SECOND_ANSWER)).toBeTruthy();
    await findAlert(mainRegion());
    expect(screen.getByText(QUESTION)).toBeTruthy();
    expect(screen.getByText(SECOND_QUESTION)).toBeTruthy();
    expect(api.callsTo("POST", "agent", MESSAGES).map((call) => call.body)).toEqual([
      { content: QUESTION },
      { content: SECOND_QUESTION },
    ]);
  });

  const SECOND_MEMORY = "Ships to the office address on weekdays";

  /** First POST streams the order turn (with MEMORY_USED); the second streams a plain turn
   * that used SECOND_MEMORY. */
  function serveTwoTurns(): void {
    let sends = 0;
    api.on("POST", "agent", MESSAGES, () => {
      sends += 1;
      return sseResponse(
        sends === 1
          ? orderTurnStream()
          : sseEvent("memories", { source: "search", memories: [turnMemory(4, SECOND_MEMORY)] }) +
              sseEvent("reply", { text: SECOND_ANSWER, outcome: "answered" }),
      );
    });
  }

  async function sendSecondTurn(user: ReturnType<typeof renderApp>["user"]): Promise<void> {
    await user.click(composer());
    await user.paste(SECOND_QUESTION);
    const send = screen.getByRole<HTMLButtonElement>("button", { name: /^send$/i });
    await waitFor(() => expect(send.disabled).toBe(false));
    await user.click(send);
  }

  it("files the next turn's memories under that turn once the transcript is read", async () => {
    serveTwoTurns();
    let reloads = 0;
    api.on("GET", "agent", TRANSCRIPT, () => {
      reloads += 1;
      return reloads === 1
        ? errorResponse(503, "service_unavailable", "The agent is unavailable right now.")
        : jsonResponse(
            transcript([
              userEntry(QUESTION),
              toolCallEntry("call_1", "get_order", ORDER_ARGS),
              toolResultEntry("call_1", "get_order", ORDER_OUTPUT),
              assistantEntry(ANSWER),
              userEntry(SECOND_QUESTION),
              assistantEntry(SECOND_ANSWER),
            ]),
          );
    });
    const { user } = renderApp("#/chat");
    await startConversation(user);

    await sendMessage(user, QUESTION);
    await findAlert(mainRegion());
    await sendSecondTurn(user);
    // The trace for the first turn appears only once the transcript has been read.
    await findTrace("get_order");

    await screen.findByText(ANSWER);
    await screen.findByText(SECOND_ANSWER);
    const secondSteps = await openSteps(user, SECOND_ANSWER);
    expect(secondSteps.textContent).toContain(SECOND_MEMORY);
    expect(secondSteps.textContent).not.toContain(MEMORY_USED);
    const firstSteps = await openSteps(user, ANSWER);
    expect(firstSteps.textContent).toContain(MEMORY_USED);
    expect(firstSteps.textContent).not.toContain(SECOND_MEMORY);
  });

  it("shows both turns once each, in order, when both reloads fail", async () => {
    const consoleError = vi.spyOn(console, "error");
    serveTwoTurns();
    api.error("GET", "agent", TRANSCRIPT, 503, "service_unavailable", "The agent is unavailable right now.");
    const { user } = renderApp("#/chat");
    await startConversation(user);

    await sendMessage(user, QUESTION);
    await findAlert(mainRegion());
    await sendSecondTurn(user);
    await screen.findByText(SECOND_ANSWER);
    await findAlert(mainRegion());

    const rows = [QUESTION, ANSWER, SECOND_QUESTION, SECOND_ANSWER].map((text) => {
      const matches = screen.getAllByText(text);
      expect(matches, text).toHaveLength(1);
      return matches[0] as HTMLElement;
    });
    for (let index = 1; index < rows.length; index += 1) {
      expect(isBefore(rows[index - 1] as HTMLElement, rows[index] as HTMLElement)).toBe(true);
    }
    // Two turns sharing one identity let React drop or merge one of them on the next update.
    const keyWarnings = consoleError.mock.calls.filter((args) => args.some((arg) => /same key/i.test(String(arg))));
    expect(keyWarnings).toEqual([]);
  });
});
