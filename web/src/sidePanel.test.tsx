// Feature 21: one side panel on the right, opened from a reply's "What Harbor did" pill
// (that reply's steps), from "Orders" on Chat and from "Usage" on the Console. One content
// at a time, closed when a view loads, focus to its heading on open and back to the opener
// on close, Escape and Close close it, and the opener reports aria-expanded and
// aria-controls. jsdom has no layout and ignores `inert`, so the closed panel is found
// (or not) by role, which respects its aria-hidden.

import { act, fireEvent, renderHook, screen, waitFor, within } from "@testing-library/react";
import type { UserEvent } from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { type PanelContent, SIDE_PANEL_ID, samePanelContent, useSidePanel } from "./hooks/useSidePanel.ts";
import { formatMoney } from "./lib/format.ts";
import {
  CONVERSATION_ID,
  CUSTOMER_ACCOUNT,
  REFUND_REASON,
  STEPS_HEADING,
  type FakeApi,
  assistantEntry,
  composer,
  conversation,
  createFakeApi,
  escalatedTranscript,
  findAlert,
  findStatus,
  humanEntry,
  allContaining,
  isBefore,
  jsonResponse,
  mainRegion,
  openPanel,
  openRegion,
  openSteps,
  pillFor,
  pills,
  renderApp,
  selectView,
  sendMessage,
  signIn,
  signOut,
  sseEvent,
  sseResponse,
  startConversation,
  stepsPanel,
  toolCallEntry,
  toolResultEntry,
  transcript,
  turnMemory,
  userEntry,
} from "./test/fixtures.ts";

const MESSAGES = `/conversations/${CONVERSATION_ID}/messages`;
const TRANSCRIPT = `/conversations/${CONVERSATION_ID}`;

const Q1 = "Where is order 1002?";
const A1 = "Order 1002 was delivered on 4 December.";
const NOTE1 = "Prefers email updates over phone calls";
const ORDER_ARGS = '{"order_id":1002}';
const ORDER_OUTPUT = JSON.stringify({ data: { id: 1002, status: "delivered", tracking: "TRK-778899" }, ok: true });

const Q2 = "Please refund it in full.";
const A2 = "I can't refund that one on my own.";
const NOTE2 = "Ships to the office address on weekdays";
const REFUND_ARGS = '{"order_id":1002,"amount_cents":24999}';
const DENIED_REASON = "Refunds are only possible within 30 days of delivery.";
const DENIED_OUTPUT = JSON.stringify({ decision: "Denied", error: "refund_window_closed", message: DENIED_REASON, ok: false });

const TITLE1 = "Looked up order 1002";
const TITLE2 = "Tried a refund (refused)";

const REFUND_REQUEST = "I want a full refund on order 1002, the headphones arrived broken";
const ESCALATION_REPLY = "I have passed this to a colleague who can approve the refund.";

let api: FakeApi;

beforeEach(() => {
  api = createFakeApi();
});

function banner(): HTMLElement {
  return screen.getByRole("banner");
}

function bannerButton(name: string | RegExp): HTMLElement {
  return within(banner()).getByRole("button", { name });
}

function panelHeading(panel: HTMLElement, name: string): HTMLElement {
  return within(panel).getByRole("heading", { name });
}

function openPanelCount(): number {
  return ["What Harbor did", "Orders", "Usage"].reduce(
    (count, name) => count + screen.queryAllByRole("region", { name }).length,
    0,
  );
}

function firstTurnStream(): string {
  return (
    sseEvent("memories", { source: "context", memories: [turnMemory(3, NOTE1)] }) +
    sseEvent("tool_call", { call_id: "call_1", name: "get_order", arguments: ORDER_ARGS }) +
    sseEvent("tool_result", { call_id: "call_1", name: "get_order", ok: true, error: null }) +
    sseEvent("reply", { text: A1, outcome: "answered" })
  );
}

function secondTurnStream(): string {
  return (
    sseEvent("memories", { source: "search", memories: [turnMemory(4, NOTE2)] }) +
    sseEvent("tool_call", { call_id: "call_2", name: "create_refund", arguments: REFUND_ARGS }) +
    sseEvent("tool_result", { call_id: "call_2", name: "create_refund", ok: false, error: "refund_window_closed" }) +
    sseEvent("reply", { text: A2, outcome: "answered" })
  );
}

function firstTurnEntries(): ReturnType<typeof userEntry>[] {
  return [
    userEntry(Q1),
    toolCallEntry("call_1", "get_order", ORDER_ARGS),
    toolResultEntry("call_1", "get_order", ORDER_OUTPUT),
    assistantEntry(A1),
  ];
}

function secondTurnEntries(): ReturnType<typeof userEntry>[] {
  return [
    userEntry(Q2),
    toolCallEntry("call_2", "create_refund", REFUND_ARGS),
    toolResultEntry("call_2", "create_refund", DENIED_OUTPUT),
    assistantEntry(A2),
  ];
}

/** Serves two turns: an order lookup that used NOTE1, then a refused refund that used NOTE2. */
function serveTwoTurns(): void {
  let sends = 0;
  api.on("POST", "agent", MESSAGES, () => {
    sends += 1;
    return sseResponse(sends === 1 ? firstTurnStream() : secondTurnStream());
  });
  api.on("GET", "agent", TRANSCRIPT, () =>
    jsonResponse(transcript(sends <= 1 ? firstTurnEntries() : [...firstTurnEntries(), ...secondTurnEntries()])),
  );
}

async function haveTwoTurns(): Promise<UserEvent> {
  serveTwoTurns();
  const { user } = renderApp("#/chat");
  await startConversation(user);
  await sendMessage(user, Q1);
  await waitFor(() => expect(pillFor(A1).textContent).toContain(TITLE1));
  await sendMessage(user, Q2);
  await waitFor(() => expect(pillFor(A2).textContent).toContain(TITLE2));
  return user;
}

async function haveOneTurn(): Promise<UserEvent> {
  api.on("POST", "agent", MESSAGES, () => sseResponse(firstTurnStream()));
  api.json("GET", "agent", TRANSCRIPT, transcript(firstTurnEntries()));
  const { user } = renderApp("#/chat");
  await startConversation(user);
  await sendMessage(user, Q1);
  await waitFor(() => expect(pillFor(A1).textContent).toContain(TITLE1));
  return user;
}

describe("on first load", () => {
  it("is closed on Chat, with Orders reporting it collapsed", async () => {
    renderApp("#/chat");
    const orders = await within(banner()).findByRole("button", { name: "Orders" });
    expect(orders.getAttribute("aria-expanded")).toBe("false");
    expect(openPanelCount()).toBe(0);
  });

  it("is closed on the Console, with Usage reporting it collapsed", async () => {
    renderApp("#/console");
    const usage = await within(banner()).findByRole("button", { name: "Usage" });
    expect(usage.getAttribute("aria-expanded")).toBe("false");
    await waitFor(() => expect(api.callsTo("GET", "agent", "/admin/usage").length).toBeGreaterThan(0));
    expect(openPanelCount()).toBe(0);
  });
});

describe("the What Harbor did pill", () => {
  it("names each reply's pill after its own steps", async () => {
    await haveTwoTurns();
    expect(screen.getByRole("button", { name: new RegExp(TITLE1) })).toBe(pillFor(A1));
    expect(screen.getByRole("button", { name: new RegExp(TITLE2.replace(/[()]/g, "\\$&")) })).toBe(pillFor(A2));
    expect(pillFor(A1).textContent).not.toContain("refund");
  });

  it("opens the steps and notes of its own reply only", async () => {
    const user = await haveTwoTurns();

    const second = await openSteps(user, A2);
    for (const part of [TITLE2, "create_refund", DENIED_REASON, NOTE2]) {
      expect(second.textContent, part).toContain(part);
    }
    for (const part of [TITLE1, "get_order", NOTE1]) {
      expect(second.textContent, part).not.toContain(part);
    }

    const first = await openSteps(user, A1);
    for (const part of [TITLE1, "get_order", NOTE1]) {
      expect(first.textContent, part).toContain(part);
    }
    for (const part of [TITLE2, "create_refund", DENIED_REASON, NOTE2]) {
      expect(first.textContent, part).not.toContain(part);
    }
    expect(screen.getAllByRole("region", { name: STEPS_HEADING })).toHaveLength(1);
  });

  it("marks only the pressed pill expanded and points it at the panel", async () => {
    const user = await haveTwoTurns();
    const panel = await openSteps(user, A2);
    expect(panel.id).toBe(SIDE_PANEL_ID);
    expect(pillFor(A2).getAttribute("aria-expanded")).toBe("true");
    expect(pillFor(A2).getAttribute("aria-controls")).toBe(SIDE_PANEL_ID);
    expect(pillFor(A1).getAttribute("aria-expanded")).toBe("false");
    expect(bannerButton("Orders").getAttribute("aria-expanded")).toBe("false");
  });

  it("moves focus to the panel's heading when it opens", async () => {
    const user = await haveOneTurn();
    const panel = await openSteps(user, A1);
    await waitFor(() => expect(document.activeElement).toBe(panelHeading(panel, STEPS_HEADING)));
  });

  it("closes the panel when the same pill is pressed again", async () => {
    const user = await haveOneTurn();
    await openSteps(user, A1);
    await user.click(pillFor(A1));
    await waitFor(() => expect(stepsPanel()).toBeNull());
    expect(pillFor(A1).getAttribute("aria-expanded")).toBe("false");
  });

  it("is not shown under a reply that used no tools and no notes", async () => {
    const plain = "Hello! How can I help?";
    api.on("POST", "agent", MESSAGES, () => sseResponse(sseEvent("reply", { text: plain, outcome: "answered" })));
    api.json("GET", "agent", TRANSCRIPT, transcript([userEntry("hi"), assistantEntry(plain)]));
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, "hi");
    await screen.findByText(plain);
    await waitFor(() => expect(api.callsTo("GET", "agent", TRANSCRIPT).length).toBeGreaterThan(0));
    expect(pills()).toEqual([]);
  });

  it("says Used 1 note under a reply that used a note and no tools, and opens that note", async () => {
    const reply = "Sure, I will email you.";
    api.on("POST", "agent", MESSAGES, () =>
      sseResponse(
        sseEvent("memories", { source: "search", memories: [turnMemory(9, NOTE1)] }) +
          sseEvent("reply", { text: reply, outcome: "answered" }),
      ),
    );
    api.json("GET", "agent", TRANSCRIPT, transcript([userEntry("Email me please"), assistantEntry(reply)]));
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, "Email me please");
    await waitFor(() => expect(pillFor(reply).textContent).toContain("Used 1 note"));
    const panel = await openSteps(user, reply);
    expect(panel.textContent).toContain(NOTE1);
  });

  it("is kept for a turn that ended without a reply", async () => {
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
        userEntry(Q1),
        toolCallEntry("call_1", "get_order", ORDER_ARGS),
        toolResultEntry("call_1", "get_order", ORDER_OUTPUT),
      ]),
    );
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, Q1);
    await findAlert(mainRegion(), /could not answer just now/);
    await waitFor(() => expect(api.callsTo("GET", "agent", TRANSCRIPT).length).toBeGreaterThan(0));

    const pill = await waitFor(() => {
      const found = pills().find((button) => button.textContent.includes(TITLE1));
      if (found === undefined) {
        throw new Error("no pill for the turn without a reply");
      }
      return found;
    });
    await user.click(pill);
    const panel = await screen.findByRole("region", { name: STEPS_HEADING });
    expect(panel.textContent).toContain("get_order");
  });
});

describe("the steps panel's content", () => {
  it("counts the steps and the notes used", async () => {
    const user = await haveOneTurn();
    const panel = await openSteps(user, A1);
    // textContent runs words together ("Close1 step"), so no \b before the digit.
    expect(panel.textContent).toMatch(/(?:^|\D)1 step\b/);
    expect(panel.textContent).toMatch(/(?:^|\D)1 note\b/);
  });

  it("shows each step's title, its tool name in code and its arguments and result under Details", async () => {
    const user = await haveOneTurn();
    const panel = await openSteps(user, A1);
    expect(panel.textContent).toContain(TITLE1);
    const tool = within(panel).getAllByText("get_order").find((el) => el.closest("code") !== null);
    expect(tool, "the tool name is not in a <code> element").toBeDefined();
    const details = Array.from(panel.querySelectorAll("details"));
    const step = details.find((d) => d.querySelector("summary")?.textContent.trim() === "Details");
    expect(step, "no Details disclosure for the step").toBeDefined();
    expect(step?.open).toBe(false);
    expect(step?.textContent).toContain('{\n  "order_id": 1002\n}');
    expect(step?.textContent).toContain("TRK-778899");
  });

  it("shows a refused step's policy reason and the note's type", async () => {
    const user = await haveTwoTurns();
    const panel = await openSteps(user, A2);
    expect(panel.textContent).toContain(DENIED_REASON);
    expect(panel.textContent).toContain("preference");
  });

  it("names the handoff with its ticket and trigger in words", async () => {
    api.on("POST", "agent", MESSAGES, () => sseResponse(sseEvent("reply", { text: ESCALATION_REPLY, outcome: "answered" })));
    api.json("GET", "agent", TRANSCRIPT, escalatedTranscript());
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, REFUND_REQUEST);
    await waitFor(() =>
      expect(pillFor(ESCALATION_REPLY).textContent).toContain("Tried a refund (needs a person) · handed to a person"),
    );
    const panel = await openSteps(user, ESCALATION_REPLY);
    expect(panel.textContent).toContain("Tried a refund (needs a person)");
    expect(panel.textContent).toContain(REFUND_REASON);
    expect(panel.textContent).toContain("Handed to a person · ticket #7");
    expect(panel.textContent).toMatch(/model requested/i);
    expect(panel.textContent).not.toContain("model_requested");
  });
});

describe("review fixes", () => {
  const NOT_FOUND = "No order 9999 belongs to this customer.";

  async function haveTurn(entries: ReturnType<typeof userEntry>[], stream: string, reply: string): Promise<UserEvent> {
    api.on("POST", "agent", MESSAGES, () => sseResponse(stream));
    api.json("GET", "agent", TRANSCRIPT, transcript(entries));
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, "hello");
    await waitFor(() => pillFor(reply));
    return user;
  }

  it("shows a reason line only for a policy decision; a failed result's message stays in Details", async () => {
    const reply = "I could not find that order, and I cannot refund it.";
    const user = await haveTurn(
      [
        userEntry("hello"),
        toolCallEntry("c1", "get_order", '{"order_id":9999}'),
        toolResultEntry("c1", "get_order", JSON.stringify({ error: "order_not_found", message: NOT_FOUND, ok: false })),
        toolCallEntry("c2", "create_refund", REFUND_ARGS),
        toolResultEntry("c2", "create_refund", DENIED_OUTPUT),
        assistantEntry(reply),
      ],
      sseEvent("reply", { text: reply, outcome: "answered" }),
      reply,
    );
    const panel = await openSteps(user, reply);

    const notFound = allContaining(NOT_FOUND, panel);
    expect(notFound.length, "the failed result's message is not in its Details").toBeGreaterThan(0);
    for (const element of notFound) {
      expect(element.closest("details"), "the message shows outside Details as a reason line").not.toBeNull();
    }

    const denied = allContaining(DENIED_REASON, panel);
    expect(denied.some((element) => element.closest("details") === null), "no reason line for the refusal").toBe(true);
  });

  it("lists the notes used before the handoff", async () => {
    const user = await haveTurn(
      escalatedTranscript().messages,
      sseEvent("memories", { source: "search", memories: [turnMemory(5, NOTE1)] }) +
        sseEvent("reply", { text: ESCALATION_REPLY, outcome: "answered" }),
      ESCALATION_REPLY,
    );
    const panel = await openSteps(user, ESCALATION_REPLY);
    const note = allContaining(NOTE1, panel)[0];
    const handoff = allContaining("Handed to a person · ticket #7", panel)[0];
    expect(note, "the note is not in the panel").toBeDefined();
    expect(handoff, "the handoff is not in the panel").toBeDefined();
    expect(isBefore(note as HTMLElement, handoff as HTMLElement)).toBe(true);
  });

  it("leaves Orders pointing at no missing element after a closed pill and a new conversation", async () => {
    const user = await haveOneTurn();
    const panel = await openSteps(user, A1);
    await user.click(within(panel).getByRole("button", { name: "Close" }));
    await waitFor(() => expect(stepsPanel()).toBeNull());
    // The next conversation gets its own id, as the real API gives it, so the closed
    // panel's steps belong to a conversation no longer on screen.
    const NEXT_ID = CONVERSATION_ID + 2;
    api.json("POST", "agent", "/conversations", conversation(NEXT_ID, CUSTOMER_ACCOUNT.id), 201);
    api.json("GET", "agent", `/conversations/${NEXT_ID}`, transcript([], { id: NEXT_ID }));
    await user.click(bannerButton(/new conversation/i));
    await waitFor(() => expect(within(banner()).getByText(`Conversation #${NEXT_ID}`)).toBeTruthy());

    for (const name of ["Orders", /new conversation/i]) {
      const controls = bannerButton(name).getAttribute("aria-controls");
      if (controls !== null) {
        expect(document.getElementById(controls), `aria-controls="${controls}" names no element`).not.toBeNull();
      }
    }
  });

  it("keeps one panel element when it switches from a reply's steps to Orders", async () => {
    const user = await haveOneTurn();
    const steps = await openSteps(user, A1);
    const before = document.getElementById(SIDE_PANEL_ID);
    expect(before).toBe(steps);

    const orders = await openPanel(user, "Orders");
    expect(orders).toBe(steps);
    expect(document.getElementById(SIDE_PANEL_ID)).toBe(before);
    expect(steps.isConnected).toBe(true);
  });
});

describe("closing", () => {
  it("closes with the Close button and returns focus to the pill", async () => {
    const user = await haveOneTurn();
    const panel = await openSteps(user, A1);
    await user.click(within(panel).getByRole("button", { name: "Close" }));
    await waitFor(() => expect(stepsPanel()).toBeNull());
    expect(document.activeElement).toBe(pillFor(A1));
    expect(pillFor(A1).getAttribute("aria-expanded")).toBe("false");
  });

  it("closes with Escape from inside the panel and returns focus to the pill", async () => {
    const user = await haveOneTurn();
    const panel = await openSteps(user, A1);
    await waitFor(() => expect(document.activeElement).toBe(panelHeading(panel, STEPS_HEADING)));
    await user.keyboard("{Escape}");
    await waitFor(() => expect(stepsPanel()).toBeNull());
    expect(document.activeElement).toBe(pillFor(A1));
  });

  it("closes with Escape from outside the panel and leaves focus where it was", async () => {
    const user = await haveOneTurn();
    await openSteps(user, A1);
    await user.click(composer());
    await user.keyboard("{Escape}");
    await waitFor(() => expect(stepsPanel()).toBeNull());
    expect(document.activeElement).toBe(composer());
  });

  it("ignores Escape while an input method is composing", async () => {
    const user = await haveOneTurn();
    await openSteps(user, A1);
    const target = document.activeElement ?? document.body;
    fireEvent.keyDown(target, { key: "Escape", code: "Escape", isComposing: true });
    expect(stepsPanel()).not.toBeNull();
  });

  it("closes when the backdrop is pressed and returns focus to the pill", async () => {
    const user = await haveOneTurn();
    await openSteps(user, A1);
    const backdrop = document.querySelector<HTMLElement>(".side-panel-backdrop");
    expect(backdrop, "no .side-panel-backdrop").not.toBeNull();
    expect(backdrop?.getAttribute("aria-hidden")).toBe("true");
    await user.click(backdrop as HTMLElement);
    await waitFor(() => expect(stepsPanel()).toBeNull());
    expect(document.activeElement).toBe(pillFor(A1));
  });

  it("keeps the pill as the focus target after a poll re-renders the thread", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const HUMAN_REPLY = "Hi, this is Sam from support. I have approved your refund.";
    // Built once, so the entry ids stay the same across polls, as the server's do.
    const base = escalatedTranscript();
    const state = { body: base };
    api.on("POST", "agent", MESSAGES, () => sseResponse(sseEvent("reply", { text: ESCALATION_REPLY, outcome: "answered" })));
    api.on("GET", "agent", TRANSCRIPT, () => jsonResponse(state.body));
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, REFUND_REQUEST);
    await findStatus(/Passed to a person: ticket #7/);
    const panel = await openSteps(user, ESCALATION_REPLY);
    await waitFor(() => expect(document.activeElement).toBe(panelHeading(panel, STEPS_HEADING)));

    state.body = transcript([...base.messages, humanEntry(HUMAN_REPLY, 7)], { status: "escalated", ticket_id: 7 });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(4_500);
    });
    await screen.findByText(HUMAN_REPLY);
    expect(stepsPanel()).not.toBeNull();

    await user.keyboard("{Escape}");
    await waitFor(() => expect(stepsPanel()).toBeNull());
    const pill = pillFor(ESCALATION_REPLY);
    expect(pill.isConnected).toBe(true);
    expect(document.activeElement).toBe(pill);
  });
});

describe("Orders", () => {
  it("opens the customer's orders with status words, dates and totals", async () => {
    const { user } = renderApp("#/chat");
    const panel = await openPanel(user, "Orders");
    await waitFor(() => expect(panel.textContent).toContain("1002"));
    expect(panel.textContent).toContain("1003");
    expect(panel.textContent).toMatch(/delivered/i);
    expect(panel.textContent).toMatch(/shipped/i);
    expect(panel.textContent).toContain(formatMoney(24999));
    expect(panel.textContent).toContain(formatMoney(4500));
    expect(panel.id).toBe(SIDE_PANEL_ID);
  });

  it("reports its state and moves focus to the panel heading", async () => {
    const { user } = renderApp("#/chat");
    const panel = await openPanel(user, "Orders");
    const orders = bannerButton("Orders");
    expect(orders.getAttribute("aria-expanded")).toBe("true");
    expect(orders.getAttribute("aria-controls")).toBe(SIDE_PANEL_ID);
    await waitFor(() => expect(document.activeElement).toBe(panelHeading(panel, "Orders")));
  });

  it("returns focus to Orders when closed", async () => {
    const { user } = renderApp("#/chat");
    const panel = await openPanel(user, "Orders");
    await user.click(within(panel).getByRole("button", { name: "Close" }));
    await waitFor(() => expect(openRegion("Orders")).toBeNull());
    expect(document.activeElement).toBe(bannerButton("Orders"));
    expect(bannerButton("Orders").getAttribute("aria-expanded")).toBe("false");
  });

  it("replaces a reply's steps, and a pill replaces the orders, one at a time", async () => {
    const user = await haveOneTurn();
    await openSteps(user, A1);
    await openPanel(user, "Orders");
    expect(stepsPanel()).toBeNull();
    expect(openPanelCount()).toBe(1);
    expect(pillFor(A1).getAttribute("aria-expanded")).toBe("false");

    await user.click(pillFor(A1));
    await screen.findByRole("region", { name: STEPS_HEADING });
    expect(openRegion("Orders")).toBeNull();
    expect(openPanelCount()).toBe(1);
    expect(bannerButton("Orders").getAttribute("aria-expanded")).toBe("false");
    expect(pillFor(A1).getAttribute("aria-expanded")).toBe("true");
  });
});

describe("Usage", () => {
  it("opens the usage figures on the Console and returns focus on Escape", async () => {
    const { user } = renderApp("#/console");
    const panel = await openPanel(user, "Usage");
    await within(panel).findByRole("table");
    const usage = bannerButton("Usage");
    expect(usage.getAttribute("aria-expanded")).toBe("true");
    expect(usage.getAttribute("aria-controls")).toBe(SIDE_PANEL_ID);
    await waitFor(() => expect(document.activeElement).toBe(panelHeading(panel, "Usage")));
    await user.keyboard("{Escape}");
    await waitFor(() => expect(openRegion("Usage")).toBeNull());
    expect(document.activeElement).toBe(bannerButton("Usage"));
  });
});

describe("resetting", () => {
  it("closes when the view changes and stays closed on coming back", async () => {
    const { user } = renderApp("#/chat");
    await openPanel(user, "Orders");
    await selectView(user, "Memory");
    expect(openPanelCount()).toBe(0);
    await selectView(user, "Chat");
    expect(openPanelCount()).toBe(0);
    expect(bannerButton("Orders").getAttribute("aria-expanded")).toBe("false");
  });

  it("closes the Usage panel when leaving the Console", async () => {
    const { user } = renderApp("#/console");
    await openPanel(user, "Usage");
    await selectView(user, "Chat");
    await selectView(user, "Console");
    expect(openRegion("Usage")).toBeNull();
  });

  it("closes on sign out and stays closed after signing in again", async () => {
    const { user } = renderApp("#/chat");
    await openPanel(user, "Orders");
    await signOut(user);
    expect(openPanelCount()).toBe(0);
    await signIn(user, CUSTOMER_ACCOUNT);
    await screen.findByRole("heading", { level: 1, name: "Chat" });
    expect(openPanelCount()).toBe(0);
  });

  it("closes a reply's steps when a new conversation starts", async () => {
    const user = await haveOneTurn();
    await openSteps(user, A1);
    await user.click(bannerButton(/new conversation/i));
    await waitFor(() => expect(stepsPanel()).toBeNull());
    await waitFor(() => expect(api.callsTo("POST", "agent", "/conversations")).toHaveLength(2));
  });
});

describe("useSidePanel", () => {
  const added: HTMLElement[] = [];

  function attach<T extends HTMLElement>(element: T): T {
    document.body.append(element);
    added.push(element);
    return element;
  }

  function button(label: string): HTMLButtonElement {
    const element = document.createElement("button");
    element.textContent = label;
    return attach(element);
  }

  /** A stand-in for the panel: a #side-panel holding one focusable element. */
  function panelElement(): HTMLButtonElement {
    const section = document.createElement("section");
    section.id = SIDE_PANEL_ID;
    const inside = document.createElement("button");
    inside.textContent = "Close";
    section.append(inside);
    attach(section);
    return inside;
  }

  afterEach(() => {
    for (const element of added.splice(0)) {
      element.remove();
    }
  });

  const ORDERS: PanelContent = { kind: "orders" };
  const USAGE: PanelContent = { kind: "usage" };
  const STEPS_1: PanelContent = { kind: "steps", conversationId: 42, turnIndex: 1 };

  it("compares contents by kind, conversation and turn", () => {
    expect(samePanelContent(ORDERS, { kind: "orders" })).toBe(true);
    expect(samePanelContent(ORDERS, USAGE)).toBe(false);
    expect(samePanelContent(STEPS_1, { kind: "steps", conversationId: 42, turnIndex: 1 })).toBe(true);
    expect(samePanelContent(STEPS_1, { kind: "steps", conversationId: 42, turnIndex: 2 })).toBe(false);
    expect(samePanelContent(STEPS_1, { kind: "steps", conversationId: 43, turnIndex: 1 })).toBe(false);
    expect(samePanelContent(STEPS_1, ORDERS)).toBe(false);
  });

  it("starts closed with nothing to show", () => {
    const { result } = renderHook(() => useSidePanel("chat-customer-1"));
    expect(result.current.open).toBe(false);
    expect(result.current.content).toBeNull();
    expect(result.current.isShowing(ORDERS)).toBe(false);
  });

  it("opens, replaces, and closes when the shown content is toggled again", () => {
    const opener = button("Orders");
    const { result } = renderHook(() => useSidePanel("chat-customer-1"));
    act(() => result.current.toggle(ORDERS, opener));
    expect(result.current.open).toBe(true);
    expect(result.current.isShowing(ORDERS)).toBe(true);

    act(() => result.current.toggle(STEPS_1, opener));
    expect(result.current.isShowing(STEPS_1)).toBe(true);
    expect(result.current.isShowing(ORDERS)).toBe(false);

    act(() => result.current.toggle(STEPS_1, opener));
    expect(result.current.open).toBe(false);
    expect(result.current.isShowing(STEPS_1)).toBe(false);
    // The content stays so the panel can slide out with it.
    expect(result.current.content).toEqual(STEPS_1);
  });

  it("resets when the view or account changes", () => {
    const opener = button("Orders");
    const { result, rerender } = renderHook(({ key }) => useSidePanel(key), {
      initialProps: { key: "chat-customer-1" },
    });
    act(() => result.current.toggle(ORDERS, opener));
    rerender({ key: "memory-customer-1" });
    expect(result.current.open).toBe(false);
    expect(result.current.content).toBeNull();
  });

  it("returns focus to the opener when focus was inside the panel", () => {
    const opener = button("Orders");
    const inside = panelElement();
    const { result } = renderHook(() => useSidePanel("chat-customer-1"));
    act(() => result.current.toggle(ORDERS, opener));
    inside.focus();
    act(() => result.current.close());
    expect(result.current.open).toBe(false);
    expect(document.activeElement).toBe(opener);
  });

  it("returns focus to the opener when focus was on the page body", () => {
    const opener = button("Orders");
    const { result } = renderHook(() => useSidePanel("chat-customer-1"));
    act(() => result.current.toggle(ORDERS, opener));
    (document.activeElement as HTMLElement | null)?.blur();
    act(() => result.current.close());
    expect(document.activeElement).toBe(opener);
  });

  it("leaves focus alone when it was elsewhere on the page", () => {
    const opener = button("Orders");
    const elsewhere = button("Elsewhere");
    const { result } = renderHook(() => useSidePanel("chat-customer-1"));
    act(() => result.current.toggle(ORDERS, opener));
    elsewhere.focus();
    act(() => result.current.close());
    expect(document.activeElement).toBe(elsewhere);
  });

  it("moves focus to the view heading when the opener is gone", () => {
    const heading = attach(document.createElement("h1"));
    heading.id = "view-heading";
    heading.tabIndex = -1;
    const opener = button("Pill");
    const inside = panelElement();
    const { result } = renderHook(() => useSidePanel("chat-customer-1"));
    act(() => result.current.toggle(STEPS_1, opener));
    inside.focus();
    opener.remove();
    act(() => result.current.close());
    expect(document.activeElement).toBe(heading);
  });
});
