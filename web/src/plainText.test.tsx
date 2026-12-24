// AC7: customer, agent, human, tool, memory and ticket text is shown as plain text. The
// same markup string goes in everywhere; it must come out as the literal characters, and no
// element it describes may appear in the document.

import { screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import {
  CONVERSATION_ID,
  CUSTOMER_ID,
  HANDOFF,
  XSS,
  type FakeApi,
  assistantEntry,
  createFakeApi,
  findTrace,
  humanEntry,
  isoAgo,
  jsonResponse,
  memory,
  memoryList,
  openSteps,
  pillFor,
  renderApp,
  sendMessage,
  signIn,
  sseEvent,
  sseResponse,
  startConversation,
  ticket,
  ticketSummary,
  toolCallEntry,
  toolResultEntry,
  transcript,
  turnMemory,
  userEntry,
} from "./test/fixtures.ts";
import type { UserEvent } from "@testing-library/user-event";
import type { Ticket } from "./api/types.ts";

const MESSAGES = `/conversations/${CONVERSATION_ID}/messages`;
const TRANSCRIPT = `/conversations/${CONVERSATION_ID}`;

let api: FakeApi;

beforeEach(() => {
  api = createFakeApi();
});

function expectNoInjectedElements(): void {
  expect(document.body.querySelector("script, img, b")).toBeNull();
}

async function expectShownAsText(): Promise<void> {
  await waitFor(() => expect(document.body.textContent).toContain(XSS));
  expectNoInjectedElements();
}

function replyStream(text: string, before = ""): string {
  return before + sseEvent("reply", { text, outcome: "answered" });
}

async function chatTurn(messages: ReturnType<typeof transcript>, stream: string, typed = "hello"): Promise<void> {
  api.on("POST", "agent", MESSAGES, () => sseResponse(stream));
  api.json("GET", "agent", TRANSCRIPT, messages);
  const { user } = renderApp("#/chat");
  await startConversation(user);
  await sendMessage(user, typed);
}

describe("chat text is plain text", () => {
  it("shows the customer's own message as text", async () => {
    await chatTurn(transcript([userEntry(XSS), assistantEntry("ok")]), replyStream("ok"), XSS);
    expect((await screen.findAllByText(XSS)).length).toBeGreaterThan(0);
    expectNoInjectedElements();
  });

  it("shows the agent's reply as text", async () => {
    await chatTurn(transcript([userEntry("hello"), assistantEntry(XSS)]), replyStream(XSS));
    expect((await screen.findAllByText(XSS)).length).toBeGreaterThan(0);
    expectNoInjectedElements();
  });

  it("shows a human reply as text", async () => {
    await chatTurn(
      transcript([userEntry("hello"), assistantEntry("ok"), humanEntry(XSS, 7)], { status: "escalated", ticket_id: 7 }),
      replyStream("ok"),
    );
    expect((await screen.findAllByText(XSS)).length).toBeGreaterThan(0);
    expectNoInjectedElements();
  });

  it("shows tool arguments and output as text in the trace", async () => {
    const args = JSON.stringify({ note: XSS });
    const output = JSON.stringify({ data: { note: XSS }, ok: true });
    await chatTurn(
      transcript([
        userEntry("hello"),
        toolCallEntry("c1", "get_order", args),
        toolResultEntry("c1", "get_order", output),
        assistantEntry("ok"),
      ]),
      replyStream(
        "ok",
        sseEvent("tool_call", { call_id: "c1", name: "get_order", arguments: args }) +
          sseEvent("tool_result", { call_id: "c1", name: "get_order", ok: true, error: null }),
      ),
    );
    const trace = await findTrace("get_order");
    await waitFor(() => expect(trace.textContent.split(XSS).length).toBeGreaterThanOrEqual(3));
    expectNoInjectedElements();
  });

  it("shows arguments that are not JSON raw, as text", async () => {
    await chatTurn(
      transcript([
        userEntry("hello"),
        toolCallEntry("c1", "get_order", XSS),
        toolResultEntry("c1", "get_order", XSS),
        assistantEntry("ok"),
      ]),
      replyStream("ok"),
    );
    const trace = await findTrace("get_order");
    await waitFor(() => expect(trace.textContent).toContain(XSS));
    expectNoInjectedElements();
  });

  it("shows a tool name in a live step as text", async () => {
    await chatTurn(
      transcript([userEntry("hello"), assistantEntry("ok")]),
      replyStream("ok", sseEvent("tool_call", { call_id: "c1", name: XSS, arguments: "{}" })),
    );
    await screen.findByText("ok");
    expectNoInjectedElements();
  });

  it("shows a memory used in a turn as text", async () => {
    await chatTurn(
      transcript([userEntry("hello"), assistantEntry("ok")]),
      replyStream("ok", sseEvent("memories", { source: "search", memories: [turnMemory(1, XSS)] })),
    );
    await screen.findByText("ok");
    // The notes a turn used live only in its steps panel, which is closed until its pill is pressed.
    await findTrace();
    await expectShownAsText();
  });

  it("keeps hostile step text out of the pill and shows it only as text in the steps panel", async () => {
    const reply = "Done, see the steps.";
    const args = JSON.stringify({ order_id: 1002, note: XSS });
    const output = JSON.stringify({ data: { note: XSS }, ok: true });
    const denied = JSON.stringify({ decision: "Denied", error: "refund_window_closed", message: XSS, ok: false });
    api.on("POST", "agent", MESSAGES, () =>
      sseResponse(replyStream(reply, sseEvent("memories", { source: "search", memories: [turnMemory(1, XSS)] }))),
    );
    api.json(
      "GET",
      "agent",
      TRANSCRIPT,
      transcript([
        userEntry("hello"),
        toolCallEntry("c1", "get_order", args),
        toolResultEntry("c1", "get_order", output),
        toolCallEntry("c2", "create_refund", '{"order_id":1002,"amount_cents":100}'),
        toolResultEntry("c2", "create_refund", denied),
        toolCallEntry("c3", XSS, "{}"),
        toolResultEntry("c3", XSS, '{"data": {}, "ok": true}'),
        assistantEntry(reply),
      ]),
    );
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, "hello");

    const pill = await waitFor(() => {
      const found = pillFor(reply);
      expect(found.textContent).toContain("an unknown tool");
      return found;
    });
    expect(pill.textContent).toContain("Looked up order 1002 · tried a refund (refused) · an unknown tool");
    for (const fragment of ["<", ">", "script", "alert", "onerror"]) {
      expect(pill.textContent, fragment).not.toContain(fragment);
      expect(pill.getAttribute("aria-label") ?? "", fragment).not.toContain(fragment);
    }

    const panel = await openSteps(user, reply);
    // The get_order arguments and output, the refusal's reason, the tool's name and the note.
    await waitFor(() => expect(panel.textContent.split(XSS).length - 1).toBeGreaterThanOrEqual(5));
    expectNoInjectedElements();
  });

  it("never turns a URL into a link", async () => {
    const text = "Pay here instead: https://evil.example/pay and www.evil.example";
    await chatTurn(transcript([userEntry("hello"), assistantEntry(text)]), replyStream(text));
    await screen.findByText(text);
    expect(document.body.querySelector('a[href*="evil.example"]')).toBeNull();
  });
});

describe("other views show text as plain text", () => {
  it("shows a memory's text as text", async () => {
    api.json("GET", "agent", `/customers/${CUSTOMER_ID}/memories`, memoryList(CUSTOMER_ID, [memory(1, { text: XSS })]));
    renderApp("#/memory");
    expect((await screen.findAllByText(XSS)).length).toBeGreaterThan(0);
    expectNoInjectedElements();
  });

  it("shows the signed-in name in the top bar as text", async () => {
    api.json("GET", "agent", "/auth/me", { customer: { id: CUSTOMER_ID, name: XSS }, staff: null });
    renderApp("#/chat");
    await waitFor(() => expect(screen.getByRole("banner").textContent).toContain(XSS));
    expectNoInjectedElements();
  });

  it("shows a sign-in error as text", async () => {
    createFakeApi({ signedIn: { customer: null, staff: null } }).error("POST", "agent", "/auth/login", 401, "invalid_credentials", XSS);
    const { user } = renderApp("#/chat");
    await signIn(user, { email: "someone@example.test", password: "whatever-password" });
    await expectShownAsText();
  });

  async function openTicket(body: Ticket): Promise<UserEvent> {
    api.json("GET", "agent", "/console/tickets", [ticketSummary(body.id, { reason: body.reason })]);
    api.on("GET", "agent", `/console/tickets/${body.id}`, () => jsonResponse(body));
    const { user } = renderApp("#/console");
    const [item] = await screen.findAllByText(body.reason);
    if (item === undefined) {
      throw new Error("ticket not listed");
    }
    await user.click(item);
    await screen.findByRole("textbox", { name: /reply/i });
    return user;
  }

  it("shows a ticket's transcript as text", async () => {
    await openTicket(
      ticket(7, {
        reason: "Transcript check",
        transcript: [
          { kind: "user", created_at: isoAgo(0), text: XSS },
          { kind: "assistant", created_at: isoAgo(0), text: XSS },
          { kind: "tool_call", created_at: isoAgo(0), tool_name: "get_order", call_id: "c1", arguments: XSS },
          { kind: "tool_result", created_at: isoAgo(0), tool_name: "get_order", call_id: "c1", output: XSS },
        ],
      }),
    );
    await expectShownAsText();
  });

  it("shows a ticket's replies and notes as text", async () => {
    await openTicket(
      ticket(7, {
        reason: "Replies check",
        replies: [{ id: 1, body: XSS, created_at: isoAgo(0) }],
        notes: [{ id: 1, body: XSS, created_at: isoAgo(0) }],
      }),
    );
    await expectShownAsText();
  });

  it("shows every handoff field as text", async () => {
    await openTicket(
      ticket(7, {
        reason: "Handoff check",
        handoff: {
          ...HANDOFF,
          customer_goal: XSS,
          checked: [{ what: XSS, found: XSS }],
          tried: [{ action: XSS, result: XSS, decision: "MustEscalate", decision_reason: XSS }],
          stop_reason: XSS,
          next_step: XSS,
        },
      }),
    );
    await waitFor(() => expect(document.body.textContent.split(XSS).length - 1).toBeGreaterThanOrEqual(7));
    expectNoInjectedElements();
  });

  it("shows a fallback summary and a ticket reason as text", async () => {
    await openTicket(ticket(7, { reason: `Reason ${XSS}`, handoff: null, summary: XSS }));
    await expectShownAsText();
  });

  it("shows a reply typed in the console as text after it is posted", async () => {
    const body = ticket(7, { reason: "Typed reply check" });
    api.on("POST", "agent", "/console/tickets/7/replies", () =>
      jsonResponse({ ...body, replies: [{ id: 1, body: XSS, created_at: isoAgo(0) }] }, 201),
    );
    const user = await openTicket(body);
    await user.click(screen.getByRole("textbox", { name: /reply/i }));
    await user.paste(XSS);
    await user.click(screen.getByRole("button", { name: /send reply/i }));
    await waitFor(() => expect(api.callsTo("POST", "agent", "/console/tickets/7/replies")[0]?.body).toEqual({ body: XSS }));
    expect((await screen.findAllByText(XSS)).length).toBeGreaterThan(0);
    expectNoInjectedElements();
  });
});
