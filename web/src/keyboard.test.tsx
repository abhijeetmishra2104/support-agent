// AC9: the main flow with the keyboard alone, and a name on every input. Visible focus and
// phone width are CSS, which jsdom does not lay out; they are checked by hand.

import { screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { DEMO_CUSTOMERS } from "./views/signin/demoAccounts.ts";
import {
  CONVERSATION_ID,
  CUSTOMER_ACCOUNT,
  CUSTOMER_ID,
  type FakeApi,
  assistantEntry,
  createFakeApi,
  expectEveryControlLabelled,
  STEPS_HEADING,
  findEmailFormDisclosure,
  jsonResponse,
  memory,
  memoryList,
  pillFor,
  renderApp,
  sseEvent,
  sseResponse,
  startConversation,
  tabUntil,
  ticket,
  ticketSummary,
  toolCallEntry,
  toolResultEntry,
  transcript,
  userEntry,
} from "./test/fixtures.ts";

const MESSAGES = `/conversations/${CONVERSATION_ID}/messages`;
const TRANSCRIPT = `/conversations/${CONVERSATION_ID}`;

let api: FakeApi;

beforeEach(() => {
  api = createFakeApi();
});

function navButton(name: string): HTMLElement {
  return within(screen.getByRole("navigation", { name: /views/i })).getByRole("button", { name });
}

const is = (target: () => Element) => (el: Element) => el === target();

describe("keyboard use", () => {
  it("reaches the tabs and Sign out with Tab", async () => {
    const { user } = renderApp("#/chat");
    const signOut = await within(screen.getByRole("banner")).findByRole("button", { name: /sign out/i });
    for (const name of ["Chat", "Memory", "Console"]) {
      await tabUntil(user, is(() => navButton(name)), `the ${name} tab`);
    }
    await tabUntil(user, is(() => signOut), "Sign out");
  });

  it("signs in from the keyboard alone", async () => {
    api = createFakeApi({ signedIn: { customer: null, staff: null } });
    const { user } = renderApp("#/chat");
    const details = await findEmailFormDisclosure();
    const summary = details.querySelector("summary");
    if (summary === null) {
      throw new Error("the email form's disclosure has no summary");
    }
    // A native <summary> opens with Enter and Space in browsers; user-event does not
    // simulate that activation, so the test reaches it by Tab, checks it is the real
    // element, then opens it the way activation does.
    expect(details.firstElementChild).toBe(summary);
    await tabUntil(user, is(() => summary), "the email-and-password disclosure");
    expect(details.open).toBe(false);
    await user.click(summary);
    expect(details.open).toBe(true);
    const email = await screen.findByLabelText(/^email/i);
    await tabUntil(user, is(() => email), "the email field");
    await user.keyboard(CUSTOMER_ACCOUNT.email);
    await tabUntil(user, is(() => screen.getByLabelText(/^password/i)), "the password field");
    await user.keyboard(`${CUSTOMER_ACCOUNT.password}{Enter}`);
    const heading = await screen.findByRole("heading", { level: 1, name: "Chat" });
    await waitFor(() => expect(document.activeElement).toBe(heading));
  });

  it("signs in with a demo tile from the keyboard", async () => {
    api = createFakeApi({ signedIn: { customer: null, staff: null } });
    const demo = DEMO_CUSTOMERS[0];
    if (demo === undefined) {
      throw new Error("no demo customers");
    }
    api.accounts.push({ role: "customer", id: 101, name: demo.name, email: demo.email, password: demo.password });
    const { user } = renderApp("#/chat");
    const tile = await screen.findByRole("button", { name: `Continue as ${demo.name}` });
    await tabUntil(user, is(() => tile), "the first demo tile");
    await user.keyboard("{Enter}");
    const heading = await screen.findByRole("heading", { level: 1, name: "Chat" });
    await waitFor(() => expect(document.activeElement).toBe(heading));
    expect(api.callsTo("POST", "agent", "/auth/login")[0]?.body).toEqual({ email: demo.email, password: demo.password });
  });

  it("switches view with Enter on a tab and moves focus to the view heading", async () => {
    const { user } = renderApp("#/chat");
    await tabUntil(user, is(() => navButton("Console")), "the Console tab");
    await user.keyboard("{Enter}");
    const heading = await screen.findByRole("heading", { level: 1, name: "Console" });
    expect(window.location.hash).toBe("#/console");
    await waitFor(() => expect(document.activeElement).toBe(heading));
  });

  it("runs a chat turn from the keyboard: start, type, Shift+Enter, Enter, open the steps", async () => {
    api.on("POST", "agent", MESSAGES, () =>
      sseResponse(
        sseEvent("tool_call", { call_id: "c1", name: "list_orders", arguments: "{}" }) +
          sseEvent("tool_result", { call_id: "c1", name: "list_orders", ok: true, error: null }) +
          sseEvent("reply", { text: "You have two orders.", outcome: "answered" }),
      ),
    );
    api.json(
      "GET",
      "agent",
      TRANSCRIPT,
      transcript([
        userEntry("Where are my orders?\nThanks"),
        toolCallEntry("c1", "list_orders", "{}"),
        toolResultEntry("c1", "list_orders", '{"data": [], "ok": true}'),
        assistantEntry("You have two orders."),
      ]),
    );
    const { user } = renderApp("#/chat");

    await tabUntil(user, is(() => screen.getByRole("button", { name: /new conversation/i })), "New conversation");
    await user.keyboard("{Enter}");
    await waitFor(() => expect(api.callsTo("POST", "agent", "/conversations")).toHaveLength(1));

    const box = await screen.findByRole<HTMLTextAreaElement>("textbox", { name: /message/i });
    await waitFor(() => expect(box.disabled).toBe(false));
    await tabUntil(user, is(() => box), "the composer");
    await user.keyboard("Where are my orders?");
    await user.keyboard("{Shift>}{Enter}{/Shift}");
    expect(box.value).toBe("Where are my orders?\n");
    expect(api.callsTo("POST", "agent", MESSAGES)).toHaveLength(0);

    await user.keyboard("Thanks{Enter}");
    await waitFor(() => expect(api.callsTo("POST", "agent", MESSAGES)).toHaveLength(1));
    expect(api.callsTo("POST", "agent", MESSAGES)[0]?.body).toEqual({ content: "Where are my orders?\nThanks" });

    const pill = await waitFor(() => pillFor("You have two orders."));
    await tabUntil(user, is(() => pill), "the reply's steps pill");
    await user.keyboard("{Enter}");
    const panel = await screen.findByRole("region", { name: STEPS_HEADING });
    expect(pill.getAttribute("aria-expanded")).toBe("true");
    const heading = within(panel).getByRole("heading", { name: STEPS_HEADING });
    await waitFor(() => expect(document.activeElement).toBe(heading));
    expect(panel.textContent).toContain("list_orders");

    const details = panel.querySelector("details");
    const summary = details?.querySelector("summary") ?? null;
    if (details === null || summary === null) {
      throw new Error("the step has no Details disclosure");
    }
    // A native <summary> is what browsers open with Enter and Space; user-event does not
    // simulate that activation, so the test checks the summary is reachable by Tab and is
    // the real element, then opens it the way activation does.
    expect(details.firstElementChild).toBe(summary);
    await tabUntil(user, is(() => summary), "the step's Details summary");
    expect(details.open).toBe(false);
    await user.click(summary);
    expect(details.open).toBe(true);

    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("region", { name: STEPS_HEADING })).toBeNull());
    expect(document.activeElement).toBe(pill);
  });

  it("answers and closes a ticket from the keyboard", async () => {
    const reason = "Keyboard ticket";
    const body = ticket(7, { reason });
    api.json("GET", "agent", "/console/tickets", [ticketSummary(7, { reason })]);
    api.on("GET", "agent", "/console/tickets/7", () => jsonResponse(body));
    api.on("POST", "agent", "/console/tickets/7/replies", () =>
      jsonResponse({ ...body, replies: [{ id: 1, body: "Approved.", created_at: body.created_at }] }, 201),
    );
    api.json("POST", "agent", "/console/tickets/7/close", { ...body, status: "closed" });
    const { user } = renderApp("#/console");
    await screen.findAllByText(reason);

    await tabUntil(
      user,
      (el) => (el.tagName === "BUTTON" || el.tagName === "A") && el.textContent.includes(reason),
      "the ticket in the list",
    );
    await user.keyboard("{Enter}");
    const reply = await screen.findByRole("textbox", { name: /reply/i });

    await tabUntil(user, is(() => reply), "the reply box");
    await user.keyboard("Approved.");
    await tabUntil(user, is(() => screen.getByRole("button", { name: /send reply/i })), "Send reply");
    await user.keyboard("{Enter}");
    await waitFor(() =>
      expect(api.callsTo("POST", "agent", "/console/tickets/7/replies")[0]?.body).toEqual({ body: "Approved." }),
    );

    await tabUntil(user, is(() => screen.getByRole("button", { name: /close ticket/i })), "Close ticket");
    await user.keyboard("{Enter}");
    await waitFor(() => expect(api.callsTo("POST", "agent", "/console/tickets/7/close")).toHaveLength(1));
  });

  it("deletes all memories from the keyboard after confirming", async () => {
    let stored = [memory(1, { text: "Keyboard memory" })];
    api.on("GET", "agent", `/customers/${CUSTOMER_ID}/memories`, () =>
      jsonResponse(memoryList(CUSTOMER_ID, stored)),
    );
    api.on("DELETE", "agent", `/customers/${CUSTOMER_ID}/memories`, () => {
      stored = [];
      return jsonResponse({ customer_id: CUSTOMER_ID, deleted: 1 });
    });
    const { user } = renderApp("#/memory");
    await screen.findByText("Keyboard memory");

    await tabUntil(user, is(() => screen.getByRole("button", { name: /^delete all$/i })), "Delete all");
    await user.keyboard("{Enter}");
    expect(api.callsTo("DELETE", "agent", `/customers/${CUSTOMER_ID}/memories`)).toHaveLength(0);
    const confirm = await screen.findByRole("button", { name: /confirm/i });
    await tabUntil(user, is(() => confirm), "the confirm button");
    await user.keyboard("{Enter}");
    await waitFor(() => expect(api.callsTo("DELETE", "agent", `/customers/${CUSTOMER_ID}/memories`)).toHaveLength(1));
  });
});

describe("accessible names", () => {
  it("names every control in Chat", async () => {
    const { user } = renderApp("#/chat");
    await startConversation(user);
    expect(screen.getByRole("textbox", { name: /message/i })).toBeTruthy();
    expectEveryControlLabelled();
  });

  it.each(["#/chat", "#/console"])("names every control on the sign-in page for %s", async (hash) => {
    createFakeApi({ signedIn: { customer: null, staff: null } });
    renderApp(hash);
    await screen.findByLabelText(/^email/i);
    expect(screen.getByLabelText(/^password/i)).toBeTruthy();
    expectEveryControlLabelled();
  });

  it("names every control in the Console with a ticket open", async () => {
    api.json("GET", "agent", "/console/tickets", [ticketSummary(7, { reason: "Named controls" })]);
    api.json("GET", "agent", "/console/tickets/7", ticket(7, { reason: "Named controls" }));
    const { user } = renderApp("#/console");
    const [item] = await screen.findAllByText("Named controls");
    if (item === undefined) {
      throw new Error("ticket not listed");
    }
    await user.click(item);
    expect(await screen.findByRole("textbox", { name: /reply/i })).toBeTruthy();
    expectEveryControlLabelled();
  });

  it("names every control in Memory", async () => {
    api.json("GET", "agent", `/customers/${CUSTOMER_ID}/memories`, memoryList(CUSTOMER_ID, [memory(1)]));
    renderApp("#/memory");
    await screen.findByText("Memory 1");
    expectEveryControlLabelled();
    for (const button of screen.getAllByRole("button")) {
      expect(button.textContent.trim() !== "" || (button.getAttribute("aria-label") ?? "") !== "").toBe(true);
    }
  });
});
