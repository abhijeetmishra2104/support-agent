// AC8: with a service stopped, every view says so in an alert instead of going blank, and
// the status line names the service. Every view reads through the agent API (the browser
// calls the store for its health alone), so all three keep working with only the store down.

import { screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import {
  CONVERSATION_ID,
  CUSTOMER_ID,
  type FakeApi,
  createFakeApi,
  findAlert,
  mainRegion,
  memory,
  memoryList,
  openPanel,
  renderApp,
  sendMessage,
  startConversation,
  ticketSummary,
} from "./test/fixtures.ts";

let api: FakeApi;

beforeEach(() => {
  api = createFakeApi();
});

describe("agent API down", () => {
  beforeEach(() => {
    api.down.agent = true;
  });

  it.each(["#/chat", "#/console", "#/memory"])("shows Agent API unreachable on %s", async (hash) => {
    renderApp(hash);
    await findAlert(document.body, /Agent API unreachable/);
  });

  it.each([
    ["#/chat", "Chat"],
    ["#/console", "Console"],
    ["#/memory", "Memory"],
  ])("shows an error under the heading on %s when the sign-in check fails", async (hash, heading) => {
    renderApp(hash);
    await findAlert(mainRegion(), /Agent API/);
    expect(screen.getByRole("heading", { level: 1, name: heading })).toBeTruthy();
  });

  it("shows the view once the agent is back and Try again is pressed", async () => {
    const { user } = renderApp("#/memory");
    await findAlert(mainRegion(), /Agent API/);
    api.down.agent = false;
    await user.click(screen.getByRole("button", { name: /try again/i }));
    await waitFor(() => expect(mainRegion().textContent).toMatch(/no memories/i));
  });

  it("shows an error when the agent stops after the conversation started", async () => {
    api.down.agent = false;
    const { user } = renderApp("#/chat");
    await startConversation(user);
    api.down.agent = true;
    await sendMessage(user, "Where is my order?");
    await findAlert(mainRegion());
    expect(api.callsTo("POST", "agent", `/conversations/${CONVERSATION_ID}/messages`)).toHaveLength(1);
  });
});

describe("store API down", () => {
  beforeEach(() => {
    api.down.store = true;
  });

  it.each(["#/chat", "#/console", "#/memory"])("shows Store API unreachable on %s", async (hash) => {
    renderApp(hash);
    await findAlert(document.body, /Store API unreachable/);
  });

  it("keeps the Console working", async () => {
    api.json("GET", "agent", "/console/tickets", [ticketSummary(7, { reason: "Still listed without the store" })]);
    renderApp("#/console");
    expect((await screen.findAllByText("Still listed without the store")).length).toBeGreaterThan(0);
    expect(mainRegion().querySelector('[role="alert"]')).toBeNull();
  });

  it("keeps Chat's orders panel working", async () => {
    const { user } = renderApp("#/chat");
    const panel = await openPanel(user, "Orders");
    await waitFor(() => expect(panel.textContent).toContain("1002"));
    expect(mainRegion().querySelector('[role="alert"]')).toBeNull();
  });

  it("keeps Memory working for the signed-in customer", async () => {
    api.json(
      "GET",
      "agent",
      `/customers/${CUSTOMER_ID}/memories`,
      memoryList(CUSTOMER_ID, [memory(1, { text: "Shown without the store" })]),
    );
    renderApp("#/memory");
    expect(await screen.findByText("Shown without the store")).toBeTruthy();
  });
});
