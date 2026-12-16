// AC8: with a service stopped, every view says so in an alert instead of going blank. The
// Console keeps working with only the agent down, and the status line names the service.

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

  it("shows an error in Chat when a conversation cannot start", async () => {
    const { user } = renderApp("#/chat");
    await user.click(await screen.findByRole("button", { name: /new conversation/i }));
    await findAlert(mainRegion());
    expect(screen.getByRole("heading", { level: 1, name: "Chat" })).toBeTruthy();
  });

  it("shows an error in Memory", async () => {
    renderApp("#/memory");
    await findAlert(mainRegion());
    expect(screen.getByRole("heading", { level: 1, name: "Memory" })).toBeTruthy();
  });

  it("keeps the Console working", async () => {
    api.json("GET", "store", "/tickets", [ticketSummary(7, { reason: "Still listed without the agent" })]);
    renderApp("#/console");
    expect((await screen.findAllByText("Still listed without the agent")).length).toBeGreaterThan(0);
    expect(mainRegion().querySelector('[role="alert"]')).toBeNull();
  });

  it("still shows the selected customer's orders in Chat", async () => {
    renderApp("#/chat");
    await waitFor(() => expect(mainRegion().textContent).toContain("1002"));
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

  it("shows an error in the Console", async () => {
    renderApp("#/console");
    await findAlert(mainRegion());
    expect(screen.getByRole("heading", { level: 1, name: "Console" })).toBeTruthy();
  });

  it("shows an error in Chat's orders panel", async () => {
    renderApp("#/chat");
    await findAlert(mainRegion());
    expect(screen.getByRole("heading", { level: 1, name: "Chat" })).toBeTruthy();
  });

  it("keeps Memory working for the current customer", async () => {
    api.json(
      "GET",
      "agent",
      `/customers/${CUSTOMER_ID}/memories`,
      memoryList(CUSTOMER_ID, [memory(1, { text: "Shown without the store" })]),
    );
    renderApp("#/memory");
    expect(await screen.findByText("Shown without the store")).toBeTruthy();
  });

  it("keeps the customer picker usable on the current customer", async () => {
    renderApp("#/chat");
    await findAlert(document.body, /customer list/i);
    const picker = screen.getByRole<HTMLSelectElement>("combobox", { name: /customer/i });
    expect(picker.value).toBe(String(CUSTOMER_ID));
  });
});
