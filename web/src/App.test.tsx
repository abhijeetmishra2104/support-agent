// AC1: one app, three views behind a top bar, switched by hash.

import { screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { createFakeApi, renderApp, type FakeApi } from "./test/fixtures.ts";

let api: FakeApi;

beforeEach(() => {
  api = createFakeApi();
});

function tabs(): HTMLElement {
  return screen.getByRole("navigation", { name: /views/i });
}

describe("app shell", () => {
  it("shows Chat, Console and Memory tabs in the top bar", () => {
    renderApp("#/chat");
    const nav = within(tabs());
    for (const name of ["Chat", "Console", "Memory"]) {
      expect(nav.getByRole("button", { name })).toBeTruthy();
    }
  });

  it.each([
    ["#/chat", "Chat"],
    ["#/console", "Console"],
    ["#/memory", "Memory"],
  ])("mounts the view named by %s", (hash, heading) => {
    renderApp(hash);
    expect(screen.getByRole("heading", { level: 1, name: heading })).toBeTruthy();
    expect(within(tabs()).getByRole("button", { name: heading }).getAttribute("aria-current")).toBe("page");
  });

  it("falls back to Chat for an unknown hash", () => {
    renderApp("#/nowhere");
    expect(screen.getByRole("heading", { level: 1, name: "Chat" })).toBeTruthy();
  });

  it("switches view when a tab is pressed and moves focus to its heading", async () => {
    const { user } = renderApp("#/chat");
    await user.click(within(tabs()).getByRole("button", { name: "Memory" }));
    const heading = await screen.findByRole("heading", { level: 1, name: "Memory" });
    expect(window.location.hash).toBe("#/memory");
    await waitFor(() => expect(document.activeElement).toBe(heading));
    expect(within(tabs()).getByRole("button", { name: "Memory" }).getAttribute("aria-current")).toBe("page");
    expect(within(tabs()).getByRole("button", { name: "Chat" }).getAttribute("aria-current")).toBeNull();
  });

  it("offers the store's customers in a labelled picker, customer 1 selected", async () => {
    renderApp("#/chat");
    const picker = screen.getByRole<HTMLSelectElement>("combobox", { name: /customer/i });
    await screen.findByRole("option", { name: /Grace Hopper/ });
    expect(picker.value).toBe("1");
    expect(screen.getByRole("option", { name: /Ada Lovelace/ })).toBeTruthy();
    expect(api.callsTo("GET", "store", "/customers")).toHaveLength(1);
  });

  it("shows no service status alert while both services are healthy", async () => {
    renderApp("#/chat");
    await waitFor(() => {
      expect(api.callsTo("GET", "agent", "/health").length).toBeGreaterThan(0);
      expect(api.callsTo("GET", "store", "/health").length).toBeGreaterThan(0);
    });
    expect(screen.queryByText(/unreachable/i)).toBeNull();
  });
});
