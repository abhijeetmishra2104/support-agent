// AC1: one app, three views behind a top bar, switched by hash.

import { screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Ticket } from "./api/types.ts";
import {
  CUSTOMER_ACCOUNT,
  CUSTOMER_ID,
  OTHER_CUSTOMER_ACCOUNT,
  OTHER_CUSTOMER_ID,
  createFakeApi,
  findAlert,
  jsonResponse,
  mainRegion,
  memory,
  memoryList,
  renderApp,
  selectView,
  startConversation,
  switchCustomer,
  ticketSummary,
  type FakeApi,
} from "./test/fixtures.ts";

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

  it("orders the tabs Chat, Memory, Console", () => {
    renderApp("#/chat");
    const names = within(tabs())
      .getAllByRole("button")
      .map((button) => button.textContent.trim());
    expect(names).toEqual(["Chat", "Memory", "Console"]);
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

  it("names the signed-in customer in the top bar, with Sign out, and offers no picker", async () => {
    renderApp("#/chat");
    const banner = screen.getByRole("banner");
    expect(await within(banner).findByText(CUSTOMER_ACCOUNT.name)).toBeTruthy();
    expect(within(banner).getByRole("button", { name: /sign out/i })).toBeTruthy();
    expect(screen.queryByRole("combobox")).toBeNull();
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

// The Console checks a ticket's shape itself and warns, so the view error boundary is never
// reached here; that boundary is exercised in its own describe below.
describe("a half-formed ticket", () => {
  const REASON = "Ticket whose body came back half-formed";
  const BOUNDARY_MESSAGE = /This view could not be shown/;

  /** A ticket with its summary fields but none of its lists or handoff: a shape the
   * Console cannot draw, as a store at a different version might send. */
  function serveHalfFormedTicket(): void {
    api.json("GET", "agent", "/console/tickets", [ticketSummary(7, { reason: REASON })]);
    const body = { ...ticketSummary(7, { reason: REASON }), summary: "Half-formed" } as unknown as Ticket;
    api.on("GET", "agent", "/console/tickets/7", () => jsonResponse(body));
  }

  async function openHalfFormedTicket(): Promise<ReturnType<typeof renderApp>> {
    serveHalfFormedTicket();
    const rendered = renderApp("#/console");
    const [item] = await screen.findAllByText(REASON);
    if (item === undefined) {
      throw new Error("ticket not listed");
    }
    await rendered.user.click(item);
    return rendered;
  }

  it("shows a warning instead of a blank page and keeps the top bar", async () => {
    await openHalfFormedTicket();
    await findAlert();
    expect(screen.queryByText(BOUNDARY_MESSAGE)).toBeNull();
    expect(tabs()).toBeTruthy();
    expect(within(screen.getByRole("banner")).getByRole("button", { name: /sign out/i })).toBeTruthy();
  });

  it("shows a warning and keeps the app usable", async () => {
    const { user } = await openHalfFormedTicket();
    await findAlert();
    expect(screen.queryByText(BOUNDARY_MESSAGE)).toBeNull();

    await selectView(user, "Chat");
    expect(screen.getByRole("button", { name: /new conversation/i })).toBeTruthy();
    await selectView(user, "Memory");
    expect(within(tabs()).getByRole("button", { name: "Memory" }).getAttribute("aria-current")).toBe("page");
  });
});

describe("the view error boundary", () => {
  // The boundary's own message, not a view's: proves the boundary caught the failure.
  const BOUNDARY_MESSAGE = /This view could not be shown/;
  const MEMORIES = `/customers/${CUSTOMER_ID}/memories`;
  const GOOD = memory(5, { text: "Prefers email updates over phone calls" });

  /** A memory whose text came back as an object, as an agent at a different version
   * might send: the Memory view renders the text as a React child, which throws. */
  const MALFORMED = memory(6, { text: { en: "Prefers email" } as unknown as string });

  beforeEach(() => {
    // React and the boundary log the caught error; keep the test output readable.
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    api.json("GET", "agent", MEMORIES, memoryList(CUSTOMER_ID, [MALFORMED]));
  });

  function boundaryAlert(): HTMLElement | undefined {
    return within(mainRegion())
      .queryAllByRole("alert")
      .find((el) => BOUNDARY_MESSAGE.test(el.textContent));
  }

  it("catches a view that throws on a malformed response and keeps the top bar", async () => {
    renderApp("#/memory");
    await findAlert(mainRegion(), BOUNDARY_MESSAGE);

    expect(within(tabs()).getByRole("button", { name: "Memory" }).getAttribute("aria-current")).toBe("page");
    for (const name of ["Chat", "Console", "Memory"]) {
      expect(within(tabs()).getByRole("button", { name })).toBeTruthy();
    }
    expect(within(screen.getByRole("banner")).getByRole("button", { name: /sign out/i })).toBeTruthy();
  });

  it("clears the alert when another view is picked, and that view works", async () => {
    const { user } = renderApp("#/memory");
    await findAlert(mainRegion(), BOUNDARY_MESSAGE);

    await selectView(user, "Chat");
    expect(boundaryAlert()).toBeUndefined();
    const box = await startConversation(user);
    expect(box.disabled).toBe(false);
  });

  it("renders the view normally when it is picked again with a good response", async () => {
    const { user } = renderApp("#/memory");
    await findAlert(mainRegion(), BOUNDARY_MESSAGE);

    await selectView(user, "Chat");
    api.json("GET", "agent", MEMORIES, memoryList(CUSTOMER_ID, [GOOD]));
    await selectView(user, "Memory");

    expect(await screen.findByText(GOOD.text)).toBeTruthy();
    expect(boundaryAlert()).toBeUndefined();
  });

  it("renders the view normally when another customer signs in", async () => {
    api.json(
      "GET",
      "agent",
      `/customers/${OTHER_CUSTOMER_ID}/memories`,
      memoryList(OTHER_CUSTOMER_ID, [memory(9, { text: "Grace's own note" })]),
    );
    const { user } = renderApp("#/memory");
    await findAlert(mainRegion(), BOUNDARY_MESSAGE);

    await switchCustomer(user, OTHER_CUSTOMER_ACCOUNT);

    expect(await screen.findByText("Grace's own note")).toBeTruthy();
    expect(screen.getByRole("heading", { level: 1, name: "Memory" })).toBeTruthy();
    expect(boundaryAlert()).toBeUndefined();
  });
});
