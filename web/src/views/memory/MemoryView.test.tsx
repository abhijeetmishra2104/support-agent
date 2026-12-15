// Memory: AC6 (list, delete one, delete all with confirmation) and the view's loading,
// empty and error states. A memory is never shown for the wrong customer.

import { screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import type { Memory } from "../../api/types.ts";
import { formatDate } from "../../lib/time.ts";
import {
  CUSTOMER_ID,
  OTHER_CUSTOMER_ID,
  type FakeApi,
  createFakeApi,
  deferred,
  findAlert,
  jsonResponse,
  mainRegion,
  memory,
  memoryList,
  noContent,
  renderApp,
} from "../../test/fixtures.ts";

const LIST = `/customers/${CUSTOMER_ID}/memories`;

const EMAIL = memory(5, {
  type: "preference",
  text: "Prefers email updates over phone calls",
  source_conversation_id: 42,
  created_at: "2026-12-12T10:00:00Z",
});
const BROKEN = memory(6, {
  type: "issue",
  text: "Headphones on order 1002 arrived broken",
  source_conversation_id: 40,
  created_at: "2026-12-08T10:00:00Z",
});

let api: FakeApi;
let stored: Memory[];

beforeEach(() => {
  api = createFakeApi();
  stored = [EMAIL, BROKEN];
  api.on("GET", "agent", LIST, () => jsonResponse(memoryList(CUSTOMER_ID, stored)));
});

function itemFor(text: string): HTMLElement {
  const item = screen.getByText(text).closest<HTMLElement>("li");
  if (item === null) {
    throw new Error(`memory "${text}" is not in a list item`);
  }
  return item;
}

describe("memory list", () => {
  it("shows each memory's type, text, date and source conversation", async () => {
    renderApp("#/memory");
    await screen.findByText(EMAIL.text);
    const email = itemFor(EMAIL.text);
    expect(email.textContent).toMatch(/preference/i);
    expect(email.textContent).toContain(formatDate(EMAIL.created_at));
    expect(email.textContent).toMatch(/conversation\s*#?\s*42\b/i);

    const broken = itemFor(BROKEN.text);
    expect(broken.textContent).toMatch(/issue/i);
    expect(broken.textContent).toContain(formatDate(BROKEN.created_at));
    expect(broken.textContent).toMatch(/conversation\s*#?\s*40\b/i);
  });

  it("asks for the selected customer's memories only", async () => {
    const { user } = renderApp("#/memory");
    await screen.findByText(EMAIL.text);
    api.json(
      "GET",
      "agent",
      `/customers/${OTHER_CUSTOMER_ID}/memories`,
      memoryList(OTHER_CUSTOMER_ID, [memory(9, { text: "Grace's own note" })]),
    );
    await screen.findByRole("option", { name: /Grace Hopper/ });
    await user.selectOptions(screen.getByRole("combobox", { name: /customer/i }), String(OTHER_CUSTOMER_ID));

    expect(await screen.findByText("Grace's own note")).toBeTruthy();
    expect(screen.queryByText(EMAIL.text)).toBeNull();
    expect(screen.queryByText(BROKEN.text)).toBeNull();
  });

  it("says when there are no memories", async () => {
    stored = [];
    renderApp("#/memory");
    await waitFor(() => expect(mainRegion().textContent).toMatch(/no memories/i));
  });

  it("shows a loading state while the list is on its way", async () => {
    const pending = deferred<Response>();
    api.on("GET", "agent", LIST, () => pending.promise);
    renderApp("#/memory");
    await waitFor(() => expect(mainRegion().querySelector('[role="status"]')).not.toBeNull());
    pending.resolve(jsonResponse(memoryList(CUSTOMER_ID, [EMAIL])));
    expect(await screen.findByText(EMAIL.text)).toBeTruthy();
  });

  it("shows an error when memory is unavailable", async () => {
    api.error("GET", "agent", LIST, 503, "memory_unavailable", "Memories are unavailable right now.");
    renderApp("#/memory");
    await findAlert(mainRegion(), /Memories are unavailable right now/);
  });
});

describe("deleting memories (AC6)", () => {
  it("deletes one memory, then reloads the list", async () => {
    api.on("DELETE", "agent", `${LIST}/5`, () => {
      stored = [BROKEN];
      return noContent();
    });
    const { user } = renderApp("#/memory");
    await screen.findByText(EMAIL.text);
    const loads = api.callsTo("GET", "agent", LIST).length;

    await user.click(within(itemFor(EMAIL.text)).getByRole("button", { name: /delete/i }));
    await waitFor(() => expect(screen.queryByText(EMAIL.text)).toBeNull());
    expect(api.callsTo("DELETE", "agent", `${LIST}/5`)).toHaveLength(1);
    expect(api.callsTo("GET", "agent", LIST).length).toBeGreaterThan(loads);
    expect(screen.getByText(BROKEN.text)).toBeTruthy();
  });

  it("reloads without crashing when the memory was already gone", async () => {
    api.on("DELETE", "agent", `${LIST}/5`, () => {
      stored = [BROKEN];
      return jsonResponse({ code: "memory_not_found", message: "That memory no longer exists." }, 404);
    });
    const { user } = renderApp("#/memory");
    await screen.findByText(EMAIL.text);
    const loads = api.callsTo("GET", "agent", LIST).length;

    await user.click(within(itemFor(EMAIL.text)).getByRole("button", { name: /delete/i }));
    await waitFor(() => expect(api.callsTo("GET", "agent", LIST).length).toBeGreaterThan(loads));
    await waitFor(() => expect(screen.queryByText(EMAIL.text)).toBeNull());
    expect(screen.getByText(BROKEN.text)).toBeTruthy();
    expect(screen.getByRole("heading", { level: 1, name: "Memory" })).toBeTruthy();
  });

  it("deletes all memories only after confirmation", async () => {
    api.on("DELETE", "agent", LIST, () => {
      stored = [];
      return jsonResponse({ customer_id: CUSTOMER_ID, deleted: 2 });
    });
    const { user } = renderApp("#/memory");
    await screen.findByText(EMAIL.text);

    await user.click(screen.getByRole("button", { name: /^delete all$/i }));
    expect(api.callsTo("DELETE", "agent", LIST)).toHaveLength(0);
    await user.click(await screen.findByRole("button", { name: /confirm/i }));

    await waitFor(() => expect(api.callsTo("DELETE", "agent", LIST)).toHaveLength(1));
    await waitFor(() => expect(mainRegion().textContent).toMatch(/no memories/i));
  });

  it("sends nothing when Delete all is cancelled", async () => {
    const { user } = renderApp("#/memory");
    await screen.findByText(EMAIL.text);

    await user.click(screen.getByRole("button", { name: /^delete all$/i }));
    await user.click(await screen.findByRole("button", { name: /^cancel$/i }));

    expect(screen.queryByRole("button", { name: /confirm/i })).toBeNull();
    expect(api.calls.filter((call) => call.method === "DELETE")).toHaveLength(0);
    expect(screen.getByText(EMAIL.text)).toBeTruthy();
  });

  it("shows an error when deleting fails", async () => {
    api.error("DELETE", "agent", `${LIST}/5`, 503, "memory_unavailable", "Memories are unavailable right now.");
    const { user } = renderApp("#/memory");
    await screen.findByText(EMAIL.text);
    await user.click(within(itemFor(EMAIL.text)).getByRole("button", { name: /delete/i }));
    await findAlert(mainRegion(), /Memories are unavailable right now/);
  });
});
