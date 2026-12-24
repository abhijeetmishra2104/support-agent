// Console usage panel (AC6): every figure of GET /admin/usage for today and the last 7
// days, the daily cost limit line, the refusal counters' note, a refresh every 60 seconds,
// and loading, error and expired-session states. All responses are mocked. Since feature
// 21 the figures sit in the side panel, opened from "Usage" in the top bar; the Console
// keeps polling them whether or not the panel is open.

import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import type { UserEvent } from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { UsageSummary } from "../../api/types.ts";
import {
  CUSTOMER_ACCOUNT,
  REFUSAL_COUNTS_NOTE,
  SIGN_IN_HEADING,
  XSS,
  type FakeApi,
  createFakeApi,
  deferred,
  errorResponse,
  findAlert,
  isBefore,
  jsonResponse,
  openPanel,
  renderApp,
  selectView,
  usageSummary,
  usageWindow,
} from "../../test/fixtures.ts";
import { USAGE_POLL_MS } from "./UsagePanel.tsx";

const USAGE = "/admin/usage";
const UNKNOWN_COST = "unknown (a model has no price)";
const PAUSED = "paused until midnight UTC";
const NO_LIMIT = "No daily cost limit is set.";

// Every figure differs between the two windows and from every other figure, so a value in
// the wrong row or column cannot pass.
const BUSY: UsageSummary = usageSummary({
  today: usageWindow({
    since: "2026-12-23T00:00:00Z",
    conversations_started: 3,
    messages: 17,
    model_calls: 41,
    model_errors: 2,
    cost_usd: 0.0123,
    refused_rate_limit: 5,
    refused_spending_limit: 1,
    tickets_opened: 4,
  }),
  last_7_days: usageWindow({
    since: "2026-12-17T00:00:00Z",
    conversations_started: 30,
    messages: 172,
    model_calls: 418,
    model_errors: 9,
    cost_usd: 1.5,
    refused_rate_limit: 57,
    refused_spending_limit: 8,
    tickets_opened: 19,
  }),
});

// Row label, then the cell text for today and for the last 7 days.
const ROWS: Array<[string, string, string]> = [
  ["Conversations started", "3", "30"],
  ["Messages", "17", "172"],
  ["Model calls", "41", "418"],
  ["Model errors", "2", "9"],
  ["Cost", "$0.0123", "$1.50"],
  ["Refused by the rate limit", "5", "57"],
  ["Refused by the spending limit", "1", "8"],
  ["Tickets opened", "4", "19"],
];

let api: FakeApi;

beforeEach(() => {
  api = createFakeApi();
});

function serve(body: UsageSummary): void {
  api.json("GET", "agent", USAGE, body);
}

function usageCalls(): number {
  return api.callsTo("GET", "agent", USAGE).length;
}

/** Opens the Usage side panel from the top bar. */
async function findPanel(user: UserEvent): Promise<HTMLElement> {
  return openPanel(user, "Usage");
}

/** The panel once its figures are on screen. */
async function findLoadedPanel(user: UserEvent): Promise<HTMLElement> {
  const panel = await findPanel(user);
  await within(panel).findByRole("table");
  return panel;
}

function usageButton(): HTMLElement {
  return within(screen.getByRole("banner")).getByRole("button", { name: "Usage" });
}

/** The today and last-7-days cells of the row headed `label`. */
function cellsOf(panel: HTMLElement, label: string): string[] {
  const header = within(panel).getByRole("rowheader", { name: label });
  const row = header.closest("tr");
  if (row === null) {
    throw new Error(`${label} is not in a table row`);
  }
  return Array.from(row.querySelectorAll("td")).map((cell) => cell.textContent.trim());
}

describe("usage figures", () => {
  it("polls once a minute", () => {
    expect(USAGE_POLL_MS).toBe(60_000);
  });

  it("opens the Usage panel from Usage in the top bar", async () => {
    const { user } = renderApp("#/console");
    const button = await within(screen.getByRole("banner")).findByRole("button", { name: "Usage" });
    expect(button.getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByRole("region", { name: "Usage" })).toBeNull();
    const panel = await findPanel(user);
    expect(within(panel).getByRole("heading", { name: "Usage" })).toBeTruthy();
    expect(usageButton().getAttribute("aria-expanded")).toBe("true");
    await waitFor(() => expect(screen.getByRole("main").textContent).toMatch(/no (open )?tickets/i));
  });

  it("heads the columns Today (UTC) and Last 7 days, in that order", async () => {
    serve(BUSY);
    const { user } = renderApp("#/console");
    const panel = await findLoadedPanel(user);
    const today = within(panel).getByRole("columnheader", { name: "Today (UTC)" });
    const week = within(panel).getByRole("columnheader", { name: "Last 7 days" });
    expect(isBefore(today, week)).toBe(true);
  });

  it.each(ROWS)("shows %s for both windows", async (label, today, week) => {
    serve(BUSY);
    const { user } = renderApp("#/console");
    const panel = await findLoadedPanel(user);
    expect(cellsOf(panel, label)).toEqual([today, week]);
  });

  it("shows a cost the price table cannot work out as unknown, not as zero", async () => {
    serve(
      usageSummary({
        today: usageWindow({ model_calls: 3, cost_usd: null }),
        last_7_days: usageWindow({ model_calls: 9, cost_usd: null }),
      }),
    );
    const { user } = renderApp("#/console");
    const panel = await findLoadedPanel(user);
    expect(cellsOf(panel, "Cost")).toEqual([UNKNOWN_COST, UNKNOWN_COST]);
    expect(panel.textContent).not.toMatch(/NaN|null|undefined/);
  });

  it("shows zero figures as zero", async () => {
    const { user } = renderApp("#/console");
    const panel = await findLoadedPanel(user);
    expect(cellsOf(panel, "Messages")).toEqual(["0", "0"]);
    expect(cellsOf(panel, "Cost")).toEqual(["$0.00", "$0.00"]);
  });

  it("says the refusal counters start again at a restart, and since when they count", async () => {
    const since = "2026-12-23T08:00:00Z";
    serve(usageSummary({ refusal_counts_since: since }));
    const { user } = renderApp("#/console");
    const panel = await findLoadedPanel(user);
    expect(panel.textContent).toContain(REFUSAL_COUNTS_NOTE);
    const time = panel.querySelector(`time[datetime="${since}"]`);
    expect(time).not.toBeNull();
    expect(time?.textContent.trim()).not.toBe("");
  });
});

describe("the daily cost limit", () => {
  it("shows how much of the limit today has used", async () => {
    serve(usageSummary({ daily_limit: { limit_usd: 5, used_usd: 1.25, used_fraction: 0.25, paused: false } }));
    const { user } = renderApp("#/console");
    const panel = await findLoadedPanel(user);
    expect(panel.textContent).toContain("$1.25 of $5.00 used today (25%)");
    expect(panel.textContent).not.toContain(PAUSED);
    expect(panel.textContent).not.toContain(NO_LIMIT);
  });

  it("says the demo is paused once the limit is reached", async () => {
    serve(usageSummary({ daily_limit: { limit_usd: 5, used_usd: 5, used_fraction: 1, paused: true } }));
    const { user } = renderApp("#/console");
    const panel = await findLoadedPanel(user);
    expect(panel.textContent).toContain("$5.00 of $5.00 used today (100%)");
    expect(panel.textContent).toContain(PAUSED);
  });

  it("says when no limit is set", async () => {
    serve(usageSummary({ daily_limit: null }));
    const { user } = renderApp("#/console");
    const panel = await findLoadedPanel(user);
    expect(panel.textContent).toContain(NO_LIMIT);
    expect(panel.textContent).not.toContain("used today");
    expect(panel.textContent).not.toContain(PAUSED);
  });

  it("shows paused, and no made-up figure, when today's cost is unknown", async () => {
    serve(
      usageSummary({
        today: usageWindow({ model_calls: 2, cost_usd: null }),
        daily_limit: { limit_usd: 5, used_usd: null, used_fraction: null, paused: true },
      }),
    );
    const { user } = renderApp("#/console");
    const panel = await findLoadedPanel(user);
    expect(panel.textContent).toContain(PAUSED);
    expect(panel.textContent).toContain(UNKNOWN_COST);
    expect(panel.textContent).not.toMatch(/NaN|null|undefined/);
    expect(panel.textContent).not.toContain(NO_LIMIT);
  });
});

describe("refreshing", () => {
  async function advance(ms: number): Promise<void> {
    await act(async () => {
      await vi.advanceTimersByTimeAsync(ms);
    });
  }

  /** Lets every pending request and render finish without moving the clock. */
  async function settle(): Promise<void> {
    for (let round = 0; round < 20; round += 1) {
      await advance(0);
    }
  }

  it("asks again after exactly 60 seconds, not before", async () => {
    vi.useFakeTimers();
    serve(BUSY);
    renderApp("#/console");
    await settle();
    expect(usageCalls()).toBe(1);
    // A plain click: user-event waits on timers, which are all fake here.
    fireEvent.click(usageButton());
    expect(screen.getByRole("region", { name: "Usage" }).textContent).toContain("$0.0123");
    expect(usageCalls()).toBe(1);

    await advance(USAGE_POLL_MS - 1);
    expect(usageCalls()).toBe(1);
    await advance(1);
    expect(usageCalls()).toBe(2);
  });

  it("shows the new figures after a refresh", async () => {
    vi.useFakeTimers();
    let body = usageSummary({ today: usageWindow({ messages: 17 }) });
    api.on("GET", "agent", USAGE, () => jsonResponse(body));
    renderApp("#/console");
    await settle();
    // A plain click: user-event waits on timers, which are all fake here.
    fireEvent.click(usageButton());
    const panel = screen.getByRole("region", { name: "Usage" });
    expect(cellsOf(panel, "Messages")[0]).toBe("17");

    body = usageSummary({ today: usageWindow({ messages: 18 }) });
    await advance(USAGE_POLL_MS);
    await settle();
    expect(cellsOf(screen.getByRole("region", { name: "Usage" }), "Messages")[0]).toBe("18");
  });
});

describe("loading and errors", () => {
  it("shows a loading state while the summary is on its way", async () => {
    const pending = deferred<Response>();
    api.on("GET", "agent", USAGE, () => pending.promise);
    const { user } = renderApp("#/console");
    const panel = await findPanel(user);
    await waitFor(() => expect(within(panel).queryByRole("status")).not.toBeNull());
    expect(within(panel).queryByRole("table")).toBeNull();
    pending.resolve(jsonResponse(BUSY));
    await within(panel).findByRole("table");
  });

  it("shows the error with a way to try again, and loads on retry", async () => {
    let fail = true;
    api.on("GET", "agent", USAGE, () =>
      fail ? errorResponse(503, "database_unavailable", "Usage figures are unavailable right now.") : jsonResponse(BUSY),
    );
    const { user } = renderApp("#/console");
    const panel = await findPanel(user);
    const alert = await findAlert(panel, /Usage figures are unavailable right now/);

    fail = false;
    await user.click(within(alert).getByRole("button", { name: /try again|retry/i }));
    await within(panel).findByRole("table");
    expect(cellsOf(panel, "Messages")).toEqual(["17", "172"]);
    expect(within(panel).queryByRole("alert")).toBeNull();
  });

  it("keeps the ticket list working when the summary fails", async () => {
    api.error("GET", "agent", USAGE, 500, "internal_error", "Something went wrong.");
    const { user } = renderApp("#/console");
    await findAlert(await findPanel(user), /Something went wrong/);
    await waitFor(() => expect(screen.getByRole("main").textContent).toMatch(/no (open )?tickets/i));
  });

  it("returns to the staff sign-in when the summary is refused, and leaves the customer signed in", async () => {
    api.error("GET", "agent", USAGE, 401, "not_signed_in", "Please sign in.");
    const { user } = renderApp("#/console");
    await screen.findByRole("heading", { level: 1, name: SIGN_IN_HEADING.staff });
    expect(screen.getByRole("main").textContent).toMatch(/expired/i);
    expect(api.callsTo("POST", "agent", "/auth/logout")).toHaveLength(0);

    await selectView(user, "Chat");
    expect(within(screen.getByRole("banner")).getByText(CUSTOMER_ACCOUNT.name)).toBeTruthy();
  });

  it("keeps polling while the panel is closed", async () => {
    vi.useFakeTimers();
    serve(BUSY);
    renderApp("#/console");
    for (let round = 0; round < 20; round += 1) {
      await act(async () => {
        await vi.advanceTimersByTimeAsync(0);
      });
    }
    expect(screen.queryByRole("region", { name: "Usage" })).toBeNull();
    expect(usageCalls()).toBe(1);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(USAGE_POLL_MS);
    });
    expect(usageCalls()).toBe(2);
  });

  it("is never asked for without a staff session", async () => {
    api = createFakeApi({ signedIn: { staff: null } });
    renderApp("#/console");
    await screen.findByRole("heading", { level: 1, name: SIGN_IN_HEADING.staff });
    expect(usageCalls()).toBe(0);
  });
});

describe("text from the response", () => {
  it("is shown as text, never as markup", async () => {
    serve(usageSummary({ refusal_counts_note: XSS }));
    const { user } = renderApp("#/console");
    const panel = await findLoadedPanel(user);
    await waitFor(() => expect(panel.textContent).toContain(XSS));
    expect(panel.querySelector("script, img, b")).toBeNull();
  });
});
