// Console: AC4 (ticket with its structured summary, human reply posted there), the
// ticket list (open first, refreshed), close, and loading, empty and error states.

import { act, screen, waitFor, within } from "@testing-library/react";
import type { UserEvent } from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Decision, HandoffSummary, Ticket } from "../../api/types.ts";
import { formatAge } from "../../lib/time.ts";
import {
  DAY,
  HANDOFF,
  HOUR,
  MINUTE,
  type FakeApi,
  allContaining,
  createFakeApi,
  deferred,
  findAlert,
  isBefore,
  isoAgo,
  jsonResponse,
  mainRegion,
  renderApp,
  ticket,
  ticketSummary,
} from "../../test/fixtures.ts";

const REASON = "Refund above the agent's limit on order 1002";
const SNAPSHOT_USER = "Snapshot: please refund order 1002";

let api: FakeApi;

beforeEach(() => {
  api = createFakeApi();
});

function serveTicket(body: Ticket): void {
  api.json("GET", "agent", "/console/tickets", [ticketSummary(body.id, { reason: body.reason, status: body.status })]);
  api.on("GET", "agent", `/console/tickets/${body.id}`, () => jsonResponse(body));
}

async function openTicket(user: UserEvent, reason: string): Promise<void> {
  const [item] = await screen.findAllByText(reason);
  if (item === undefined) {
    throw new Error(`ticket ${reason} not listed`);
  }
  await user.click(item);
}

function replyBox(): HTMLTextAreaElement {
  return screen.getByRole<HTMLTextAreaElement>("textbox", { name: /reply/i });
}

describe("ticket list", () => {
  it("lists open tickets first, then the newest", async () => {
    api.json("GET", "agent", "/console/tickets", [
      ticketSummary(9, { reason: "Closed ticket nine", status: "closed", created_at: isoAgo(10 * MINUTE), closed_at: isoAgo(MINUTE) }),
      ticketSummary(7, { reason: "Open ticket seven", created_at: isoAgo(3 * HOUR) }),
      ticketSummary(5, { reason: "Open ticket five", created_at: isoAgo(2 * DAY) }),
    ]);
    renderApp("#/console");
    const seven = (await screen.findAllByText("Open ticket seven"))[0];
    const five = screen.getAllByText("Open ticket five")[0];
    const nine = screen.getAllByText("Closed ticket nine")[0];
    if (seven === undefined || five === undefined || nine === undefined) {
      throw new Error("a ticket is missing from the list");
    }
    expect(isBefore(seven, five)).toBe(true);
    expect(isBefore(five, nine)).toBe(true);
  });

  it("shows each ticket's customer, reason and age", async () => {
    api.json("GET", "agent", "/console/tickets", [ticketSummary(7, { reason: REASON, created_at: isoAgo(3 * HOUR) })]);
    renderApp("#/console");
    await screen.findAllByText(REASON);
    const text = mainRegion().textContent;
    expect(text).toContain(formatAge(isoAgo(3 * HOUR)));
    expect(text).toMatch(/#1\b|Ada Lovelace/);
  });

  it("says when there are no tickets", async () => {
    renderApp("#/console");
    await waitFor(() => expect(mainRegion().textContent).toMatch(/no (open )?tickets/i));
  });

  it("shows a loading state while the list is on its way", async () => {
    const pending = deferred<Response>();
    api.on("GET", "agent", "/console/tickets", () => pending.promise);
    renderApp("#/console");
    await waitFor(() => expect(mainRegion().querySelector('[role="status"]')).not.toBeNull());
    pending.resolve(jsonResponse([]));
    await waitFor(() => expect(mainRegion().textContent).toMatch(/no (open )?tickets/i));
  });

  it("refreshes the list every few seconds", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const tickets = [ticketSummary(7, { reason: REASON })];
    api.on("GET", "agent", "/console/tickets", () => jsonResponse(tickets));
    renderApp("#/console");
    await screen.findAllByText(REASON);

    tickets.unshift(ticketSummary(8, { reason: "A brand new escalation", created_at: isoAgo(0) }));
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5_500);
    });
    expect((await screen.findAllByText("A brand new escalation")).length).toBeGreaterThan(0);
  });

  it("shows an error when the store returns one", async () => {
    api.error("GET", "agent", "/console/tickets", 503, "store_unavailable", "The store is unavailable right now.");
    renderApp("#/console");
    await findAlert(mainRegion(), /store is unavailable right now/);
  });
});

describe("ticket detail (AC4)", () => {
  it("shows every handoff field above the transcript", async () => {
    serveTicket(ticket(7, { reason: REASON }));
    const { user } = renderApp("#/console");
    await openTicket(user, REASON);

    const goal = (await screen.findAllByText(new RegExp(HANDOFF.customer_goal)))[0];
    const fields = [
      HANDOFF.checked[0]?.what ?? "",
      HANDOFF.checked[0]?.found ?? "",
      HANDOFF.tried[0]?.action ?? "",
      HANDOFF.tried[0]?.result ?? "",
      HANDOFF.tried[0]?.decision_reason ?? "",
      HANDOFF.stop_reason,
      HANDOFF.next_step,
    ];
    for (const field of fields) {
      expect(allContaining(field, mainRegion()).length, field).toBeGreaterThan(0);
    }
    // The decision is shown in words next to the attempt it belongs to.
    const attempt = allContaining(HANDOFF.tried[0]?.action ?? "", mainRegion())[0]?.closest("li");
    expect(attempt, "the attempt is not in a list item").toBeTruthy();
    expect(attempt?.textContent).toMatch(/needs a person/i);

    const snapshot = allContaining(SNAPSHOT_USER, mainRegion())[0];
    if (goal === undefined || snapshot === undefined) {
      throw new Error("goal or transcript missing");
    }
    expect(isBefore(goal, snapshot)).toBe(true);
    expect(allContaining("Snapshot: passing you to a colleague", mainRegion()).length).toBeGreaterThan(0);
  });

  it("falls back to the plain summary when there is no structured handoff", async () => {
    serveTicket(ticket(7, { reason: REASON, handoff: null, summary: "Customer asked for a person by name." }));
    const { user } = renderApp("#/console");
    await openTicket(user, REASON);
    await waitFor(() =>
      expect(allContaining("Customer asked for a person by name.", mainRegion()).length).toBeGreaterThan(0),
    );
    expect(allContaining(SNAPSHOT_USER, mainRegion()).length).toBeGreaterThan(0);
  });

  it("shows the ticket's replies and notes", async () => {
    serveTicket(
      ticket(7, {
        reason: REASON,
        replies: [{ id: 1, body: "We are looking into it.", created_at: isoAgo(HOUR) }],
        notes: [{ id: 1, body: "Customer called twice about this.", created_at: isoAgo(HOUR) }],
      }),
    );
    const { user } = renderApp("#/console");
    await openTicket(user, REASON);
    await waitFor(() => expect(allContaining("We are looking into it.", mainRegion()).length).toBeGreaterThan(0));
    expect(allContaining("Customer called twice about this.", mainRegion()).length).toBeGreaterThan(0);
  });

  it("marks steps cut from the front of the transcript", async () => {
    serveTicket(
      ticket(7, {
        reason: REASON,
        transcript: [
          { kind: "omitted", count: 12 },
          { kind: "user", created_at: isoAgo(HOUR), text: SNAPSHOT_USER },
        ],
      }),
    );
    const { user } = renderApp("#/console");
    await openTicket(user, REASON);
    await waitFor(() => expect(allContaining(SNAPSHOT_USER, mainRegion()).length).toBeGreaterThan(0));
    expect(mainRegion().textContent).toMatch(/\b12\b[^.]*(earlier|older|omitted)|(earlier|older|omitted)[^.]*\b12\b/i);
  });

  it("posts a reply as {body}, clears the box and shows the reply", async () => {
    const body = ticket(7, { reason: REASON });
    serveTicket(body);
    const text = "We have approved the full refund.";
    api.on("POST", "agent", "/console/tickets/7/replies", () =>
      jsonResponse({ ...body, replies: [{ id: 1, body: text, created_at: isoAgo(0) }] }, 201),
    );
    const { user } = renderApp("#/console");
    await openTicket(user, REASON);

    await user.type(await screen.findByRole("textbox", { name: /reply/i }), text);
    await user.click(screen.getByRole("button", { name: /send reply/i }));
    await waitFor(() => expect(api.callsTo("POST", "agent", "/console/tickets/7/replies")).toHaveLength(1));
    expect(api.callsTo("POST", "agent", "/console/tickets/7/replies")[0]?.body).toEqual({ body: text });
    await waitFor(() => expect(replyBox().value).toBe(""));
    expect(allContaining(text, mainRegion()).length).toBeGreaterThan(0);
  });

  it("shows the store's message when the ticket is already closed", async () => {
    serveTicket(ticket(7, { reason: REASON }));
    api.error("POST", "agent", "/console/tickets/7/replies", 409, "ticket_closed", "This ticket is closed and cannot take replies.");
    const { user } = renderApp("#/console");
    await openTicket(user, REASON);
    await user.type(await screen.findByRole("textbox", { name: /reply/i }), "Hello?");
    await user.click(screen.getByRole("button", { name: /send reply/i }));
    await findAlert(mainRegion(), /closed and cannot take replies/);
  });

  it("closes the ticket and shows it as closed", async () => {
    const body = ticket(7, { reason: REASON });
    serveTicket(body);
    const closed: Ticket = { ...body, status: "closed", closed_at: isoAgo(0) };
    api.on("POST", "agent", "/console/tickets/7/close", () => {
      api.on("GET", "agent", "/console/tickets/7", () => jsonResponse(closed));
      api.json("GET", "agent", "/console/tickets", [ticketSummary(7, { reason: REASON, status: "closed" })]);
      return jsonResponse(closed);
    });
    const { user } = renderApp("#/console");
    await openTicket(user, REASON);
    await user.click(await screen.findByRole("button", { name: /close ticket/i }));
    await waitFor(() => expect(api.callsTo("POST", "agent", "/console/tickets/7/close")).toHaveLength(1));
    await waitFor(() => expect(mainRegion().textContent).toMatch(/\bclosed\b/i));
  });

  it("shows an error when the ticket cannot be loaded", async () => {
    api.json("GET", "agent", "/console/tickets", [ticketSummary(7, { reason: REASON })]);
    api.error("GET", "agent", "/console/tickets/7", 404, "ticket_not_found", "Ticket 7 was not found.");
    const { user } = renderApp("#/console");
    await openTicket(user, REASON);
    await findAlert(mainRegion(), /Ticket 7 was not found/);
  });
});

describe("the conversation-first layout", () => {
  it("shows each ticket as a card with the customer, a preview line and the reason in words", async () => {
    api.json("GET", "agent", "/console/tickets", [
      ticketSummary(7, { reason: "refund_above_agent_limit", order_id: 1002, status: "open" }),
    ]);
    renderApp("#/console");
    const reason = (await screen.findAllByText("refund above agent limit"))[0];
    const card = reason?.closest<HTMLElement>("button, a, li");
    expect(card, "the reason is not inside a ticket card").toBeTruthy();
    const text = card?.textContent ?? "";
    expect(text).toContain("Customer #1");
    expect(text).toContain("Ticket #7 · order 1002 · open");
    expect(text).not.toContain("refund_above_agent_limit");
  });

  it("hides the card's avatar glyph from assistive technology", async () => {
    api.json("GET", "agent", "/console/tickets", [ticketSummary(7, { reason: REASON })]);
    renderApp("#/console");
    const reason = (await screen.findAllByText(REASON))[0];
    const card = reason?.closest<HTMLElement>("button, a, li");
    const glyphs = Array.from(card?.querySelectorAll("svg") ?? []);
    expect(glyphs.length).toBeGreaterThan(0);
    for (const glyph of glyphs) {
      expect(glyph.closest('[aria-hidden="true"]')).not.toBeNull();
    }
    expect(within(mainRegion()).queryAllByRole("img")).toHaveLength(0);
  });

  it("heads the open ticket visibly and explains why Harbor handed it over", async () => {
    serveTicket(ticket(7, { reason: REASON }));
    const { user } = renderApp("#/console");
    await openTicket(user, REASON);
    const heading = await screen.findByRole("heading", { name: "Ticket #7" });
    expect(heading.classList.contains("visually-hidden")).toBe(false);
    expect(await screen.findByText("Why Harbor handed this over")).toBeTruthy();
  });
});

describe("handoff summaries the store kept as sent", () => {
  const BOUNDARY_MESSAGE = /This view could not be shown/;
  const LEAKED = /\[object|function |native code/;

  /** The outcome the timeline row holding `text` reports. */
  function outcomeOf(text: string): string | null {
    const row = allContaining(text, mainRegion())[0]?.closest("li") ?? null;
    expect(row, `${text} is not in a timeline row`).not.toBeNull();
    return row?.getAttribute("data-outcome") ?? row?.querySelector("[data-outcome]")?.getAttribute("data-outcome") ?? null;
  }

  async function openWithHandoff(handoff: HandoffSummary): Promise<void> {
    serveTicket(ticket(7, { reason: REASON, handoff }));
    const { user } = renderApp("#/console");
    await openTicket(user, REASON);
    await waitFor(() => expect(allContaining(HANDOFF.customer_goal, mainRegion()).length).toBeGreaterThan(0));
  }

  it.each(["__proto__", "constructor", "toString"])(
    "shows an attempt whose decision is %j without crashing and without words for it",
    async (decision) => {
      vi.spyOn(console, "error").mockImplementation(() => undefined);
      const action = "Refund attempt with a strange decision";
      await openWithHandoff({
        ...HANDOFF,
        tried: [{ action, result: "not done: unknown", decision: decision as Decision, decision_reason: null }],
      });
      expect(screen.queryByText(BOUNDARY_MESSAGE)).toBeNull();
      const row = allContaining(action, mainRegion())[0]?.closest("li");
      expect(row, "the attempt is not shown").toBeTruthy();
      const text = row?.textContent ?? "";
      expect(text).not.toMatch(/needs a person|refused|allowed/i);
      expect(text).not.toContain(decision);
      expect(mainRegion().textContent).not.toMatch(LEAKED);
    },
  );

  it.each(["__proto__", "constructor", "toString", "someone_else"])(
    "shows a handoff whose source is %j without crashing or printing an object",
    async (source) => {
      vi.spyOn(console, "error").mockImplementation(() => undefined);
      await openWithHandoff({ ...HANDOFF, source: source as HandoffSummary["source"] });
      expect(screen.queryByText(BOUNDARY_MESSAGE)).toBeNull();
      expect(allContaining(HANDOFF.next_step, mainRegion()).length).toBeGreaterThan(0);
      expect(mainRegion().textContent).not.toMatch(LEAKED);
    },
  );

  it("marks a checked fact that came back as an error as failed, and a normal one as ok", async () => {
    await openWithHandoff({
      ...HANDOFF,
      checked: [
        { what: "Order 1002 delivery", found: "status delivered; total_cents 24999" },
        { what: "Order 9999 lookup", found: "error: order_not_found" },
      ],
    });
    expect(outcomeOf("Order 1002 delivery")).toBe("ok");
    expect(outcomeOf("Order 9999 lookup")).toBe("failed");
  });

  it("marks an allowed attempt that was not done as failed, and one that was done as ok", async () => {
    await openWithHandoff({
      ...HANDOFF,
      tried: [
        { action: "Refund done on order 1002", result: "done: id 31", decision: "Allowed", decision_reason: null },
        {
          action: "Refund not done on order 1003",
          result: "not done: store_error",
          decision: "Allowed",
          decision_reason: "store_error",
        },
      ],
    });
    expect(outcomeOf("Refund done on order 1002")).toBe("ok");
    expect(outcomeOf("Refund not done on order 1003")).toBe("failed");
  });
});

describe("ticket transcript snapshots the store kept as sent", () => {
  const SNAPSHOT_ASSISTANT = "Snapshot: passing you to a colleague";

  function malformedTicket(): Ticket {
    const transcript = [
      { kind: "user", created_at: isoAgo(HOUR), text: SNAPSHOT_USER },
      // The store keeps whatever JSON it was sent; these two do not match the documented shape.
      { kind: "user", created_at: isoAgo(HOUR), text: {} },
      { kind: "handoff", trigger: null },
      { kind: "assistant", created_at: isoAgo(HOUR), text: SNAPSHOT_ASSISTANT },
    ] as unknown as Ticket["transcript"];
    return ticket(7, { reason: REASON, transcript });
  }

  it("keeps the app on screen when a snapshot entry has the wrong shape", async () => {
    serveTicket(malformedTicket());
    const { user } = renderApp("#/console");
    await openTicket(user, REASON);

    await waitFor(() => expect(allContaining(SNAPSHOT_ASSISTANT).length).toBeGreaterThan(0));
    expect(screen.getByRole("navigation", { name: /views/i })).toBeTruthy();
    expect(screen.getByRole("heading", { level: 1, name: "Console" })).toBeTruthy();
  });

  it("still shows the well-formed entries around a malformed one", async () => {
    serveTicket(malformedTicket());
    const { user } = renderApp("#/console");
    await openTicket(user, REASON);

    await waitFor(() => expect(allContaining(SNAPSHOT_USER, mainRegion()).length).toBeGreaterThan(0));
    expect(allContaining(SNAPSHOT_ASSISTANT, mainRegion()).length).toBeGreaterThan(0);
    expect(allContaining(HANDOFF.customer_goal, mainRegion()).length).toBeGreaterThan(0);
    expect(mainRegion().textContent).not.toContain("[object Object]");
    expect(mainRegion().textContent).not.toMatch(/\bnull\b/);
  });

  it("shows a handoff step without a ticket number, since the snapshot leaves it out", async () => {
    const transcript = [
      { kind: "user", created_at: isoAgo(HOUR), text: SNAPSHOT_USER },
      { kind: "handoff", trigger: "model_requested", action: "created" },
    ] as Ticket["transcript"];
    serveTicket(ticket(7, { reason: REASON, transcript }));
    const { user } = renderApp("#/console");
    await openTicket(user, REASON);

    await waitFor(() => expect(allContaining(SNAPSHOT_USER, mainRegion()).length).toBeGreaterThan(0));
    const text = mainRegion().textContent;
    expect(text).toMatch(/model[ _]requested/i);
    expect(text).not.toContain("#?");
    expect(text).not.toMatch(/#\s*undefined|ticket\s+undefined/i);
    expect(text).not.toMatch(/#\s*null/i);
  });

  it("labels a handoff step opened because policy requires escalation", async () => {
    const transcript = [
      { kind: "user", created_at: isoAgo(HOUR), text: SNAPSHOT_USER },
      { kind: "handoff", trigger: "policy_requires_escalation", action: "created" },
    ] as Ticket["transcript"];
    serveTicket(ticket(7, { reason: REASON, transcript }));
    const { user } = renderApp("#/console");
    await openTicket(user, REASON);

    await waitFor(() => expect(allContaining(SNAPSHOT_USER, mainRegion()).length).toBeGreaterThan(0));
    const text = mainRegion().textContent;
    expect(text).toContain("policy requires escalation");
    expect(text).not.toContain("policy_requires_escalation");
  });
});

describe("polling a closed ticket", () => {
  async function advance(ms: number): Promise<void> {
    await act(async () => {
      await vi.advanceTimersByTimeAsync(ms);
    });
  }

  it("stops re-reading the ticket once it has been closed", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const body = ticket(7, { reason: REASON });
    const closed: Ticket = { ...body, status: "closed", closed_at: isoAgo(0) };
    let current: Ticket = body;
    api.json("GET", "agent", "/console/tickets", [ticketSummary(7, { reason: REASON })]);
    api.on("GET", "agent", "/console/tickets/7", () => jsonResponse(current));
    api.on("POST", "agent", "/console/tickets/7/close", () => {
      current = closed;
      return jsonResponse(closed);
    });
    const { user } = renderApp("#/console");
    await openTicket(user, REASON);
    await user.click(await screen.findByRole("button", { name: /close ticket/i }));
    await waitFor(() => expect(mainRegion().textContent).toMatch(/This ticket is closed/i));
    await advance(100);

    const reads = api.callsTo("GET", "agent", "/console/tickets/7").length;
    await advance(15_000);
    expect(api.callsTo("GET", "agent", "/console/tickets/7")).toHaveLength(reads);
  });

  it("does not keep re-reading a ticket that was already closed when opened", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    serveTicket(ticket(7, { reason: REASON, status: "closed", closed_at: isoAgo(HOUR) }));
    const { user } = renderApp("#/console");
    await openTicket(user, REASON);
    await waitFor(() => expect(mainRegion().textContent).toMatch(/This ticket is closed/i));
    await advance(100);

    const reads = api.callsTo("GET", "agent", "/console/tickets/7").length;
    await advance(15_000);
    expect(api.callsTo("GET", "agent", "/console/tickets/7")).toHaveLength(reads);
  });

  it("keeps re-reading a ticket while it stays open", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    serveTicket(ticket(7, { reason: REASON }));
    const { user } = renderApp("#/console");
    await openTicket(user, REASON);
    await screen.findByRole("button", { name: /close ticket/i });

    const reads = api.callsTo("GET", "agent", "/console/tickets/7").length;
    await advance(15_000);
    expect(api.callsTo("GET", "agent", "/console/tickets/7").length).toBeGreaterThanOrEqual(reads + 2);
  });
});
