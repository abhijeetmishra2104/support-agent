// Shared test doubles for the web tests: a fake `fetch` that routes requests by method,
// service and path to fixture responses, builders for SSE bodies and transcript entries,
// and small helpers for driving <App /> the way a person would.

import { render, screen, waitFor, within, type RenderResult } from "@testing-library/react";
import userEvent, { type UserEvent } from "@testing-library/user-event";
import { createElement } from "react";
import { expect, vi } from "vitest";
import { App } from "../App.tsx";
import { SIDE_PANEL_ID } from "../hooks/useSidePanel.ts";
import type {
  Account,
  Conversation,
  EndResult,
  HandoffSummary,
  Memory,
  MemoryList,
  OrderSummary,
  SessionRole,
  Ticket,
  TicketSummary,
  Transcript,
  TranscriptEntry,
  TranscriptKind,
  TurnMemory,
  UsageSummary,
  UsageWindow,
} from "../api/types.ts";

export type Service = "agent" | "store";

const DEFAULT_BASE_URLS: Record<Service, string> = {
  agent: "http://localhost:8001",
  store: "http://localhost:8000",
};

function configuredBase(service: Service): string {
  const value =
    service === "agent" ? import.meta.env.VITE_AGENT_API_URL : import.meta.env.VITE_STORE_API_URL;
  const url = value !== undefined && value.trim() !== "" ? value.trim() : DEFAULT_BASE_URLS[service];
  return url.replace(/\/+$/, "");
}

export const BASE_URLS: Record<Service, string> = {
  agent: configuredBase("agent"),
  store: configuredBase("store"),
};

/** The string every plain-text test feeds in: it must come out as text, never markup. */
export const XSS = "<script>alert(1)</script><img src=x onerror=alert(1)><b>x</b>";

// ---------------------------------------------------------------------------------------
// Responses

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

export function noContent(): Response {
  return new Response(null, { status: 204 });
}

export function errorResponse(status: number, code: string, message: string): Response {
  return jsonResponse({ code, message }, status);
}

export function abortError(): Error {
  const error = new Error("The operation was aborted.");
  error.name = "AbortError";
  return error;
}

export interface Deferred<T> {
  promise: Promise<T>;
  resolve: (value: T) => void;
  reject: (reason: unknown) => void;
}

export function deferred<T>(): Deferred<T> {
  let resolve: (value: T) => void = () => undefined;
  let reject: (reason: unknown) => void = () => undefined;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

// ---------------------------------------------------------------------------------------
// Fake fetch

export interface RecordedCall {
  method: string;
  service: Service;
  /** The path after the service's base URL, query string included. */
  path: string;
  url: string;
  /** The parsed JSON body, or null when there was none. */
  body: unknown;
  headers: Record<string, string>;
  init: RequestInit;
  signal: AbortSignal | null;
}

export type Handler = (call: RecordedCall) => Response | Promise<Response>;

/** An account the fake agent API signs in. */
export interface FakeAccount {
  role: SessionRole;
  id: number;
  name: string;
  email: string;
  password: string;
}

export const NOT_SIGNED_IN = { code: "not_signed_in", message: "Please sign in." } as const;
export const INVALID_CREDENTIALS = {
  code: "invalid_credentials",
  message: "The email or password is not right.",
} as const;

/** The agent routes a customer session guards, and the ones a staff session guards. */
function roleFor(service: Service, path: string): SessionRole | null {
  if (service !== "agent") {
    return null;
  }
  if (path.startsWith("/console/") || path.startsWith("/admin/")) {
    return "staff";
  }
  if (path.startsWith("/conversations") || path.startsWith("/customers/")) {
    return "customer";
  }
  return null;
}

function routeKey(method: string, service: Service, path: string): string {
  return `${method.toUpperCase()} ${service} ${path}`;
}

function headersOf(init: RequestInit): Record<string, string> {
  const headers = new Headers(init.headers);
  const result: Record<string, string> = {};
  headers.forEach((value, key) => {
    result[key] = value;
  });
  return result;
}

/**
 * Stands in for both services. Routes are exact (method, service, path) matches; an
 * unrouted request gets a 404 and is recorded in `unmatched`. Setting `down.agent` or
 * `down.store` makes every request to that service reject, as fetch does when nothing
 * listens on the port.
 *
 * Like the real agent API, it keeps who is signed in (`session`): conversation and
 * customer routes answer 401 not_signed_in without a customer session, /customers/{id}/...
 * answers 404 for another customer's id, and /console/ and /admin/ routes need a staff
 * session.
 * Setting `session.customer` or `session.staff` to null mimics a cookie that expired.
 */
export class FakeApi {
  readonly calls: RecordedCall[] = [];
  readonly unmatched: RecordedCall[] = [];
  readonly down: Record<Service, boolean> = { agent: false, store: false };
  readonly session: Record<SessionRole, Account | null> = { customer: null, staff: null };
  readonly accounts: FakeAccount[] = [];
  private readonly routes = new Map<string, Handler>();

  /** Signs `account` in on the fake server, as a successful login would. */
  signInAs(account: FakeAccount): this {
    this.session[account.role] = { id: account.id, name: account.name };
    return this;
  }

  /** The guard the real agent API applies before any handler runs. */
  private refusal(call: RecordedCall): Response | null {
    const role = roleFor(call.service, call.path);
    if (role === null) {
      return null;
    }
    const account = this.session[role];
    if (account === null) {
      return errorResponse(401, NOT_SIGNED_IN.code, NOT_SIGNED_IN.message);
    }
    const customerId = /^\/customers\/(\d+)\//.exec(call.path)?.[1];
    if (role === "customer" && customerId !== undefined && Number(customerId) !== account.id) {
      return errorResponse(404, "customer_not_found", "No customer with that id.");
    }
    return null;
  }

  on(method: string, service: Service, path: string, handler: Handler): this {
    this.routes.set(routeKey(method, service, path), handler);
    return this;
  }

  /** Answers with `body` as JSON. The body is serialised per call, so later changes to the
   * same object are seen by later requests. */
  json(method: string, service: Service, path: string, body: unknown, status = 200): this {
    return this.on(method, service, path, () => jsonResponse(body, status));
  }

  error(method: string, service: Service, path: string, status: number, code: string, message: string): this {
    return this.on(method, service, path, () => errorResponse(status, code, message));
  }

  callsTo(method: string, service: Service, path: string): RecordedCall[] {
    return this.calls.filter(
      (call) => call.method === method.toUpperCase() && call.service === service && call.path === path,
    );
  }

  readonly fetch = (input: RequestInfo | URL, init: RequestInit = {}): Promise<Response> => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    const service: Service | null = url.startsWith(`${BASE_URLS.agent}/`)
      ? "agent"
      : url.startsWith(`${BASE_URLS.store}/`)
        ? "store"
        : null;
    if (service === null) {
      return Promise.reject(new TypeError(`test fetch: unexpected URL ${url}`));
    }
    const method = (init.method ?? "GET").toUpperCase();
    let body: unknown = null;
    if (typeof init.body === "string") {
      try {
        body = JSON.parse(init.body);
      } catch {
        body = init.body;
      }
    }
    const signal = init.signal ?? null;
    const call: RecordedCall = {
      method,
      service,
      path: url.slice(BASE_URLS[service].length),
      url,
      body,
      headers: headersOf(init),
      init,
      signal,
    };
    this.calls.push(call);

    if (signal?.aborted === true) {
      return Promise.reject(abortError());
    }
    if (this.down[service]) {
      return Promise.reject(new TypeError("Failed to fetch"));
    }
    const refused = this.refusal(call);
    if (refused !== null) {
      return Promise.resolve(refused);
    }
    const handler = this.routes.get(routeKey(method, service, call.path));
    if (handler === undefined) {
      this.unmatched.push(call);
      return Promise.resolve(errorResponse(404, "not_found", `No fake route for ${method} ${call.path}`));
    }
    const result = Promise.resolve().then(() => handler(call));
    if (signal === null) {
      return result;
    }
    return new Promise<Response>((resolve, reject) => {
      const onAbort = (): void => reject(abortError());
      signal.addEventListener("abort", onAbort, { once: true });
      result.then(
        (response) => {
          signal.removeEventListener("abort", onAbort);
          resolve(response);
        },
        (error: unknown) => {
          signal.removeEventListener("abort", onAbort);
          reject(error instanceof Error ? error : new Error(String(error)));
        },
      );
    });
  };

  install(): this {
    vi.stubGlobal("fetch", vi.fn(this.fetch));
    return this;
  }
}

// ---------------------------------------------------------------------------------------
// Server-sent events

export function sseEvent(event: string, data: unknown): string {
  return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
}

/** Splits the UTF-8 bytes of `text` into chunks of `chunkBytes`, which can cut through
 * a line, a CRLF pair or a multi-byte character. */
export function byteChunks(text: string, chunkBytes: number): Uint8Array[] {
  const bytes = new TextEncoder().encode(text);
  const chunks: Uint8Array[] = [];
  for (let start = 0; start < bytes.length; start += chunkBytes) {
    chunks.push(bytes.slice(start, start + chunkBytes));
  }
  return chunks;
}

function streamOf(chunks: Uint8Array[]): ReadableStream<Uint8Array> {
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(chunk);
      }
      controller.close();
    },
  });
}

/** A complete event-stream response, optionally cut into byte chunks of `chunkBytes`. */
export function sseResponse(text: string, chunkBytes?: number): Response {
  const chunks = chunkBytes === undefined ? [new TextEncoder().encode(text)] : byteChunks(text, chunkBytes);
  return new Response(streamOf(chunks), {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  });
}

export interface ControlledStream {
  /** Route handler: answers 200 with a stream the test feeds by hand. */
  handler: Handler;
  push: (text: string) => void;
  close: () => void;
  /** Drops the connection mid-stream. */
  fail: () => void;
  /** True once the request was made and the stream exists. */
  readonly started: boolean;
}

/** An event stream the test writes into step by step, to see what the UI shows between
 * events. Aborting the request errors the stream, as a real fetch does. */
export function controlledStream(): ControlledStream {
  const encoder = new TextEncoder();
  let controller: ReadableStreamDefaultController<Uint8Array> | null = null;
  let finished = false;
  const queued: Array<() => void> = [];

  function run(action: (c: ReadableStreamDefaultController<Uint8Array>) => void): void {
    if (finished) {
      return;
    }
    if (controller === null) {
      queued.push(() => run(action));
      return;
    }
    try {
      action(controller);
    } catch {
      finished = true;
    }
  }

  const stream: ControlledStream = {
    handler: (call) => {
      const body = new ReadableStream<Uint8Array>({
        start(c) {
          controller = c;
          for (const action of queued.splice(0)) {
            action();
          }
        },
      });
      call.signal?.addEventListener("abort", () => {
        run((c) => {
          finished = true;
          c.error(abortError());
        });
      });
      return new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } });
    },
    push: (text) => run((c) => c.enqueue(encoder.encode(text))),
    // `finished` is set inside the action, so a close queued before the request is made
    // still runs once the stream exists.
    close: () =>
      run((c) => {
        finished = true;
        c.close();
      }),
    fail: () =>
      run((c) => {
        finished = true;
        c.error(new TypeError("network error"));
      }),
    get started() {
      return controller !== null;
    },
  };
  return stream;
}

// ---------------------------------------------------------------------------------------
// Fixture data

export const NOW = Date.now();
export const MINUTE = 60_000;
export const HOUR = 60 * MINUTE;
export const DAY = 24 * HOUR;

export function isoAgo(ms: number): string {
  return new Date(NOW - ms).toISOString();
}

export const CUSTOMER_ID = 1;
export const OTHER_CUSTOMER_ID = 2;
export const CONVERSATION_ID = 42;
export const OTHER_CONVERSATION_ID = 43;

export const CUSTOMER_ACCOUNT: FakeAccount = {
  role: "customer",
  id: CUSTOMER_ID,
  name: "Ada Lovelace",
  email: "ada@example.test",
  password: "ada-test-password",
};

export const OTHER_CUSTOMER_ACCOUNT: FakeAccount = {
  role: "customer",
  id: OTHER_CUSTOMER_ID,
  name: "Grace Hopper",
  email: "grace@example.test",
  password: "grace-test-password",
};

export const STAFF_ACCOUNT: FakeAccount = {
  role: "staff",
  id: 1,
  name: "Sam Staff",
  email: "sam@example.test",
  password: "sam-test-password",
};

export const ORDERS: OrderSummary[] = [
  {
    id: 1003,
    customer_id: CUSTOMER_ID,
    status: "shipped",
    placed_at: "2026-12-10T09:30:00Z",
    shipped_at: "2026-12-11T12:00:00Z",
    delivered_at: null,
    total_cents: 4500,
    refunded_cents: 0,
  },
  {
    id: 1002,
    customer_id: CUSTOMER_ID,
    status: "delivered",
    placed_at: "2026-12-01T12:00:00Z",
    shipped_at: "2026-12-02T12:00:00Z",
    delivered_at: "2026-12-04T12:00:00Z",
    total_cents: 24999,
    refunded_cents: 0,
  },
];

export function conversation(id: number, customerId: number): Conversation {
  return { id, customer_id: customerId, created_at: isoAgo(MINUTE), memory_mode: "memories", ended_at: null };
}

let nextEntryId = 1;

export function entry(kind: TranscriptKind | (string & {}), fields: Partial<TranscriptEntry> = {}): TranscriptEntry {
  nextEntryId += 1;
  return {
    id: nextEntryId,
    kind: kind as TranscriptKind,
    created_at: isoAgo(MINUTE),
    text: null,
    tool_name: null,
    call_id: null,
    arguments: null,
    output: null,
    ticket_id: null,
    trigger: null,
    action: null,
    ...fields,
  };
}

export const userEntry = (text: string): TranscriptEntry => entry("user", { text });
export const assistantEntry = (text: string): TranscriptEntry => entry("assistant", { text });
export const humanEntry = (text: string, ticketId: number, id?: number): TranscriptEntry =>
  entry("human", { text, ticket_id: ticketId, ...(id === undefined ? {} : { id }) });
export const toolCallEntry = (callId: string, name: string, args: string): TranscriptEntry =>
  entry("tool_call", { call_id: callId, tool_name: name, arguments: args });
export const toolResultEntry = (callId: string, name: string, output: string): TranscriptEntry =>
  entry("tool_result", { call_id: callId, tool_name: name, output });
export const handoffEntry = (ticketId: number): TranscriptEntry =>
  entry("handoff", { ticket_id: ticketId, trigger: "model_requested", action: "created" });

export function transcript(messages: TranscriptEntry[], overrides: Partial<Transcript> = {}): Transcript {
  return {
    id: CONVERSATION_ID,
    customer_id: CUSTOMER_ID,
    created_at: isoAgo(MINUTE),
    status: "open",
    ticket_id: null,
    human_replies_complete: true,
    messages,
    ...overrides,
  };
}

export const REFUND_REASON =
  "A refund of $249.99 on order 1002 would take the agent-approved refunds on that order above " +
  "the $100.00 the agent may approve per order on its own. This refund needs a human's approval.";

/** The transcript of an over-limit refund turn that ends in an escalation to ticket 7. */
export function escalatedTranscript(extra: TranscriptEntry[] = [], overrides: Partial<Transcript> = {}): Transcript {
  return transcript(
    [
      userEntry("I want a full refund on order 1002, the headphones arrived broken"),
      toolCallEntry("call_refund", "create_refund", '{"order_id":1002,"amount_cents":24999}'),
      toolResultEntry(
        "call_refund",
        "create_refund",
        JSON.stringify({
          decision: "MustEscalate",
          error: "refund_above_agent_limit",
          message: REFUND_REASON,
          ok: false,
        }),
      ),
      toolCallEntry("call_escalate", "escalate_to_human", '{"reason":"refund above limit"}'),
      toolResultEntry("call_escalate", "escalate_to_human", JSON.stringify({ data: { ticket_id: 7 }, ok: true })),
      handoffEntry(7),
      assistantEntry("I have passed this to a colleague who can approve the refund."),
      ...extra,
    ],
    { status: "escalated", ticket_id: 7, ...overrides },
  );
}

export function memory(id: number, fields: Partial<Memory> = {}): Memory {
  return {
    id,
    type: "preference",
    text: `Memory ${id}`,
    source_conversation_id: CONVERSATION_ID,
    created_at: "2026-12-12T10:00:00Z",
    ...fields,
  };
}

export function memoryList(customerId: number, memories: Memory[]): MemoryList {
  return { customer_id: customerId, memories };
}

export function turnMemory(id: number, text: string): TurnMemory {
  return { id, type: "preference", text, created_at: "2026-12-12T10:00:00Z" };
}

export function endResult(memories: Memory[]): EndResult {
  return {
    conversation_id: CONVERSATION_ID,
    ended_at: new Date(NOW).toISOString(),
    reason: "requested",
    already_ended: false,
    extraction: "ok",
    memories,
  };
}

export const HANDOFF: HandoffSummary = {
  source: "model",
  trigger: "model_requested",
  customer_goal: "Get a full refund for the broken headphones",
  order_id: 1002,
  checked: [{ what: "Order 1002 delivery", found: "Delivered four days ago, nothing refunded yet" }],
  tried: [
    {
      action: "Refund $249.99 on order 1002",
      result: "Not issued by the agent",
      decision: "MustEscalate",
      decision_reason: "Above the agent's per-order refund limit",
    },
  ],
  stop_reason: "The refund needs a person's approval",
  next_step: "Approve or decline the $249.99 refund",
};

export function ticketSummary(id: number, fields: Partial<TicketSummary> = {}): TicketSummary {
  return {
    id,
    customer_id: CUSTOMER_ID,
    order_id: 1002,
    status: "open",
    reason: `Ticket reason ${id}`,
    created_at: isoAgo(3 * HOUR),
    updated_at: isoAgo(3 * HOUR),
    closed_at: null,
    ...fields,
  };
}

export function ticket(id: number, fields: Partial<Ticket> = {}): Ticket {
  return {
    ...ticketSummary(id),
    summary: "Customer wants a refund above the agent's limit.",
    transcript: [
      { kind: "user", created_at: isoAgo(3 * HOUR), text: "Snapshot: please refund order 1002" },
      { kind: "assistant", created_at: isoAgo(3 * HOUR), text: "Snapshot: passing you to a colleague" },
    ],
    replies: [],
    handoff: HANDOFF,
    notes: [],
    ...fields,
  };
}

export const REFUSAL_COUNTS_NOTE =
  "Refused requests are counted in memory and start again from zero when the agent restarts.";

/** One window of GET /admin/usage with every figure at zero; `fields` overrides. */
export function usageWindow(fields: Partial<UsageWindow> = {}): UsageWindow {
  return {
    since: "2026-12-23T00:00:00Z",
    conversations_started: 0,
    messages: 0,
    model_calls: 0,
    model_errors: 0,
    cost_usd: 0,
    refused_rate_limit: 0,
    refused_spending_limit: 0,
    tickets_opened: 0,
    ...fields,
  };
}

/** A GET /admin/usage body: a quiet day, no daily cost limit, counters since 08:00 UTC. */
export function usageSummary(fields: Partial<UsageSummary> = {}): UsageSummary {
  return {
    generated_at: "2026-12-23T15:04:05Z",
    today: usageWindow(),
    last_7_days: usageWindow({ since: "2026-12-17T00:00:00Z" }),
    daily_limit: null,
    refusal_counts_since: "2026-12-23T08:00:00Z",
    refusal_counts_note: REFUSAL_COUNTS_NOTE,
    ...fields,
  };
}

function authRoutes(api: FakeApi, role: SessionRole, prefix: string): void {
  api
    .on("POST", "agent", `${prefix}/login`, (call) => {
      const body = call.body as { email?: unknown; password?: unknown } | null;
      const account = api.accounts.find(
        (candidate) =>
          candidate.role === role && candidate.email === body?.email && candidate.password === body.password,
      );
      if (account === undefined) {
        return errorResponse(401, INVALID_CREDENTIALS.code, INVALID_CREDENTIALS.message);
      }
      api.signInAs(account);
      return jsonResponse({ id: account.id, name: account.name, role });
    })
    .on("POST", "agent", `${prefix}/logout`, () => {
      api.session[role] = null;
      return noContent();
    });
}

interface FakeApiOptions {
  /** Who is signed in when the app loads. Both, by default, so a test of a view starts
   * inside it; the sign-in tests start with nobody. */
  signedIn?: { customer?: FakeAccount | null; staff?: FakeAccount | null };
}

/** A FakeApi with both services healthy, two customers and a staff member who can sign
 * in, customer 1's orders, no tickets, a quiet usage summary, no memories, and conversation 42 (customer 1) / 43
 * (customer 2) ready to start for whoever is signed in. */
export function createFakeApi(options: FakeApiOptions = {}): FakeApi {
  const api = new FakeApi();
  api.accounts.push(CUSTOMER_ACCOUNT, OTHER_CUSTOMER_ACCOUNT, STAFF_ACCOUNT);
  const customer = options.signedIn?.customer === undefined ? CUSTOMER_ACCOUNT : options.signedIn.customer;
  const staff = options.signedIn?.staff === undefined ? STAFF_ACCOUNT : options.signedIn.staff;
  if (customer !== null) {
    api.signInAs(customer);
  }
  if (staff !== null) {
    api.signInAs(staff);
  }
  authRoutes(api, "customer", "/auth");
  authRoutes(api, "staff", "/auth/staff");
  api
    .on("GET", "agent", "/auth/me", () => jsonResponse({ customer: api.session.customer, staff: api.session.staff }))
    .json("GET", "agent", "/health", { status: "ok" })
    .json("GET", "store", "/health", { status: "ok" })
    .json("GET", "agent", `/customers/${CUSTOMER_ID}/orders`, ORDERS)
    .json("GET", "agent", `/customers/${OTHER_CUSTOMER_ID}/orders`, [])
    .json("GET", "agent", "/console/tickets", [])
    .json("GET", "agent", "/admin/usage", usageSummary())
    .json("GET", "agent", `/customers/${CUSTOMER_ID}/memories`, memoryList(CUSTOMER_ID, []))
    .json("GET", "agent", `/customers/${OTHER_CUSTOMER_ID}/memories`, memoryList(OTHER_CUSTOMER_ID, []))
    .on("POST", "agent", "/conversations", (call) => {
      // The customer comes from the session; the real API refuses one in the body.
      if (call.body !== null && typeof call.body === "object" && "customer_id" in call.body) {
        return errorResponse(422, "invalid_request", "customer_id is not accepted.");
      }
      const customerId = api.session.customer?.id ?? CUSTOMER_ID;
      const id = customerId === OTHER_CUSTOMER_ID ? OTHER_CONVERSATION_ID : CONVERSATION_ID;
      return jsonResponse(conversation(id, customerId), 201);
    })
    .json("GET", "agent", `/conversations/${CONVERSATION_ID}`, transcript([]))
    .json(
      "GET",
      "agent",
      `/conversations/${OTHER_CONVERSATION_ID}`,
      transcript([], { id: OTHER_CONVERSATION_ID, customer_id: OTHER_CUSTOMER_ID }),
    )
    .json("POST", "agent", `/conversations/${CONVERSATION_ID}/end`, endResult([]));
  return api.install();
}

// ---------------------------------------------------------------------------------------
// Driving the app

export type AppRender = RenderResult & { user: UserEvent };

/** Renders the whole app on `hash`. Call vi.useFakeTimers first if the test needs them. */
export function renderApp(hash = "#/chat"): AppRender {
  window.location.hash = hash;
  const user = vi.isFakeTimers()
    ? userEvent.setup({ advanceTimers: (ms) => vi.advanceTimersByTime(ms) })
    : userEvent.setup();
  return { user, ...render(createElement(App)) };
}

export function mainRegion(): HTMLElement {
  return screen.getByRole("main");
}

/** Waits for an element with role="alert" inside `scope` whose text matches `text`. */
export async function findAlert(scope?: HTMLElement, text?: RegExp): Promise<HTMLElement> {
  return waitFor(() => {
    const root = scope ?? document.body;
    const alerts = within(root)
      .queryAllByRole("alert")
      .filter((el) => text === undefined || text.test(el.textContent));
    if (alerts.length === 0) {
      throw new Error(`no role="alert" element${text === undefined ? "" : ` matching ${String(text)}`}`);
    }
    const first = alerts[0];
    if (first === undefined) {
      throw new Error("unreachable");
    }
    expect(first.textContent.trim()).not.toBe("");
    return first;
  });
}

/** Waits for an element with role="status" whose text matches `text`. */
export async function findStatus(text: RegExp): Promise<HTMLElement> {
  return waitFor(() => {
    const found = screen.queryAllByRole("status").find((el) => text.test(el.textContent));
    if (found === undefined) {
      throw new Error(`no role="status" element matching ${String(text)}`);
    }
    return found;
  });
}

export function queryStatus(text: RegExp): HTMLElement | undefined {
  return screen.queryAllByRole("status").find((el) => text.test(el.textContent));
}

export function composer(): HTMLTextAreaElement {
  return screen.getByRole<HTMLTextAreaElement>("textbox", { name: /message/i });
}

/** Presses "New conversation" and waits until the composer can be typed in. */
export async function startConversation(user: UserEvent): Promise<HTMLTextAreaElement> {
  await user.click(await screen.findByRole("button", { name: /new conversation/i }));
  const box = await screen.findByRole<HTMLTextAreaElement>("textbox", { name: /message/i });
  await waitFor(() => expect(box.disabled).toBe(false));
  return box;
}

/** The visible headings of the two sign-in pages. */
export const SIGN_IN_HEADING = {
  customer: "Help with your orders, any time",
  staff: "Answer what Harbor hands over",
} as const;

/** The summary of the disclosure that holds the email-and-password form. */
export const EMAIL_FORM_SUMMARY = "Sign in with email and password";

/** The <details> that holds the email-and-password form. */
export async function findEmailFormDisclosure(): Promise<HTMLDetailsElement> {
  const email = await screen.findByLabelText<HTMLInputElement>(/^email/i);
  const details = email.closest("details");
  if (details === null) {
    throw new Error("the email field is not inside a <details> disclosure");
  }
  return details;
}

/** Opens the email-and-password disclosure, as a person would, if it is closed. */
export async function openEmailForm(user: UserEvent): Promise<HTMLDetailsElement> {
  const details = await findEmailFormDisclosure();
  if (!details.open) {
    const summary = details.querySelector("summary");
    if (summary === null || summary.parentElement !== details) {
      throw new Error("the email form's disclosure has no summary");
    }
    await user.click(summary);
  }
  await waitFor(() => expect(details.open).toBe(true));
  return details;
}

/** Opens the email-and-password form, fills it in and submits it. */
export async function signIn(user: UserEvent, account: Pick<FakeAccount, "email" | "password">): Promise<void> {
  await openEmailForm(user);
  const email = await screen.findByLabelText<HTMLInputElement>(/^email/i);
  const password = screen.getByLabelText<HTMLInputElement>(/^password/i);
  await user.clear(email);
  await user.type(email, account.email);
  await user.clear(password);
  await user.type(password, account.password);
  await user.click(screen.getByRole("button", { name: /^sign in$/i }));
}

/** Presses Sign out in the top bar and waits for the sign-in page. */
export async function signOut(user: UserEvent): Promise<void> {
  await user.click(within(screen.getByRole("banner")).getByRole("button", { name: /sign out/i }));
  await screen.findByLabelText(/^email/i);
}

/** Changes the signed-in customer the only way the app allows: sign out, then sign in as
 * the other customer. Waits until the view behind the sign-in page is back. */
export async function switchCustomer(user: UserEvent, account: FakeAccount): Promise<void> {
  await signOut(user);
  await signIn(user, account);
  await waitFor(() => expect(screen.queryByLabelText(/^email/i)).toBeNull());
  await waitFor(() => expect(within(screen.getByRole("banner")).getByText(account.name)).toBeTruthy());
}

/** Presses one of the top bar's view tabs. */
export async function selectView(user: UserEvent, name: "Chat" | "Console" | "Memory"): Promise<void> {
  await user.click(within(screen.getByRole("navigation", { name: /views/i })).getByRole("button", { name }));
  await screen.findByRole("heading", { level: 1, name });
}

/** Types `text` into the composer and presses Send. */
export async function sendMessage(user: UserEvent, text: string): Promise<void> {
  const box = composer();
  await user.click(box);
  await user.paste(text);
  await user.click(screen.getByRole("button", { name: /^send$/i }));
}

/** The heading, and so the accessible name, of the side panel showing a reply's steps. */
export const STEPS_HEADING = "What Harbor did";

/** The open side panel named `name`, or null. Role queries skip the closed panel, which
 * stays in the document with aria-hidden so it can slide out. */
export function openRegion(name: string): HTMLElement | null {
  return screen.queryByRole("region", { name });
}

/** The side panel showing a reply's steps, when it is open. */
export function stepsPanel(): HTMLElement | null {
  return openRegion(STEPS_HEADING);
}

/** Every "What Harbor did" pill in the thread: the buttons in the main region that report
 * aria-expanded, outside the side panel itself. */
export function pills(): HTMLElement[] {
  const main = screen.queryByRole("main");
  if (main === null) {
    return [];
  }
  return within(main)
    .queryAllByRole("button")
    .filter((button) => button.hasAttribute("aria-expanded") && button.closest(`#${SIDE_PANEL_ID}`) === null);
}

/** The pill in the thread row (<li>) that shows `text`. */
export function pillFor(text: string): HTMLElement {
  const row = screen.getByText(text).closest("li");
  if (row === null) {
    throw new Error(`no thread row shows ${text}`);
  }
  const pill = within(row)
    .queryAllByRole("button")
    .find((button) => button.hasAttribute("aria-expanded"));
  if (pill === undefined) {
    throw new Error(`the row showing ${text} has no steps pill`);
  }
  return pill;
}

/** Presses the pill under the reply that shows `replyText` and waits for its steps panel. */
export async function openSteps(user: UserEvent, replyText: string): Promise<HTMLElement> {
  const pill = await waitFor(() => pillFor(replyText));
  if (pill.getAttribute("aria-expanded") !== "true") {
    await user.click(pill);
  }
  return waitFor(() => {
    const panel = stepsPanel();
    if (panel === null) {
      throw new Error("the steps panel did not open");
    }
    expect(pill.getAttribute("aria-expanded")).toBe("true");
    return panel;
  });
}

/** Presses "Orders" or "Usage" in the top bar and waits for its side panel. */
export async function openPanel(user: UserEvent, name: "Orders" | "Usage"): Promise<HTMLElement> {
  const button = await within(screen.getByRole("banner")).findByRole("button", { name });
  if (button.getAttribute("aria-expanded") !== "true") {
    await user.click(button);
  }
  return screen.findByRole("region", { name });
}

/**
 * Waits for a reply's steps panel whose text includes every one of `parts`. The steps live
 * in the side panel, opened from the pill under each reply, so this presses the pills in
 * turn (one per check, as the thread settles) until the panel shows a turn with every
 * part, and returns that panel. The panel holds each step's title, tool name and the
 * arguments and result in a native "Details" disclosure.
 */
export async function findTrace(...parts: string[]): Promise<HTMLElement> {
  return waitFor(() => {
    const shown = stepsPanel();
    if (shown !== null && parts.every((part) => shown.textContent.includes(part))) {
      return shown;
    }
    const all = pills();
    const open = all.findIndex((pill) => pill.getAttribute("aria-expanded") === "true");
    const next = all[(open + 1) % Math.max(all.length, 1)];
    if (next !== undefined && next !== all[open]) {
      next.click();
    }
    throw new Error(`no steps panel containing ${parts.join(", ")}`);
  });
}

export function escapeRegExp(text: string): RegExp {
  return new RegExp(text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
}

/** Elements whose own text contains `text`, wherever it sits inside a longer line. */
export function allContaining(text: string, scope: HTMLElement = document.body): HTMLElement[] {
  return within(scope).queryAllByText(escapeRegExp(text));
}

/** True when `a` comes before `b` in document order. */
export function isBefore(a: Node, b: Node): boolean {
  return (a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0;
}

/** The nearest ancestor of `el` whose text also includes `label`: the message bubble that
 * carries both the text and its sender label. */
export function bubbleWithLabel(el: HTMLElement, label: string): HTMLElement {
  let node: HTMLElement | null = el;
  while (node !== null && !node.textContent.includes(label)) {
    node = node.parentElement;
  }
  if (node === null) {
    throw new Error(`no ancestor carries the label ${label}`);
  }
  return node;
}

/** Presses Tab until `predicate` holds for the focused element (checked before each press). */
export async function tabUntil(
  user: UserEvent,
  predicate: (el: Element) => boolean,
  description: string,
  maxPresses = 60,
): Promise<HTMLElement> {
  for (let press = 0; press <= maxPresses; press += 1) {
    const active = document.activeElement;
    if (active instanceof HTMLElement && active !== document.body && predicate(active)) {
      return active;
    }
    await user.tab();
  }
  throw new Error(`Tab never reached ${description}`);
}

/** Every input, select and textarea in the document has an accessible name. */
export function expectEveryControlLabelled(): void {
  const controls = Array.from(document.querySelectorAll<HTMLElement>("input, select, textarea"));
  for (const control of controls) {
    if (control instanceof HTMLInputElement && control.type === "hidden") {
      continue;
    }
    const labels = (control as HTMLInputElement).labels;
    const labelled =
      (labels !== null && Array.from(labels).some((label) => label.textContent.trim() !== "")) ||
      (control.getAttribute("aria-label") ?? "").trim() !== "" ||
      (control.getAttribute("aria-labelledby") ?? "")
        .split(/\s+/)
        .filter((id) => id !== "")
        .some((id) => (document.getElementById(id)?.textContent ?? "").trim() !== "");
    const name = `${control.tagName.toLowerCase()}${control.id === "" ? "" : `#${control.id}`}`;
    expect(labelled, `${name} has no accessible name`).toBe(true);
  }
}
