// The one typed client for both services. Every request the UI makes goes through here,
// so errors always arrive as ApiError and no view parses a response itself.
//
// Everything a customer or staff member does goes to the agent API, which knows who is
// signed in from a session cookie. The store is called for its health check alone: its
// data routes answer only the agent's service token.

import { createSseParser } from "./sse.ts";
import type {
  Account,
  Conversation,
  EndResult,
  ErrorBody,
  Me,
  MemoriesData,
  MemoriesDeleted,
  MemoryList,
  OrderSummary,
  ReplyData,
  SessionRole,
  Ticket,
  TicketSummary,
  ToolCallData,
  ToolResultData,
  Transcript,
  UsageSummary,
} from "./types.ts";

export type Service = "agent" | "store";

const DEFAULT_BASE_URLS: Record<Service, string> = {
  agent: "http://localhost:8001",
  store: "http://localhost:8000",
};

const SERVICE_LABELS: Record<Service, string> = {
  agent: "Agent API",
  store: "Store API",
};

export class ApiError extends Error {
  readonly service: Service;
  /** The HTTP status, or null when no response arrived at all. */
  readonly status: number | null;
  /** The body's `code`, or one of: unreachable, http_error, invalid_response,
   * stream_incomplete. */
  readonly code: string;

  constructor(service: Service, status: number | null, code: string, message: string) {
    super(message);
    this.name = "ApiError";
    this.service = service;
    this.status = status;
    this.code = code;
  }
}

export type TurnStreamEvent =
  | { event: "tool_call"; data: ToolCallData }
  | { event: "tool_result"; data: ToolResultData }
  | { event: "memories"; data: MemoriesData }
  | { event: "reply"; data: ReplyData }
  | { event: "error"; data: ErrorBody };

export interface AgentApi {
  health(): Promise<void>;
  /** Who is signed in. Never reports a sign-out: it is how the app finds out at load. */
  me(): Promise<Me>;
  /** Rejects with ApiError 401 invalid_credentials for a wrong email or password. */
  signIn(email: string, password: string): Promise<Account>;
  signOut(): Promise<void>;
  staffSignIn(email: string, password: string): Promise<Account>;
  staffSignOut(): Promise<void>;
  /** For the signed-in customer: the agent takes the customer from the session. */
  startConversation(): Promise<Conversation>;
  /** Streams one turn. Resolves after a `reply` or `error` event and the end of the stream;
   * rejects with ApiError code "stream_incomplete" if the stream ends without either. */
  streamMessage(
    conversationId: number,
    content: string,
    onEvent: (event: TurnStreamEvent) => void,
    signal?: AbortSignal,
  ): Promise<void>;
  /** Can take a while: memory extraction runs before it answers. No client timeout. */
  endConversation(conversationId: number): Promise<EndResult>;
  getTranscript(conversationId: number): Promise<Transcript>;
  listMemories(customerId: number): Promise<MemoryList>;
  deleteMemory(customerId: number, memoryId: number): Promise<void>;
  deleteAllMemories(customerId: number): Promise<MemoriesDeleted>;
  /** The signed-in customer's orders; another customer's id answers 404. */
  listOrders(customerId: number): Promise<OrderSummary[]>;
  /** Console routes: they need a staff session. */
  listTickets(): Promise<TicketSummary[]>;
  getTicket(ticketId: number): Promise<Ticket>;
  replyToTicket(ticketId: number, body: string): Promise<Ticket>;
  closeTicket(ticketId: number): Promise<Ticket>;
  /** Staff route: today's and the last 7 days' usage figures. */
  getUsage(): Promise<UsageSummary>;
}

export interface StoreApi {
  health(): Promise<void>;
}

// ---------------------------------------------------------------------------------------
// Sessions ending on the server

type SignedOutHandler = (role: SessionRole) => void;

const signedOutHandlers = new Set<SignedOutHandler>();

/** Calls `handler` whenever the agent refuses a request because its session cookie has
 * expired or was refused (401 not_signed_in), with the role whose session ended. Returns a
 * function that stops it. */
export function onSignedOut(handler: SignedOutHandler): () => void {
  signedOutHandlers.add(handler);
  return () => {
    signedOutHandlers.delete(handler);
  };
}

/** Console and admin routes need the staff cookie; every other guarded route the
 * customer's. A 401 from a staff route signs out only the staff member. */
export function sessionRoleFor(path: string): SessionRole {
  return path.startsWith("/console/") || path.startsWith("/admin/") ? "staff" : "customer";
}

function reportSignedOut(service: Service, path: string, error: ApiError): void {
  // Sign-in routes report their own failures to the form that called them.
  if (service !== "agent" || error.status !== 401 || error.code !== "not_signed_in" || path.startsWith("/auth/")) {
    return;
  }
  const role = sessionRoleFor(path);
  for (const handler of [...signedOutHandlers]) {
    handler(role);
  }
}

function baseUrl(service: Service): string {
  const configured =
    service === "agent" ? import.meta.env.VITE_AGENT_API_URL : import.meta.env.VITE_STORE_API_URL;
  const url = configured !== undefined && configured.trim() !== "" ? configured.trim() : DEFAULT_BASE_URLS[service];
  return url.replace(/\/+$/, "");
}

/** True for the rejection of a request or stream the caller cancelled. */
export function isAbortError(error: unknown): boolean {
  return error instanceof Error && error.name === "AbortError";
}

/** A sentence for the user. Server messages are safe to show: they never echo input. */
export function errorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    return error.message;
  }
  return "Something went wrong. Please try again.";
}

function pathId(value: number): string {
  // Ids come from the UI's own state, but a NaN or a fraction would build a wrong URL.
  if (!Number.isSafeInteger(value) || value < 1) {
    throw new RangeError("ids must be positive integers");
  }
  return String(value);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isErrorBody(value: unknown): value is ErrorBody {
  return isRecord(value) && typeof value.code === "string" && typeof value.message === "string";
}

interface RequestOptions {
  method?: "GET" | "POST" | "DELETE";
  body?: unknown;
  accept?: string;
  signal?: AbortSignal | undefined;
}

/** Sends the request and returns a 2xx response. Everything else becomes an ApiError,
 * except a cancellation, which is passed through for the caller to ignore. */
async function send(service: Service, path: string, options: RequestOptions = {}): Promise<Response> {
  const headers: Record<string, string> = { Accept: options.accept ?? "application/json" };
  const init: RequestInit = {
    method: options.method ?? "GET",
    headers,
    // The agent's session cookies (HttpOnly, so script never reads them) go with every
    // agent request, and nothing goes to the store, which has no browser sessions.
    credentials: service === "agent" ? "include" : "omit",
    cache: "no-store",
  };
  if (options.body !== undefined) {
    headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(options.body);
  }
  if (options.signal !== undefined) {
    init.signal = options.signal;
  }

  let response: Response;
  try {
    response = await fetch(`${baseUrl(service)}${path}`, init);
  } catch (error: unknown) {
    if (isAbortError(error) || options.signal?.aborted === true) {
      throw error;
    }
    throw new ApiError(
      service,
      null,
      "unreachable",
      // A request the browser blocks for CORS fails the same way, so the hint names the
      // origin both APIs allow by default (WEB_ORIGIN).
      `The ${SERVICE_LABELS[service]} could not be reached. Check that it is running. If it keeps failing, open the app at http://localhost:5173.`,
    );
  }
  if (!response.ok) {
    const error = await errorFrom(service, response);
    reportSignedOut(service, path, error);
    throw error;
  }
  return response;
}

async function errorFrom(service: Service, response: Response): Promise<ApiError> {
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    // Not JSON (a proxy's error page, say): fall through to the generic message.
  }
  if (isErrorBody(body)) {
    return new ApiError(service, response.status, body.code, body.message);
  }
  return new ApiError(
    service,
    response.status,
    "http_error",
    `The ${SERVICE_LABELS[service]} returned an error (HTTP ${response.status}).`,
  );
}

async function json<T>(service: Service, response: Response): Promise<T> {
  try {
    return (await response.json()) as T;
  } catch {
    throw new ApiError(
      service,
      response.status,
      "invalid_response",
      `The ${SERVICE_LABELS[service]} sent a response that could not be read.`,
    );
  }
}

function isAccount(value: unknown): value is Account {
  return isRecord(value) && Number.isSafeInteger(value.id) && typeof value.name === "string";
}

function unreadable(status: number): ApiError {
  return new ApiError("agent", status, "invalid_response", "The Agent API sent a response that could not be read.");
}

/** The account a sign-in returned. Its id builds URLs later, so the shape is checked. */
async function account(response: Response): Promise<Account> {
  const body = await json<unknown>("agent", response);
  if (!isAccount(body)) {
    throw unreadable(response.status);
  }
  return { id: body.id, name: body.name };
}

async function getJson<T>(service: Service, path: string): Promise<T> {
  return json<T>(service, await send(service, path));
}

async function postJson<T>(service: Service, path: string, body?: unknown): Promise<T> {
  return json<T>(service, await send(service, path, { method: "POST", body }));
}

/** Turns one SSE message into a typed event, or null for unknown events and data that
 * is not the expected JSON (skipped rather than shown half-formed). */
export function toTurnStreamEvent(event: string, data: string): TurnStreamEvent | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(data);
  } catch {
    return null;
  }
  if (!isRecord(parsed)) {
    return null;
  }
  switch (event) {
    case "tool_call":
      return typeof parsed.call_id === "string" && typeof parsed.name === "string"
        ? { event, data: parsed as unknown as ToolCallData }
        : null;
    case "tool_result":
      return typeof parsed.call_id === "string" && typeof parsed.ok === "boolean"
        ? { event, data: parsed as unknown as ToolResultData }
        : null;
    case "memories":
      return Array.isArray(parsed.memories) ? { event, data: parsed as unknown as MemoriesData } : null;
    case "reply":
      return typeof parsed.text === "string" ? { event, data: parsed as unknown as ReplyData } : null;
    case "error":
      return isErrorBody(parsed) ? { event, data: parsed } : null;
    default:
      return null;
  }
}

async function streamMessage(
  conversationId: number,
  content: string,
  onEvent: (event: TurnStreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await send("agent", `/conversations/${pathId(conversationId)}/messages`, {
    method: "POST",
    body: { content },
    accept: "text/event-stream",
    signal,
  });
  const incomplete = (message: string): ApiError =>
    new ApiError("agent", response.status, "stream_incomplete", message);
  if (response.body === null) {
    throw incomplete("The agent sent no reply. Please try again.");
  }

  let finished = false;
  const parse = createSseParser((event, data) => {
    const typed = toTurnStreamEvent(event, data);
    if (typed === null) {
      return;
    }
    if (typed.event === "reply" || typed.event === "error") {
      finished = true;
    }
    onEvent(typed);
  });
  // stream: true keeps a multi-byte character split across two chunks intact.
  const decoder = new TextDecoder();
  const reader = response.body.getReader();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      parse(decoder.decode(value, { stream: true }));
    }
    parse(decoder.decode());
  } catch (error: unknown) {
    if (isAbortError(error) || signal?.aborted === true) {
      throw error;
    }
    throw incomplete("The connection to the agent dropped before the reply finished.");
  } finally {
    reader.releaseLock();
  }
  if (!finished) {
    throw incomplete("The reply stopped before it finished. Please try again.");
  }
}

async function signInAt(path: string, email: string, password: string): Promise<Account> {
  return account(await send("agent", path, { method: "POST", body: { email, password } }));
}

export const agentApi: AgentApi = {
  async health() {
    await send("agent", "/health");
  },
  async me() {
    let body: unknown;
    try {
      body = await getJson<unknown>("agent", "/auth/me");
    } catch (error: unknown) {
      // A cookie the agent refuses outright means nobody is signed in, not a failure.
      if (error instanceof ApiError && error.status === 401) {
        return { customer: null, staff: null };
      }
      throw error;
    }
    if (!isRecord(body)) {
      throw unreadable(200);
    }
    return {
      customer: isAccount(body.customer) ? { id: body.customer.id, name: body.customer.name } : null,
      staff: isAccount(body.staff) ? { id: body.staff.id, name: body.staff.name } : null,
    };
  },
  async signIn(email, password) {
    return signInAt("/auth/login", email, password);
  },
  async signOut() {
    await send("agent", "/auth/logout", { method: "POST" });
  },
  async staffSignIn(email, password) {
    return signInAt("/auth/staff/login", email, password);
  },
  async staffSignOut() {
    await send("agent", "/auth/staff/logout", { method: "POST" });
  },
  async startConversation() {
    // An empty body: the agent refuses a customer_id, it takes the customer from the session.
    return await postJson<Conversation>("agent", "/conversations", {});
  },
  streamMessage,
  async endConversation(conversationId) {
    return await postJson<EndResult>("agent", `/conversations/${pathId(conversationId)}/end`);
  },
  async getTranscript(conversationId) {
    return await getJson<Transcript>("agent", `/conversations/${pathId(conversationId)}`);
  },
  async listMemories(customerId) {
    return await getJson<MemoryList>("agent", `/customers/${pathId(customerId)}/memories`);
  },
  async deleteMemory(customerId, memoryId) {
    await send("agent", `/customers/${pathId(customerId)}/memories/${pathId(memoryId)}`, {
      method: "DELETE",
    });
  },
  async deleteAllMemories(customerId) {
    const response = await send("agent", `/customers/${pathId(customerId)}/memories`, {
      method: "DELETE",
    });
    return json<MemoriesDeleted>("agent", response);
  },
  async listOrders(customerId) {
    return await getJson<OrderSummary[]>("agent", `/customers/${pathId(customerId)}/orders`);
  },
  async listTickets() {
    return await getJson<TicketSummary[]>("agent", "/console/tickets");
  },
  async getTicket(ticketId) {
    return await getJson<Ticket>("agent", `/console/tickets/${pathId(ticketId)}`);
  },
  async replyToTicket(ticketId, body) {
    return await postJson<Ticket>("agent", `/console/tickets/${pathId(ticketId)}/replies`, { body });
  },
  async closeTicket(ticketId) {
    return await postJson<Ticket>("agent", `/console/tickets/${pathId(ticketId)}/close`);
  },
  async getUsage() {
    return await getJson<UsageSummary>("agent", "/admin/usage");
  },
};

export const storeApi: StoreApi = {
  async health() {
    await send("store", "/health");
  },
};
