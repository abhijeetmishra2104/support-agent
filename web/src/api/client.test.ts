import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  BASE_URLS,
  CUSTOMER_ACCOUNT,
  FakeApi,
  NOT_SIGNED_IN,
  STAFF_ACCOUNT,
  controlledStream,
  createFakeApi,
  errorResponse,
  jsonResponse,
  noContent,
  sseEvent,
  sseResponse,
  usageSummary,
  usageWindow,
} from "../test/fixtures.ts";
import {
  ApiError,
  agentApi,
  errorMessage,
  isAbortError,
  onSignedOut,
  sessionRoleFor,
  storeApi,
  type TurnStreamEvent,
} from "./client.ts";
import type { SessionRole } from "./types.ts";

const MESSAGES_PATH = "/conversations/42/messages";
const REPLY_TEXT = "Your refund of €20 is on its way — merci, café ☕";

const TURN_BODY =
  ": ping\n\n" +
  sseEvent("tool_call", { call_id: "c1", name: "get_order", arguments: '{"order_id":1002}' }) +
  sseEvent("tool_result", { call_id: "c1", name: "get_order", ok: true, error: null }) +
  sseEvent("memories", {
    source: "context",
    memories: [{ id: 3, type: "preference", text: "Prefers email", created_at: "2026-12-12T10:00:00Z" }],
  }) +
  sseEvent("reply", { text: REPLY_TEXT, outcome: "answered" });

const TURN_EVENTS: TurnStreamEvent[] = [
  { event: "tool_call", data: { call_id: "c1", name: "get_order", arguments: '{"order_id":1002}' } },
  { event: "tool_result", data: { call_id: "c1", name: "get_order", ok: true, error: null } },
  {
    event: "memories",
    data: {
      source: "context",
      memories: [{ id: 3, type: "preference", text: "Prefers email", created_at: "2026-12-12T10:00:00Z" }],
    },
  },
  { event: "reply", data: { text: REPLY_TEXT, outcome: "answered" } },
];

async function stream(api: FakeApi, body: () => Response): Promise<TurnStreamEvent[]> {
  api.on("POST", "agent", MESSAGES_PATH, body);
  const events: TurnStreamEvent[] = [];
  await agentApi.streamMessage(42, "Where is order 1002?", (event) => events.push(event));
  return events;
}

async function rejection(promise: Promise<unknown>): Promise<unknown> {
  try {
    await promise;
  } catch (error: unknown) {
    return error;
  }
  throw new Error("expected the promise to reject");
}

let api: FakeApi;

beforeEach(() => {
  api = createFakeApi();
});

describe("agentApi.streamMessage", () => {
  it("posts the content as JSON and asks for an event stream", async () => {
    await stream(api, () => sseResponse(TURN_BODY));
    const [call] = api.callsTo("POST", "agent", MESSAGES_PATH);
    expect(call?.url).toBe(`${BASE_URLS.agent}${MESSAGES_PATH}`);
    expect(call?.body).toEqual({ content: "Where is order 1002?" });
    expect(call?.headers.accept).toBe("text/event-stream");
    expect(call?.headers["content-type"]).toBe("application/json");
    expect(call?.init.credentials).toBe("include");
  });

  it("delivers every event in order and skips ping comments", async () => {
    expect(await stream(api, () => sseResponse(TURN_BODY))).toEqual(TURN_EVENTS);
  });

  it("delivers the same events when the bytes are split mid-line and mid-character", async () => {
    const total = new TextEncoder().encode(TURN_BODY).length;
    for (let size = 1; size <= total; size += 7) {
      const events = await stream(api, () => sseResponse(TURN_BODY, size));
      expect(events, `chunk size ${size}`).toEqual(TURN_EVENTS);
    }
  });

  it("keeps a multi-byte character that a chunk boundary cuts in two", async () => {
    const body = sseEvent("reply", { text: "€", outcome: "answered" });
    const bytes = new TextEncoder().encode(body);
    const euro = bytes.indexOf(0xe2);
    expect(euro).toBeGreaterThan(0);
    // Cut between the first and second byte of the three-byte euro sign.
    const chunks = [bytes.slice(0, euro + 1), bytes.slice(euro + 1)];
    const events = await stream(
      api,
      () =>
        new Response(
          new ReadableStream<Uint8Array>({
            start(controller) {
              chunks.forEach((chunk) => controller.enqueue(chunk));
              controller.close();
            },
          }),
          { headers: { "Content-Type": "text/event-stream" } },
        ),
    );
    expect(events).toEqual([{ event: "reply", data: { text: "€", outcome: "answered" } }]);
  });

  it("ignores unknown events and data that is not JSON", async () => {
    const body =
      sseEvent("surprise", { anything: true }) +
      "event: tool_call\ndata: not json\n\n" +
      sseEvent("reply", { text: "ok", outcome: "answered" });
    expect(await stream(api, () => sseResponse(body))).toEqual([
      { event: "reply", data: { text: "ok", outcome: "answered" } },
    ]);
  });

  it("resolves after an error event and delivers it", async () => {
    const body =
      sseEvent("tool_call", { call_id: "c1", name: "get_order", arguments: "{}" }) +
      sseEvent("error", { code: "turn_failed", message: "The agent could not answer." });
    const events = await stream(api, () => sseResponse(body));
    expect(events.map((event) => event.event)).toEqual(["tool_call", "error"]);
    expect(events[1]).toEqual({ event: "error", data: { code: "turn_failed", message: "The agent could not answer." } });
  });

  it("rejects with stream_incomplete when the stream ends without a reply or error", async () => {
    api.on("POST", "agent", MESSAGES_PATH, () =>
      sseResponse(sseEvent("tool_call", { call_id: "c1", name: "get_order", arguments: "{}" })),
    );
    const events: TurnStreamEvent[] = [];
    const error = await rejection(agentApi.streamMessage(42, "hi", (event) => events.push(event)));
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).code).toBe("stream_incomplete");
    expect((error as ApiError).service).toBe("agent");
    expect(events.map((event) => event.event)).toEqual(["tool_call"]);
  });

  it("rejects with stream_incomplete when the connection drops mid-stream", async () => {
    const controlled = controlledStream();
    api.on("POST", "agent", MESSAGES_PATH, controlled.handler);
    controlled.push(sseEvent("tool_call", { call_id: "c1", name: "get_order", arguments: "{}" }));
    const pending = rejection(agentApi.streamMessage(42, "hi", () => undefined));
    controlled.fail();
    const error = await pending;
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).code).toBe("stream_incomplete");
  });

  it("rejects with unreachable when the agent API cannot be reached", async () => {
    api.down.agent = true;
    const error = await rejection(agentApi.streamMessage(42, "hi", () => undefined));
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).code).toBe("unreachable");
    expect((error as ApiError).status).toBeNull();
    expect((error as ApiError).service).toBe("agent");
    expect(errorMessage(error)).toMatch(/Agent API/);
  });

  it("rejects with the server's code and message on 409 conversation_ended", async () => {
    api.on("POST", "agent", MESSAGES_PATH, () =>
      errorResponse(409, "conversation_ended", "This conversation has ended."),
    );
    const error = await rejection(agentApi.streamMessage(42, "hi", () => undefined));
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(409);
    expect((error as ApiError).code).toBe("conversation_ended");
    expect(errorMessage(error)).toBe("This conversation has ended.");
  });

  it("passes a cancellation through as an abort, not an ApiError", async () => {
    const controlled = controlledStream();
    api.on("POST", "agent", MESSAGES_PATH, controlled.handler);
    const controller = new AbortController();
    const pending = rejection(agentApi.streamMessage(42, "hi", () => undefined, controller.signal));
    controlled.push(sseEvent("tool_call", { call_id: "c1", name: "get_order", arguments: "{}" }));
    controller.abort();
    const error = await pending;
    expect(isAbortError(error)).toBe(true);
    expect(error).not.toBeInstanceOf(ApiError);
  });
});

describe("error handling", () => {
  it("turns an error body into an ApiError with its code and message", async () => {
    api.error("GET", "agent", "/customers/1/memories", 503, "memory_unavailable", "Memories are unavailable.");
    const error = await rejection(agentApi.listMemories(1));
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(503);
    expect((error as ApiError).code).toBe("memory_unavailable");
    expect(errorMessage(error)).toBe("Memories are unavailable.");
  });

  it("gives a generic http_error when the error body is not JSON", async () => {
    api.on("GET", "agent", "/console/tickets", () => new Response("<html>Bad gateway</html>", { status: 502 }));
    const error = await rejection(agentApi.listTickets());
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).code).toBe("http_error");
    expect((error as ApiError).status).toBe(502);
    expect(errorMessage(error)).not.toContain("<html>");
  });

  it("marks the store as the failing service when it is down", async () => {
    api.down.store = true;
    const error = await rejection(storeApi.health());
    expect((error as ApiError).service).toBe("store");
    expect((error as ApiError).code).toBe("unreachable");
  });

  it("gives a generic sentence for errors that are not ApiError", () => {
    expect(errorMessage(new Error("internal detail"))).not.toContain("internal detail");
    expect(errorMessage("boom")).not.toBe("");
  });
});

describe("other routes", () => {
  it("starts a conversation without naming a customer: the session says who it is for", async () => {
    const conversation = await agentApi.startConversation();
    expect(conversation.id).toBe(42);
    expect(api.callsTo("POST", "agent", "/conversations")[0]?.body).toEqual({});
  });

  it("reads the signed-in customer's orders from the agent API", async () => {
    const orders = await agentApi.listOrders(1);
    expect(orders.map((order) => order.id)).toEqual([1003, 1002]);
    expect(api.callsTo("GET", "agent", "/customers/1/orders")).toHaveLength(1);
    expect(api.calls.filter((call) => call.service === "store")).toEqual([]);
  });

  it("deletes one memory and resolves on 204", async () => {
    api.on("DELETE", "agent", "/customers/1/memories/5", () => noContent());
    await expect(agentApi.deleteMemory(1, 5)).resolves.toBeUndefined();
    expect(api.callsTo("DELETE", "agent", "/customers/1/memories/5")).toHaveLength(1);
  });

  it("deletes all memories and returns the count", async () => {
    api.json("DELETE", "agent", "/customers/1/memories", { customer_id: 1, deleted: 3 });
    await expect(agentApi.deleteAllMemories(1)).resolves.toEqual({ customer_id: 1, deleted: 3 });
  });

  it("lists and reads tickets through the agent's console routes", async () => {
    api.json("GET", "agent", "/console/tickets/7", { id: 7 });
    await agentApi.listTickets();
    await agentApi.getTicket(7);
    expect(api.callsTo("GET", "agent", "/console/tickets")).toHaveLength(1);
    expect(api.callsTo("GET", "agent", "/console/tickets/7")).toHaveLength(1);
  });

  it("posts a ticket reply as {body}", async () => {
    api.on("POST", "agent", "/console/tickets/7/replies", () => jsonResponse({ id: 7 }, 201));
    await agentApi.replyToTicket(7, "We will refund you today.");
    expect(api.callsTo("POST", "agent", "/console/tickets/7/replies")[0]?.body).toEqual({
      body: "We will refund you today.",
    });
  });

  it("closes a ticket with a bodiless POST", async () => {
    api.json("POST", "agent", "/console/tickets/7/close", { id: 7, status: "closed" });
    await agentApi.closeTicket(7);
    expect(api.callsTo("POST", "agent", "/console/tickets/7/close")[0]?.body).toBeNull();
  });

  it("reads the usage summary from the agent's /admin/usage with the staff cookie", async () => {
    const body = usageSummary({
      today: usageWindow({ messages: 17, cost_usd: null }),
      daily_limit: { limit_usd: 5, used_usd: null, used_fraction: null, paused: true },
    });
    api.json("GET", "agent", "/admin/usage", body);
    await expect(agentApi.getUsage()).resolves.toEqual(body);
    const calls = api.callsTo("GET", "agent", "/admin/usage");
    expect(calls).toHaveLength(1);
    expect(calls[0]?.url).toBe(`${BASE_URLS.agent}/admin/usage`);
    expect(calls[0]?.init.credentials).toBe("include");
    expect(calls[0]?.headers.accept).toBe("application/json");
    expect(calls[0]?.body).toBeNull();
    expect(api.calls.filter((call) => call.service === "store")).toEqual([]);
  });

  it("rejects a failed usage summary with the server's code and message", async () => {
    api.error("GET", "agent", "/admin/usage", 503, "database_unavailable", "Usage figures are unavailable.");
    const error = await rejection(agentApi.getUsage());
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(503);
    expect((error as ApiError).code).toBe("database_unavailable");
    expect(errorMessage(error)).toBe("Usage figures are unavailable.");
  });

  it("leaves the store API with nothing but a health check", () => {
    expect(Object.keys(storeApi)).toEqual(["health"]);
  });
});

describe("credentials", () => {
  it("sends cookies with every agent request", async () => {
    await agentApi.health();
    await agentApi.me();
    await agentApi.listMemories(1);
    for (const call of api.calls) {
      expect(call.init.credentials, call.path).toBe("include");
    }
  });

  it("sends no cookies to the store", async () => {
    await storeApi.health();
    expect(api.callsTo("GET", "store", "/health")[0]?.init.credentials).toBe("omit");
  });
});

describe("sign-in routes", () => {
  it("reads who is signed in", async () => {
    await expect(agentApi.me()).resolves.toEqual({
      customer: { id: CUSTOMER_ACCOUNT.id, name: CUSTOMER_ACCOUNT.name },
      staff: { id: STAFF_ACCOUNT.id, name: STAFF_ACCOUNT.name },
    });
  });

  it("signs a customer in with {email, password} and returns the account", async () => {
    api.session.customer = null;
    const account = await agentApi.signIn(CUSTOMER_ACCOUNT.email, CUSTOMER_ACCOUNT.password);
    expect(account).toEqual({ id: CUSTOMER_ACCOUNT.id, name: CUSTOMER_ACCOUNT.name });
    expect(api.callsTo("POST", "agent", "/auth/login")[0]?.body).toEqual({
      email: CUSTOMER_ACCOUNT.email,
      password: CUSTOMER_ACCOUNT.password,
    });
  });

  it("rejects wrong credentials with the server's code and message", async () => {
    const error = await rejection(agentApi.signIn(CUSTOMER_ACCOUNT.email, "wrong"));
    expect((error as ApiError).status).toBe(401);
    expect((error as ApiError).code).toBe("invalid_credentials");
    expect(errorMessage(error)).toBe("The email or password is not right.");
  });

  it("rejects a sign-in answer that is not an account", async () => {
    api.json("POST", "agent", "/auth/login", { ok: true });
    const error = await rejection(agentApi.signIn(CUSTOMER_ACCOUNT.email, CUSTOMER_ACCOUNT.password));
    expect((error as ApiError).code).toBe("invalid_response");
  });

  it("signs out with a POST to /auth/logout", async () => {
    await agentApi.signOut();
    expect(api.callsTo("POST", "agent", "/auth/logout")).toHaveLength(1);
    expect(api.session.customer).toBeNull();
  });

  it("uses the staff routes for staff", async () => {
    api.session.staff = null;
    await expect(agentApi.staffSignIn(STAFF_ACCOUNT.email, STAFF_ACCOUNT.password)).resolves.toEqual({
      id: STAFF_ACCOUNT.id,
      name: STAFF_ACCOUNT.name,
    });
    await agentApi.staffSignOut();
    expect(api.callsTo("POST", "agent", "/auth/staff/login")).toHaveLength(1);
    expect(api.callsTo("POST", "agent", "/auth/staff/logout")).toHaveLength(1);
    expect(api.callsTo("POST", "agent", "/auth/login")).toHaveLength(0);
  });
});

describe("onSignedOut", () => {
  let roles: SessionRole[];
  let unsubscribe: () => void;

  beforeEach(() => {
    roles = [];
    unsubscribe = onSignedOut((role) => roles.push(role));
  });

  afterEach(() => {
    unsubscribe();
  });

  it("reports the customer session when a conversation route answers 401 not_signed_in", async () => {
    api.session.customer = null;
    const error = await rejection(agentApi.streamMessage(42, "hi", () => undefined));
    expect((error as ApiError).code).toBe(NOT_SIGNED_IN.code);
    expect(roles).toEqual(["customer"]);
  });

  it("reports the customer session for memory and order routes", async () => {
    api.session.customer = null;
    await rejection(agentApi.listMemories(1));
    await rejection(agentApi.listOrders(1));
    expect(roles).toEqual(["customer", "customer"]);
  });

  it("reports the staff session for console routes", async () => {
    api.session.staff = null;
    await rejection(agentApi.listTickets());
    await rejection(agentApi.replyToTicket(7, "hello"));
    expect(roles).toEqual(["staff", "staff"]);
  });

  it("reports the staff session for the usage summary", async () => {
    api.session.staff = null;
    const error = await rejection(agentApi.getUsage());
    expect((error as ApiError).code).toBe(NOT_SIGNED_IN.code);
    expect(roles).toEqual(["staff"]);
  });

  it("stays quiet for wrong credentials, other 401 codes and other errors", async () => {
    await rejection(agentApi.signIn(CUSTOMER_ACCOUNT.email, "wrong"));
    api.error("GET", "agent", "/customers/1/memories", 401, "something_else", "No.");
    await rejection(agentApi.listMemories(1));
    api.error("GET", "agent", "/conversations/42", 404, "conversation_not_found", "Not found.");
    await rejection(agentApi.getTranscript(42));
    api.down.agent = true;
    await rejection(agentApi.listTickets());
    expect(roles).toEqual([]);
  });

  it("stops calling a handler once it unsubscribes", async () => {
    const other = vi.fn();
    const stop = onSignedOut(other);
    stop();
    api.session.customer = null;
    await rejection(agentApi.startConversation());
    expect(other).not.toHaveBeenCalled();
    expect(roles).toEqual(["customer"]);
  });
});

describe("sessionRoleFor", () => {
  it.each(["/console/tickets", "/console/tickets/7/replies", "/admin/usage"])(
    "needs the staff session for %s",
    (path) => {
      expect(sessionRoleFor(path)).toBe("staff");
    },
  );

  it.each(["/conversations", "/conversations/42/messages", "/customers/1/memories", "/customers/1/orders"])(
    "needs the customer session for %s",
    (path) => {
      expect(sessionRoleFor(path)).toBe("customer");
    },
  );
});
