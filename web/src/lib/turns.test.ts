import { describe, expect, it } from "vitest";
import {
  REFUND_REASON,
  assistantEntry,
  entry,
  escalatedTranscript,
  handoffEntry,
  humanEntry,
  toolCallEntry,
  toolResultEntry,
  userEntry,
} from "../test/fixtures.ts";
import { buildThread, parseToolOutput } from "./turns.ts";

describe("parseToolOutput", () => {
  it("reads a MustEscalate decision with its reason", () => {
    const parsed = parseToolOutput(
      JSON.stringify({ decision: "MustEscalate", error: "refund_above_agent_limit", message: REFUND_REASON, ok: false }),
    );
    expect(parsed).toMatchObject({
      ok: false,
      decision: "MustEscalate",
      error: "refund_above_agent_limit",
      reason: REFUND_REASON,
    });
  });

  it("reads a Denied decision with its reason", () => {
    const parsed = parseToolOutput(
      JSON.stringify({ decision: "Denied", error: "order_not_owned", message: "Not your order.", ok: false }),
    );
    expect(parsed.decision).toBe("Denied");
    expect(parsed.reason).toBe("Not your order.");
  });

  it("reads an Allowed decision without a reason", () => {
    const parsed = parseToolOutput(JSON.stringify({ data: { id: 9, amount_cents: 2000 }, decision: "Allowed", ok: true }));
    expect(parsed).toEqual({
      ok: true,
      error: null,
      reason: null,
      decision: "Allowed",
      data: { id: 9, amount_cents: 2000 },
    });
  });

  it("gives no decision for a plain lookup", () => {
    const parsed = parseToolOutput(JSON.stringify({ data: [], ok: true }));
    expect(parsed.decision).toBeNull();
    expect(parsed.ok).toBe(true);
  });

  it("ignores a decision value it does not know", () => {
    expect(parseToolOutput(JSON.stringify({ decision: "Maybe", ok: true })).decision).toBeNull();
  });

  it("gives nulls for null, non-JSON and non-object output", () => {
    const empty = { ok: null, error: null, reason: null, decision: null, data: undefined };
    expect(parseToolOutput(null)).toEqual(empty);
    expect(parseToolOutput("not json {")).toEqual(empty);
    expect(parseToolOutput("[1,2]")).toEqual(empty);
    expect(parseToolOutput('"text"')).toEqual(empty);
  });
});

describe("buildThread", () => {
  it("lists user, agent and human messages in order", () => {
    const user = userEntry("hello");
    const reply = assistantEntry("hi there");
    const human = humanEntry("A person here", 7);
    const { items } = buildThread([user, reply, human]);
    expect(items.map((item) => [item.kind, item.entry.text])).toEqual([
      ["user", "hello"],
      ["assistant", "hi there"],
      ["human", "A person here"],
    ]);
  });

  it("gives a user message and its reply the same turn, and a human reply none", () => {
    const { items } = buildThread([
      userEntry("one"),
      assistantEntry("reply one"),
      userEntry("two"),
      assistantEntry("reply two"),
      humanEntry("from a person", 7),
    ]);
    expect(items.map((item) => item.turnIndex)).toEqual([0, 0, 1, 1, null]);
  });

  it("keeps tool steps out of the visible messages", () => {
    const { items } = buildThread([
      userEntry("where is 1002"),
      toolCallEntry("c1", "get_order", '{"order_id":1002}'),
      toolResultEntry("c1", "get_order", '{"data": {"id": 1002}, "ok": true}'),
      assistantEntry("delivered"),
    ]);
    expect(items.map((item) => item.kind)).toEqual(["user", "assistant"]);
  });

  it("pairs each tool call with its result in the turn's trace", () => {
    const { traces } = buildThread([
      userEntry("where is 1002"),
      toolCallEntry("c1", "get_order", '{"order_id":1002}'),
      toolResultEntry("c1", "get_order", '{"data": {"id": 1002}, "ok": true}'),
      assistantEntry("delivered"),
    ]);
    expect(traces.get(0)?.steps).toEqual([
      {
        callId: "c1",
        name: "get_order",
        arguments: '{"order_id":1002}',
        output: '{"data": {"id": 1002}, "ok": true}',
        ok: true,
        error: null,
        decision: null,
        reason: null,
      },
    ]);
  });

  it("puts each turn's steps in that turn's trace", () => {
    const { traces } = buildThread([
      userEntry("one"),
      toolCallEntry("c1", "list_orders", "{}"),
      toolResultEntry("c1", "list_orders", '{"data": [], "ok": true}'),
      assistantEntry("none"),
      userEntry("two"),
      toolCallEntry("c2", "get_order", '{"order_id":1}'),
      toolResultEntry("c2", "get_order", '{"error": "order_not_found", "message": "No such order.", "ok": false}'),
      assistantEntry("not found"),
    ]);
    expect(traces.get(0)?.steps.map((step) => step.name)).toEqual(["list_orders"]);
    expect(traces.get(1)?.steps.map((step) => step.name)).toEqual(["get_order"]);
    expect(traces.get(1)?.steps[0]?.reason).toBe("No such order.");
  });

  it("carries a MustEscalate decision and reason into the trace, with the handoff", () => {
    const { traces } = buildThread(escalatedTranscript().messages);
    const trace = traces.get(0);
    const refund = trace?.steps.find((step) => step.name === "create_refund");
    expect(refund?.decision).toBe("MustEscalate");
    expect(refund?.reason).toBe(REFUND_REASON);
    expect(refund?.ok).toBe(false);
    expect(trace?.handoffs.map((handoff) => handoff.ticket_id)).toEqual([7]);
  });

  it("shows an Allowed step without a reason", () => {
    const { traces } = buildThread([
      userEntry("refund $20 on 1002"),
      toolCallEntry("c1", "create_refund", '{"order_id":1002,"amount_cents":2000}'),
      toolResultEntry("c1", "create_refund", JSON.stringify({ data: { id: 1 }, decision: "Allowed", ok: true })),
      assistantEntry("done"),
    ]);
    const step = traces.get(0)?.steps[0];
    expect(step?.decision).toBe("Allowed");
    expect(step?.reason).toBeNull();
  });

  it("keeps arguments that are not JSON as the raw string", () => {
    const { traces } = buildThread([
      userEntry("x"),
      toolCallEntry("c1", "get_order", "{order_id: 1002"),
      toolResultEntry("c1", "get_order", "not json either"),
      assistantEntry("y"),
    ]);
    const step = traces.get(0)?.steps[0];
    expect(step?.arguments).toBe("{order_id: 1002");
    expect(step?.output).toBe("not json either");
    expect(step?.ok).toBeNull();
  });

  it("shows a call with no result yet as a step without output", () => {
    const { traces } = buildThread([userEntry("x"), toolCallEntry("c1", "get_order", "{}")]);
    expect(traces.get(0)?.steps[0]).toMatchObject({ name: "get_order", output: null, ok: null });
  });

  it("still shows a result whose call is missing", () => {
    const { traces } = buildThread([
      userEntry("x"),
      toolResultEntry("orphan", "get_order", '{"data": {}, "ok": true}'),
      assistantEntry("y"),
    ]);
    expect(traces.get(0)?.steps).toHaveLength(1);
    expect(traces.get(0)?.steps[0]?.name).toBe("get_order");
  });

  it("ignores transcript kinds it does not know", () => {
    const { items, traces } = buildThread([
      userEntry("x"),
      entry("system_note", { text: "should not show" }),
      assistantEntry("y"),
    ]);
    expect(items.map((item) => item.kind)).toEqual(["user", "assistant"]);
    expect(items.some((item) => item.entry.text === "should not show")).toBe(false);
    expect(traces.get(0)).toBeUndefined();
  });

  it("keeps a human reply whose id repeats an agent message id", () => {
    const reply = assistantEntry("agent says");
    const human = humanEntry("person says", 7, reply.id);
    const { items } = buildThread([userEntry("x"), reply, human]);
    expect(items.map((item) => item.entry.text)).toEqual(["x", "agent says", "person says"]);
  });

  it("records a handoff in the turn it happened in", () => {
    const { traces } = buildThread([userEntry("x"), handoffEntry(9), assistantEntry("passed on")]);
    expect(traces.get(0)?.handoffs).toHaveLength(1);
    expect(traces.get(0)?.handoffs[0]?.ticket_id).toBe(9);
  });

  it("gives empty results for an empty transcript", () => {
    const { items, traces } = buildThread([]);
    expect(items).toEqual([]);
    expect(traces.size).toBe(0);
  });
});
