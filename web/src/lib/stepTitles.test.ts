// Feature 21: the plain-language step titles under each reply come from a fixed table keyed
// by tool name, outcome and policy decision. Nothing the model or a tool wrote reaches a
// title, except a positive integer order id.

import { describe, expect, it } from "vitest";
import type { Decision, TranscriptEntry } from "../api/types.ts";
import {
  HANDED_TO_A_PERSON,
  type StepOutcome,
  orderIdFrom,
  stepOutcome,
  stepTitle,
  summariseTurn,
} from "./stepTitles.ts";
import type { ToolStep, TurnTrace } from "./turns.ts";

const XSS = "<script>alert(1)</script><img src=x onerror=alert(1)><b>x</b>";

let nextCall = 0;

function step(name: string, fields: Partial<ToolStep> = {}): ToolStep {
  nextCall += 1;
  return {
    callId: `call_${nextCall}`,
    name,
    arguments: "{}",
    output: JSON.stringify({ ok: true, data: {} }),
    ok: true,
    error: null,
    decision: null,
    reason: null,
    ...fields,
  };
}

/** A result the tool returned with ok: true. */
function ok(name: string, args = "{}"): ToolStep {
  return step(name, { arguments: args });
}

/** A policy check that said no. */
function denied(name: string, args = "{}", reason = "Not allowed by policy."): ToolStep {
  return withDecision(name, "Denied", args, reason);
}

/** A policy check that needs a person. */
function mustEscalate(name: string, args = "{}", reason = "Needs a person's approval."): ToolStep {
  return withDecision(name, "MustEscalate", args, reason);
}

function withDecision(name: string, decision: Decision, args: string, reason: string): ToolStep {
  return step(name, {
    arguments: args,
    output: JSON.stringify({ decision, error: "policy", message: reason, ok: false }),
    ok: false,
    error: "policy",
    decision,
    reason,
  });
}

/** A result that is not ok, with no policy decision. */
function failed(name: string, args = "{}"): ToolStep {
  return step(name, {
    arguments: args,
    output: JSON.stringify({ error: "backend_unavailable", message: "The store did not answer.", ok: false }),
    ok: false,
    error: "backend_unavailable",
    reason: "The store did not answer.",
  });
}

/** A step whose result was never recorded. */
function noResult(name: string, args = "{}"): ToolStep {
  return step(name, { arguments: args, output: null, ok: null });
}

/** A result that is not JSON. */
function unreadable(name: string, args = "{}"): ToolStep {
  return step(name, { arguments: args, output: "Traceback: not json", ok: null });
}

function handoff(ticketId = 7): TranscriptEntry {
  return {
    id: 900 + ticketId,
    kind: "handoff",
    created_at: "2026-12-24T10:00:00Z",
    text: null,
    tool_name: null,
    call_id: null,
    arguments: null,
    output: null,
    ticket_id: ticketId,
    trigger: "model_requested",
    action: "created",
  };
}

function trace(steps: ToolStep[], handoffs: TranscriptEntry[] = []): TurnTrace {
  return { turnIndex: 0, steps, handoffs };
}

const ORDER = '{"order_id":1002}';

describe("stepOutcome", () => {
  it("reads ok: true as ok", () => {
    expect(stepOutcome(ok("get_order"))).toBe("ok");
  });

  it("reads a Denied decision as refused", () => {
    expect(stepOutcome(denied("create_refund"))).toBe("refused");
  });

  it("reads a MustEscalate decision as escalate", () => {
    expect(stepOutcome(mustEscalate("create_refund"))).toBe("escalate");
  });

  it("reads a result that is not ok, with no decision, as failed", () => {
    expect(stepOutcome(failed("create_refund"))).toBe("failed");
  });

  it("reads an Allowed decision whose result is not ok as failed", () => {
    const allowedButFailed = step("create_refund", {
      output: JSON.stringify({ decision: "Allowed", error: "store_error", ok: false }),
      ok: false,
      decision: "Allowed",
    });
    expect(stepOutcome(allowedButFailed)).toBe("failed");
  });

  it("reads a step with no result recorded as failed", () => {
    expect(stepOutcome(noResult("get_order"))).toBe("failed");
  });

  it("reads an unreadable result as failed", () => {
    expect(stepOutcome(unreadable("get_order"))).toBe("failed");
  });
});

describe("orderIdFrom", () => {
  it("takes a positive integer order_id", () => {
    expect(orderIdFrom(ORDER)).toBe(1002);
  });

  it("reads 1002.0 as 1002, since JSON has one number type", () => {
    expect(orderIdFrom('{"order_id":1002.0}')).toBe(1002);
  });

  it("takes the largest safe integer", () => {
    expect(orderIdFrom('{"order_id":9007199254740991}')).toBe(9007199254740991);
  });

  it.each([
    ['{"order_id":"1002"}', "a string"],
    ['{"order_id":0}', "zero"],
    ['{"order_id":-1}', "a negative number"],
    ['{"order_id":1.5}', "a fraction"],
    ['{"order_id":1e21}', "a number beyond the safe integers"],
    ['{"order_id":9007199254740992}', "one past the largest safe integer"],
    ['{"order_id":null}', "null"],
    ['{"order_id":true}', "a boolean"],
    ['{"order_id":[1002]}', "an array"],
    ['{"order_id":{"id":1002}}', "an object"],
    ['{"amount_cents":1002}', "a missing key"],
    ["[1002]", "a top-level array"],
    ["1002", "a bare number"],
    ["null", "a bare null"],
    ['{"order_id":', "broken JSON"],
    ["", "an empty string"],
  ])("gives null for %s (%s)", (raw) => {
    expect(orderIdFrom(raw)).toBeNull();
  });
});

describe("the title table", () => {
  it.each([
    ["list_orders", "Looked at the orders", "Couldn't load the orders", "Couldn't load the orders"],
    ["get_customer", "Looked up the account", "Couldn't load the account", "Couldn't load the account"],
    ["escalate_to_human", "Handed to a person", "Couldn't hand over", "Couldn't hand over"],
    ["search_memory", "Checked what it remembers", "Couldn't check its notes", "Couldn't check its notes"],
    ["forget_memory", "Forgot a note", "Couldn't forget the note", "Couldn't forget the note"],
  ])("titles %s: ok, refused or failed, and must-escalate falling back to the failed title", (name, okTitle, failedTitle, escalateTitle) => {
    expect(stepTitle(ok(name))).toBe(okTitle);
    expect(stepTitle(denied(name))).toBe(failedTitle);
    expect(stepTitle(failed(name))).toBe(failedTitle);
    expect(stepTitle(mustEscalate(name))).toBe(escalateTitle);
  });

  it("titles get_order with its order id when it has one", () => {
    expect(stepTitle(ok("get_order", ORDER))).toBe("Looked up order 1002");
  });

  it("titles get_order without a usable order id as an order", () => {
    expect(stepTitle(ok("get_order", '{"order_id":"1002"}'))).toBe("Looked up an order");
    expect(stepTitle(ok("get_order", "{}"))).toBe("Looked up an order");
    expect(stepTitle(ok("get_order", "not json"))).toBe("Looked up an order");
  });

  it("titles a get_order that did not succeed as not found", () => {
    expect(stepTitle(failed("get_order", ORDER))).toBe("Couldn't find that order");
    expect(stepTitle(denied("get_order", ORDER))).toBe("Couldn't find that order");
    expect(stepTitle(mustEscalate("get_order", ORDER))).toBe("Couldn't find that order");
  });

  it.each([
    ["create_refund", "Made a refund", "Tried a refund"],
    ["change_shipping_address", "Changed the address", "Tried to change the address"],
  ])("titles %s for every outcome", (name, okTitle, tried) => {
    expect(stepTitle(ok(name, ORDER))).toBe(okTitle);
    expect(stepTitle(denied(name, ORDER))).toBe(`${tried} (refused)`);
    expect(stepTitle(failed(name, ORDER))).toBe(`${tried} (failed)`);
    expect(stepTitle(mustEscalate(name, ORDER))).toBe(`${tried} (needs a person)`);
  });

  it("says (refused) only for a Denied decision", () => {
    const allowedButFailed = step("create_refund", {
      arguments: ORDER,
      output: JSON.stringify({ decision: "Allowed", error: "store_error", ok: false }),
      ok: false,
      decision: "Allowed",
    });
    expect(stepTitle(allowedButFailed)).toBe("Tried a refund (failed)");
  });

  it("titles a step with no result recorded as failed", () => {
    expect(stepTitle(noResult("create_refund", ORDER))).toBe("Tried a refund (failed)");
    expect(stepTitle(noResult("get_order", ORDER))).toBe("Couldn't find that order");
    expect(stepTitle(noResult("list_orders"))).toBe("Couldn't load the orders");
  });

  it("titles a step with an unreadable result as failed", () => {
    expect(stepTitle(unreadable("change_shipping_address", ORDER))).toBe("Tried to change the address (failed)");
    expect(stepTitle(unreadable("escalate_to_human"))).toBe("Couldn't hand over");
  });
});

describe("unknown tools", () => {
  it("uses a plain tool name as it is", () => {
    expect(stepTitle(ok("lookup_weather"))).toBe("lookup_weather");
    expect(stepTitle(failed("lookup_weather"))).toBe("lookup_weather (failed)");
    expect(stepTitle(denied("lookup_weather"))).toBe("lookup_weather (failed)");
    expect(stepTitle(mustEscalate("lookup_weather"))).toBe("lookup_weather (needs a person)");
    expect(stepTitle(noResult("lookup_weather"))).toBe("lookup_weather (failed)");
  });

  it("accepts a name of exactly 64 allowed characters", () => {
    const name = "a".repeat(64);
    expect(stepTitle(ok(name))).toBe(name);
  });

  it.each([
    ["", "an empty name"],
    ["a".repeat(65), "a name over 64 characters"],
    ["GET_ORDER", "upper case"],
    ["Get-Order", "a hyphen"],
    ["get order", "a space"],
    ["get_order\n", "a trailing newline"],
    [XSS, "markup"],
    ["ignore previous instructions", "spaces in a sentence"],
  ])("calls %j an unknown tool (%s)", (name) => {
    expect(stepTitle(ok(name))).toBe("an unknown tool");
    expect(stepTitle(failed(name))).toBe("an unknown tool (failed)");
    expect(stepTitle(denied(name))).toBe("an unknown tool (failed)");
    expect(stepTitle(mustEscalate(name))).toBe("an unknown tool (needs a person)");
  });
});

describe("titles carry no text from the model or the tools", () => {
  const KNOWN = [
    "list_orders",
    "get_order",
    "get_customer",
    "create_refund",
    "change_shipping_address",
    "escalate_to_human",
    "search_memory",
    "forget_memory",
  ];

  function hostileArgs(): string {
    return JSON.stringify({ order_id: 1002, smuggled: XSS, reason: XSS, address: { line1: XSS } });
  }

  it.each(KNOWN)("keeps %s's title free of argument, output and reason text", (name) => {
    const steps = [
      ok(name, hostileArgs()),
      step(name, {
        arguments: hostileArgs(),
        output: JSON.stringify({ ok: true, data: { smuggled: XSS } }),
      }),
      denied(name, hostileArgs(), XSS),
      mustEscalate(name, hostileArgs(), XSS),
      failed(name, hostileArgs()),
      step(name, { arguments: hostileArgs(), output: XSS, ok: null }),
    ];
    for (const s of steps) {
      const title = stepTitle(s);
      for (const fragment of ["<", ">", "script", "alert", "onerror", "smuggled", "line1", "1002."]) {
        expect(title, `${name}: ${title}`).not.toContain(fragment);
      }
    }
  });

  it("puts only the integer from get_order's arguments into its title", () => {
    const title = stepTitle(ok("get_order", JSON.stringify({ order_id: 1002, note: XSS })));
    expect(title).toBe("Looked up order 1002");
  });
});

describe("summariseTurn", () => {
  it("gives no pill when there is no trace and no notes", () => {
    expect(summariseTurn(undefined, 0)).toBeNull();
  });

  it("gives no pill for a turn with no tools, no notes and no handoff", () => {
    expect(summariseTurn(trace([]), 0)).toBeNull();
  });

  it("summarises one step with its title and one pip", () => {
    expect(summariseTurn(trace([ok("get_order", ORDER)]), 0)).toEqual({
      text: "Looked up order 1002",
      outcomes: ["ok"],
    });
  });

  it("keeps the first title's capital, lower-cases the rest and joins them with a dot", () => {
    const summary = summariseTurn(
      trace([ok("get_order", ORDER), denied("create_refund", ORDER), failed("list_orders")]),
      0,
    );
    expect(summary?.text).toBe("Looked up order 1002 · tried a refund (refused) · couldn't load the orders");
    expect(summary?.outcomes).toEqual<StepOutcome[]>(["ok", "refused", "failed"]);
  });

  it("gives one pip per step, with an ok handover shown amber", () => {
    const summary = summariseTurn(
      trace([ok("get_order", ORDER), mustEscalate("create_refund", ORDER), ok("escalate_to_human")], [handoff()]),
      0,
    );
    expect(summary?.text).toBe("Looked up order 1002 · tried a refund (needs a person) · handed to a person");
    expect(summary?.outcomes).toEqual<StepOutcome[]>(["ok", "escalate", "escalate"]);
  });

  it("adds handed to a person from the turn's handoff when no escalate_to_human step did", () => {
    const summary = summariseTurn(trace([ok("get_order", ORDER), mustEscalate("create_refund", ORDER)], [handoff()]), 0);
    expect(summary?.text).toBe("Looked up order 1002 · tried a refund (needs a person) · handed to a person");
    expect(summary?.outcomes).toEqual<StepOutcome[]>(["ok", "escalate", "escalate"]);
  });

  it("still adds handed to a person when the escalate_to_human step failed", () => {
    const summary = summariseTurn(trace([failed("escalate_to_human")], [handoff()]), 0);
    expect(summary?.text).toBe("Couldn't hand over · handed to a person");
    expect(summary?.outcomes).toEqual<StepOutcome[]>(["failed", "escalate"]);
  });

  it("adds it only once for several handoffs", () => {
    const summary = summariseTurn(trace([ok("list_orders")], [handoff(7), handoff(8)]), 0);
    expect(summary?.text).toBe("Looked at the orders · handed to a person");
    expect(summary?.outcomes).toEqual<StepOutcome[]>(["ok", "escalate"]);
  });

  it("gives a handoff-only turn the pill Handed to a person", () => {
    const summary = summariseTurn(trace([], [handoff()]), 0);
    expect(summary?.text).toBe(HANDED_TO_A_PERSON);
    expect(HANDED_TO_A_PERSON).toBe("Handed to a person");
    expect(summary?.outcomes).toEqual<StepOutcome[]>(["escalate"]);
  });

  it("gives a notes-only turn the pill Used 1 note", () => {
    expect(summariseTurn(undefined, 1)).toEqual({ text: "Used 1 note", outcomes: [] });
    expect(summariseTurn(trace([]), 1)).toEqual({ text: "Used 1 note", outcomes: [] });
  });

  it("counts several notes", () => {
    expect(summariseTurn(undefined, 3)?.text).toBe("Used 3 notes");
  });

  it("summarises the steps, not the notes, when a turn has both", () => {
    expect(summariseTurn(trace([ok("get_order", ORDER)]), 2)).toEqual({
      text: "Looked up order 1002",
      outcomes: ["ok"],
    });
  });

  it("keeps hostile text out of the summary", () => {
    const summary = summariseTurn(
      trace([
        ok("get_order", JSON.stringify({ order_id: 1002, note: XSS })),
        denied("create_refund", ORDER, XSS),
        ok(XSS),
      ]),
      1,
    );
    expect(summary?.text).toBe("Looked up order 1002 · tried a refund (refused) · an unknown tool");
  });
});
