// Plain-language titles for what the agent did in a turn, shown in the pill under a reply
// and in the steps panel. Every title comes from the fixed table below, keyed by the tool's
// name and the step's outcome: nothing the model or a tool wrote is put into a title. The
// one value taken from a step is an order number, and only when the arguments hold a
// positive integer `order_id`.

import { isRecord } from "./guards.ts";
import type { ToolStep, TurnTrace } from "./turns.ts";

export type StepOutcome = "ok" | "refused" | "failed" | "escalate";

export const HANDED_TO_A_PERSON = "Handed to a person";

/** What happened to one step. No result recorded counts as failed; a policy decision
 * outranks the ok flag, since a refused call also reports ok false. */
export function stepOutcome(step: ToolStep): StepOutcome {
  if (step.output === null) {
    return "failed";
  }
  if (step.decision === "Denied") {
    return "refused";
  }
  if (step.decision === "MustEscalate") {
    return "escalate";
  }
  return step.ok === true ? "ok" : "failed";
}

/** The `order_id` argument when it is a positive whole number, otherwise null. A string,
 * a fraction, a number too large to be exact or unreadable JSON all give null. */
export function orderIdFrom(rawArguments: string): number | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawArguments);
  } catch {
    return null;
  }
  if (!isRecord(parsed)) {
    return null;
  }
  const value = parsed.order_id;
  return typeof value === "number" && Number.isSafeInteger(value) && value > 0 ? value : null;
}

interface TitleRow {
  ok: (step: ToolStep) => string;
  /** For a failure without a policy decision, and for a Denied one unless `refused` is set. */
  failed: string;
  /** Only for tools whose refused title differs from the failed one. */
  refused?: string;
  /** Only for tools a policy can hand to a person; otherwise the failed title is used. */
  escalate?: string;
}

const TITLES: Readonly<Record<string, TitleRow>> = {
  list_orders: { ok: () => "Looked at the orders", failed: "Couldn't load the orders" },
  get_order: {
    ok: (step) => {
      const orderId = orderIdFrom(step.arguments);
      return orderId === null ? "Looked up an order" : `Looked up order ${orderId}`;
    },
    failed: "Couldn't find that order",
  },
  get_customer: { ok: () => "Looked up the account", failed: "Couldn't load the account" },
  create_refund: {
    ok: () => "Made a refund",
    failed: "Tried a refund (failed)",
    refused: "Tried a refund (refused)",
    escalate: "Tried a refund (needs a person)",
  },
  change_shipping_address: {
    ok: () => "Changed the address",
    failed: "Tried to change the address (failed)",
    refused: "Tried to change the address (refused)",
    escalate: "Tried to change the address (needs a person)",
  },
  escalate_to_human: { ok: () => HANDED_TO_A_PERSON, failed: "Couldn't hand over" },
  search_memory: { ok: () => "Checked what it remembers", failed: "Couldn't check its notes" },
  forget_memory: { ok: () => "Forgot a note", failed: "Couldn't forget the note" },
};

const SAFE_TOOL_NAME = /^[a-z0-9_]{1,64}$/;

/** A tool's name as it may be shown: only plain lower-case letters, digits and
 * underscores; anything else could be text the model made up, so it reads "an unknown
 * tool". */
export function safeToolName(name: string): string {
  return SAFE_TOOL_NAME.test(name) ? name : "an unknown tool";
}

/** A tool the table does not know is named only through safeToolName. */
function unknownToolTitle(step: ToolStep, outcome: StepOutcome): string {
  const name = safeToolName(step.name);
  switch (outcome) {
    case "ok":
      return name;
    case "escalate":
      return `${name} (needs a person)`;
    case "refused":
    case "failed":
      return `${name} (failed)`;
  }
}

/** The step's title, from the fixed table only. */
export function stepTitle(step: ToolStep): string {
  const outcome = stepOutcome(step);
  const row = Object.hasOwn(TITLES, step.name) ? TITLES[step.name] : undefined;
  if (row === undefined) {
    return unknownToolTitle(step, outcome);
  }
  switch (outcome) {
    case "ok":
      return row.ok(step);
    case "refused":
      return row.refused ?? row.failed;
    case "escalate":
      return row.escalate ?? row.failed;
    case "failed":
      return row.failed;
  }
}

export interface TurnSummary {
  /** The pill's text: every title with its qualifier, so colour is never the only signal. */
  text: string;
  /** One per pip, in the order of the titles. */
  outcomes: StepOutcome[];
}

function lowerFirst(text: string): string {
  return text.charAt(0).toLowerCase() + text.slice(1);
}

/** The colour of a step's pip in the pill and its dot in the panel's timeline. A
 * successful handoff is amber, like a step that needs a person: it is the point where the
 * turn leaves the agent. */
export function stepMarker(step: ToolStep): StepOutcome {
  const outcome = stepOutcome(step);
  return step.name === "escalate_to_human" && outcome === "ok" ? "escalate" : outcome;
}

/**
 * The one-line summary of a turn for its pill, or null when the turn used no tools, no
 * notes and made no handoff (no pill is shown then). A handoff recorded on the turn adds
 * "handed to a person" unless a successful escalate_to_human step already says so.
 */
export function summariseTurn(trace: TurnTrace | undefined, notesUsed: number): TurnSummary | null {
  const steps = trace?.steps ?? [];
  const handoffs = trace?.handoffs ?? [];
  const titles = steps.map(stepTitle);
  const outcomes = steps.map(stepMarker);
  const handedOver = steps.some((step) => step.name === "escalate_to_human" && stepOutcome(step) === "ok");
  if (handoffs.length > 0 && !handedOver) {
    titles.push(HANDED_TO_A_PERSON);
    outcomes.push("escalate");
  }
  if (titles.length === 0) {
    if (notesUsed <= 0) {
      return null;
    }
    return { text: notesUsed === 1 ? "Used 1 note" : `Used ${notesUsed} notes`, outcomes: [] };
  }
  const [first = "", ...rest] = titles;
  return { text: [first, ...rest.map(lowerFirst)].join(" · "), outcomes };
}
