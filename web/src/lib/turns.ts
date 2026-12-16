// Turns a conversation transcript into what the chat shows: the visible messages, and for
// each turn a trace of the tools it called. The trace is rebuilt from the transcript after
// every reply rather than taken from the stream, because only the transcript carries each
// tool's full output (with the policy decision and its reason).

import type { Decision, TranscriptEntry } from "../api/types.ts";

export type { Decision };

const DECISIONS: readonly Decision[] = ["Allowed", "Denied", "MustEscalate"];

export interface ToolStep {
  callId: string;
  name: string;
  /** The raw arguments string the model wrote; may not be valid JSON. */
  arguments: string;
  /** The raw output string the model read, or null while there is no result yet. */
  output: string | null;
  ok: boolean | null;
  error: string | null;
  decision: Decision | null;
  /** The message that came with a failed result, such as a policy decision's reason. */
  reason: string | null;
}

export interface TurnTrace {
  turnIndex: number;
  steps: ToolStep[];
  /** Escalations made during the turn. */
  handoffs: TranscriptEntry[];
}

export interface ThreadItem {
  kind: "user" | "assistant" | "human";
  entry: TranscriptEntry;
  /** The turn a user message starts or an agent reply ends; null for human replies,
   * which arrive outside the agent's turns. */
  turnIndex: number | null;
}

export interface ParsedToolOutput {
  ok: boolean | null;
  error: string | null;
  reason: string | null;
  decision: Decision | null;
  data: unknown;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Reads a tool_result's output (`{ok, data}` or `{ok, error, message}`, with `decision`
 * on policy checks). Anything unreadable gives nulls, so the raw string is shown instead. */
export function parseToolOutput(output: string | null): ParsedToolOutput {
  const empty: ParsedToolOutput = { ok: null, error: null, reason: null, decision: null, data: undefined };
  if (output === null) {
    return empty;
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(output);
  } catch {
    return empty;
  }
  if (!isRecord(parsed)) {
    return empty;
  }
  const decision = DECISIONS.find((name) => name === parsed.decision) ?? null;
  return {
    ok: typeof parsed.ok === "boolean" ? parsed.ok : null,
    error: typeof parsed.error === "string" ? parsed.error : null,
    reason: typeof parsed.message === "string" ? parsed.message : null,
    decision,
    data: parsed.data,
  };
}

function traceFor(traces: Map<number, TurnTrace>, turnIndex: number): TurnTrace {
  let trace = traces.get(turnIndex);
  if (trace === undefined) {
    trace = { turnIndex, steps: [], handoffs: [] };
    traces.set(turnIndex, trace);
  }
  return trace;
}

function applyResult(step: ToolStep, output: string | null): void {
  const parsed = parseToolOutput(output);
  step.output = output;
  step.ok = parsed.ok;
  step.error = parsed.error;
  step.decision = parsed.decision;
  step.reason = parsed.reason;
}

/**
 * Splits the transcript into turns: each user message starts one, and the agent's tool
 * steps, handoffs and reply that follow belong to it. Human replies are shown in the
 * thread but are not part of a turn. Unknown kinds are skipped.
 */
export function buildThread(messages: TranscriptEntry[]): {
  items: ThreadItem[];
  traces: Map<number, TurnTrace>;
} {
  const items: ThreadItem[] = [];
  const traces = new Map<number, TurnTrace>();
  const stepsByCall = new Map<string, ToolStep>();
  let turnIndex = -1;
  // Agent steps before any user message (not expected) are counted as the first turn.
  const currentTurn = (): number => {
    if (turnIndex < 0) {
      turnIndex = 0;
    }
    return turnIndex;
  };

  for (const entry of messages) {
    switch (entry.kind) {
      case "user":
        turnIndex += 1;
        items.push({ kind: "user", entry, turnIndex });
        break;
      case "assistant":
        items.push({ kind: "assistant", entry, turnIndex: currentTurn() });
        break;
      case "human":
        items.push({ kind: "human", entry, turnIndex: null });
        break;
      case "tool_call": {
        const step: ToolStep = {
          callId: entry.call_id ?? "",
          name: entry.tool_name ?? "",
          arguments: entry.arguments ?? "",
          output: null,
          ok: null,
          error: null,
          decision: null,
          reason: null,
        };
        traceFor(traces, currentTurn()).steps.push(step);
        if (step.callId !== "") {
          stepsByCall.set(step.callId, step);
        }
        break;
      }
      case "tool_result": {
        const callId = entry.call_id ?? "";
        let step = callId === "" ? undefined : stepsByCall.get(callId);
        if (step === undefined) {
          // A result without its call: still shown, so no output is hidden.
          step = {
            callId,
            name: entry.tool_name ?? "",
            arguments: "",
            output: null,
            ok: null,
            error: null,
            decision: null,
            reason: null,
          };
          traceFor(traces, currentTurn()).steps.push(step);
        } else {
          stepsByCall.delete(callId);
        }
        applyResult(step, entry.output ?? null);
        break;
      }
      case "handoff":
        traceFor(traces, currentTurn()).handoffs.push(entry);
        break;
      default:
        break;
    }
  }
  return { items, traces };
}
