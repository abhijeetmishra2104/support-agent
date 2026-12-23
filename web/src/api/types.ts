// Shapes of the agent API the browser calls, mirroring the Pydantic models in
// agent/schemas.py, agent/loop.py, agent/tools/base.py and, for the store data the agent
// passes through, backend/schemas/. Datetimes arrive as ISO 8601 strings.

/** The body of every non-2xx response from either service. */
export interface ErrorBody {
  code: string;
  message: string;
}

export interface Health {
  status: "ok";
}

// Agent API: sign-in

/** Which session a cookie holds: a customer's (Chat, Memory) or a staff member's (Console). */
export type SessionRole = "customer" | "staff";

/** A signed-in account (agent AccountOut). */
export interface Account {
  id: number;
  name: string;
}

/** GET /auth/me: who each session cookie belongs to, or null when there is none. */
export interface Me {
  customer: Account | null;
  staff: Account | null;
}

// Agent API

export type MemoryMode = "memories" | "full_history" | "off";
export type Outcome = "answered" | "tool_limit" | "model_failure" | "tool_failures";
export type MemoryType = "preference" | "issue" | "resolution" | "promise";
export type EscalationTrigger =
  | "model_requested"
  | "tool_failures"
  | "round_limit"
  | "model_failure"
  | "policy_requires_escalation"
  | "customer_requested_human";
export type Decision = "Allowed" | "Denied" | "MustEscalate";

/** POST /conversations (201). */
export interface Conversation {
  id: number;
  customer_id: number;
  created_at: string;
  memory_mode: MemoryMode;
  ended_at: string | null;
}

/** SSE `tool_call`: the model asked for a tool. */
export interface ToolCallData {
  call_id: string;
  name: string;
  /** The raw JSON string the model wrote; it may not be valid JSON. */
  arguments: string;
}

/** SSE `tool_result`: the tool ran. The full output is only in the transcript. */
export interface ToolResultData {
  call_id: string;
  name: string;
  ok: boolean;
  error: string | null;
}

/** A saved note as a turn reports it (agent NoteOut). */
export interface TurnMemory {
  id: number;
  type: MemoryType;
  text: string;
  created_at: string;
}

/** SSE `memories`: notes in the turn's context block, or found by search_memory. */
export interface MemoriesData {
  source: "context" | "search";
  memories: TurnMemory[];
}

/** SSE `reply`: the agent's answer, the last event of a successful turn. */
export interface ReplyData {
  text: string;
  outcome: Outcome;
}

/** One active memory (agent MemoryOut). */
export interface Memory {
  id: number;
  type: MemoryType;
  text: string;
  source_conversation_id: number | null;
  created_at: string;
}

/** POST /conversations/{id}/end. */
export interface EndResult {
  conversation_id: number;
  ended_at: string;
  reason: "requested" | "idle" | "migrated";
  already_ended: boolean;
  extraction: "ok" | "failed" | "skipped";
  /** Saved by this end, added or replacing an older one. */
  memories: Memory[];
}

/** GET /customers/{id}/memories: active only, newest first. */
export interface MemoryList {
  customer_id: number;
  memories: Memory[];
}

/** DELETE /customers/{id}/memories. */
export interface MemoriesDeleted {
  customer_id: number;
  /** Rows removed, superseded ones included. */
  deleted: number;
}

export type TranscriptKind = "user" | "assistant" | "tool_call" | "tool_result" | "human" | "handoff";
export type ConversationStatus = "open" | "escalated";

/**
 * One visible step of a conversation. The agent sends null for fields that do not apply
 * to a kind. For a human reply, `id` is the store's reply id, so it can repeat an agent
 * message's id.
 */
export interface TranscriptEntry {
  id: number;
  kind: TranscriptKind;
  created_at: string;
  /** user, assistant and human. */
  text?: string | null;
  /** tool_call and tool_result. */
  tool_name?: string | null;
  /** tool_call and tool_result. */
  call_id?: string | null;
  /** tool_call: the raw JSON string the model wrote. */
  arguments?: string | null;
  /** tool_result: the JSON string the model received (see ToolOutput). */
  output?: string | null;
  /** human: the reply's ticket; handoff: the escalation's ticket. */
  ticket_id?: number | null;
  /** handoff. */
  trigger?: EscalationTrigger | null;
  /** handoff. */
  action?: "created" | "noted" | null;
}

/** GET /conversations/{id}. */
export interface Transcript {
  id: number;
  customer_id: number;
  created_at: string;
  /** "escalated" while a ticket is open; ticket_id is that ticket, else null. */
  status: ConversationStatus;
  ticket_id: number | null;
  /** False when the store could not be read, so human replies may be missing. */
  human_replies_complete: boolean;
  /** Agent steps and human replies, oldest first. */
  messages: TranscriptEntry[];
}

/**
 * The parsed `output` of a tool_result entry (ToolResult.to_output in agent/tools/base.py).
 * Successful results carry `data`; failed ones `error` and `message`. `decision` is present
 * for policy checks, and `policy_allowed_cents` when the policy allowed an amount but the
 * store then failed the write.
 */
export interface ToolOutput {
  ok: boolean;
  data?: unknown;
  error?: string | null;
  message?: string | null;
  decision?: Decision;
  policy_allowed_cents?: number;
}

// Store data, passed through by the agent API

export type OrderStatus = "placed" | "shipped" | "delivered" | "cancelled";

/** Agent GET /customers/{id}/orders (the store's order list): newest first. */
export interface OrderSummary {
  id: number;
  customer_id: number;
  status: OrderStatus;
  placed_at: string;
  shipped_at: string | null;
  delivered_at: string | null;
  total_cents: number;
  refunded_cents: number;
}

export type TicketStatus = "open" | "closed";

/** Agent GET /console/tickets (the store's ticket list, unchanged): newest first. */
export interface TicketSummary {
  id: number;
  customer_id: number;
  order_id: number | null;
  status: TicketStatus;
  reason: string;
  created_at: string;
  updated_at: string;
  closed_at: string | null;
}

export interface TicketReply {
  id: number;
  body: string;
  created_at: string;
}

export interface TicketNote {
  id: number;
  body: string;
  created_at: string;
}

/** Something the agent looked up before handing off, and what it found. */
export interface HandoffCheck {
  what: string;
  found: string;
}

/** Something the agent tried, its result and the policy decision, if one was made. */
export interface HandoffAttempt {
  action: string;
  result: string;
  decision: Decision | null;
  decision_reason: string | null;
}

/** The structured summary written when the agent hands off (backend HandoffSummaryIn). */
export interface HandoffSummary {
  /** model: written by the summary call; fallback: written by code. */
  source: "model" | "fallback";
  trigger: EscalationTrigger;
  customer_goal: string;
  order_id: number | null;
  checked: HandoffCheck[];
  tried: HandoffAttempt[];
  stop_reason: string;
  next_step: string;
}

/**
 * One entry of a ticket's transcript snapshot: a TranscriptEntry without `id`, with null
 * fields left out. A cut snapshot starts with `{kind: "omitted", count}`. The store keeps
 * whatever JSON it was sent, so readers must not assume more than this.
 */
export interface TicketTranscriptEntry {
  kind: TranscriptKind | "omitted" | (string & {});
  created_at?: string;
  text?: string;
  tool_name?: string;
  call_id?: string;
  arguments?: string;
  output?: string;
  /** handoff: no ticket number, since the snapshot is taken before the ticket exists. */
  trigger?: EscalationTrigger;
  action?: "created" | "noted";
  /** omitted: how many older steps were cut. */
  count?: number;
}

/** Agent GET /console/tickets/{id}, and the result of reply and close. Replies oldest first. */
export interface Ticket extends TicketSummary {
  summary: string;
  transcript: TicketTranscriptEntry[];
  replies: TicketReply[];
  /** Stored as sent; null for tickets opened without a structured summary. */
  handoff: HandoffSummary | null;
  notes: TicketNote[];
}

/** One window of the agent's usage summary. The counts come from the agent's database,
 * except the two refusal counts, which are kept in memory (see UsageSummary). */
export interface UsageWindow {
  /** Start of the window, UTC: midnight today, or midnight six days ago for the week. */
  since: string;
  conversations_started: number;
  /** Customer messages only, not the agent's replies. */
  messages: number;
  /** Every model call attempt, failed ones included. */
  model_calls: number;
  model_errors: number;
  /** Null when a model in the window has no price, so the cost cannot be worked out. */
  cost_usd: number | null;
  refused_rate_limit: number;
  refused_spending_limit: number;
  tickets_opened: number;
}

/** The demo's daily cost limit, priced the same way the spending guard prices it. */
export interface DailyLimit {
  limit_usd: number;
  /** Null, with paused true, when today's cost is unknown: the guard fails closed. */
  used_usd: number | null;
  used_fraction: number | null;
  paused: boolean;
}

/** Agent GET /admin/usage (staff session). Aggregates only: no message text or customer. */
export interface UsageSummary {
  generated_at: string;
  today: UsageWindow;
  last_7_days: UsageWindow;
  /** Null when no daily limit is set. */
  daily_limit: DailyLimit | null;
  /** When the in-memory refusal counters started (the agent's last start). */
  refusal_counts_since: string;
  refusal_counts_note: string;
}
