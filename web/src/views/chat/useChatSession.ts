import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, agentApi, errorMessage, type TurnStreamEvent } from "../../api/client.ts";
import type { Conversation, EndResult, MemoriesData, Transcript, TurnMemory } from "../../api/types.ts";

/** How often an escalated conversation is re-read for human replies and the ticket closing. */
export const ESCALATED_POLL_MS = 4_000;

/** A tool step as the stream reports it, before the transcript has its full output. */
export interface LiveStep {
  callId: string;
  name: string;
  done: boolean;
  ok: boolean | null;
}

/** The turn being streamed: shown at once, replaced by the transcript when it ends. */
export interface PendingTurn {
  text: string;
  turnIndex: number;
  steps: LiveStep[];
  reply: string | null;
}

export interface UsedMemory {
  source: MemoriesData["source"];
  memory: TurnMemory;
}

export type EndState =
  | { phase: "idle" }
  | { phase: "saving" }
  | { phase: "done"; result: EndResult }
  | { phase: "failed"; message: string };

/** A conversation's request controller and the customer it was made for. */
interface OwnedController {
  customerId: number;
  controller: AbortController;
}

/** What a customer was writing when the server ended their session. */
interface KeptDraft {
  customerId: number;
  text: string;
}

interface SessionState {
  /** The signed-in customer this state belongs to, or null while nobody is. State for
   * another customer is never shown. */
  customerId: number | null;
  conversation: Conversation | null;
  starting: boolean;
  transcript: Transcript | null;
  pending: PendingTurn | null;
  /** Finished turns whose transcript could not be re-read. Kept on screen, in order, until a
   * transcript is read, so a failed reload never lets the next turn replace one. */
  unconfirmed: PendingTurn[];
  /** True from sending a message until its transcript has been read. */
  streaming: boolean;
  /** Memories reported by the stream, per turn. Only the stream says which notes a turn
   * used, so these are lost on reload; the transcript does not keep them. */
  memories: ReadonlyMap<number, UsedMemory[]>;
  error: string | null;
  pollError: string | null;
  /** The conversation can take no more messages (ended here or by the server). */
  ended: boolean;
  end: EndState;
  /** What is typed in the composer, kept here so it survives a switch to another view. */
  draft: string;
  /** Counts finished turns, so the orders panel knows to reload. */
  turnsFinished: number;
  /** Only while nobody is signed in: the draft to give back if the same customer signs in
   * again after their session expired. Held in memory, never stored in the browser. */
  keptDraft: KeptDraft | null;
}

function initialState(customerId: number | null): SessionState {
  return {
    customerId,
    conversation: null,
    starting: false,
    transcript: null,
    pending: null,
    unconfirmed: [],
    streaming: false,
    memories: new Map(),
    error: null,
    pollError: null,
    ended: false,
    end: { phase: "idle" },
    draft: "",
    turnsFinished: 0,
    keptDraft: null,
  };
}

/** The text that was not sent: the composer's, or the message refused mid-send. */
function unsentText(state: SessionState): string {
  if (state.draft.trim() !== "") {
    return state.draft;
  }
  return state.pending?.text ?? "";
}

/**
 * The state after the signed-in customer changes. Signing out discards the conversation;
 * an expired session (`keepDraft`) also keeps the unsent text, which comes back only if the
 * same customer signs in next. Anyone else starts empty, and the kept text is gone for good.
 */
function stateFor(previous: SessionState, customerId: number | null, keepDraft: boolean): SessionState {
  if (customerId === null) {
    const text = unsentText(previous);
    const keptDraft =
      keepDraft && previous.customerId !== null && text !== "" ? { customerId: previous.customerId, text } : null;
    return { ...initialState(null), keptDraft };
  }
  const kept = previous.keptDraft;
  return { ...initialState(customerId), draft: kept !== null && kept.customerId === customerId ? kept.text : "" };
}

export interface ChatSession extends SessionState {
  /** True while a draft is kept for the customer whose session expired. */
  draftKept: boolean;
  start: () => Promise<void>;
  /** Sends the draft. If the agent refuses it before streaming (unreachable, conversation
   * ended, invalid), nothing was saved, so the text goes back into the composer. */
  sendDraft: () => Promise<void>;
  setDraft: (draft: string) => void;
  finish: () => Promise<void>;
}

function userMessageCount(transcript: Transcript | null): number {
  return transcript?.messages.filter((entry) => entry.kind === "user").length ?? 0;
}

function withMemories(
  current: ReadonlyMap<number, UsedMemory[]>,
  turnIndex: number,
  data: MemoriesData,
): ReadonlyMap<number, UsedMemory[]> {
  const existing = current.get(turnIndex) ?? [];
  const seen = new Set(existing.map((used) => used.memory.id));
  const added = data.memories
    .filter((memory) => !seen.has(memory.id))
    .map((memory) => ({ source: data.source, memory }));
  if (added.length === 0) {
    return current;
  }
  const next = new Map(current);
  next.set(turnIndex, [...existing, ...added]);
  return next;
}

/** Applies one stream event to the state. Pure, so it can run inside setState. */
function applyEvent(state: SessionState, event: TurnStreamEvent, turnIndex: number): SessionState {
  const pending = state.pending;
  switch (event.event) {
    case "tool_call":
      return pending === null
        ? state
        : {
            ...state,
            pending: {
              ...pending,
              steps: [...pending.steps, { callId: event.data.call_id, name: event.data.name, done: false, ok: null }],
            },
          };
    case "tool_result":
      return pending === null
        ? state
        : {
            ...state,
            pending: {
              ...pending,
              steps: pending.steps.map((step) =>
                step.callId === event.data.call_id ? { ...step, done: true, ok: event.data.ok } : step,
              ),
            },
          };
    case "memories":
      return { ...state, memories: withMemories(state.memories, turnIndex, event.data) };
    case "reply":
      return pending === null ? state : { ...state, pending: { ...pending, reply: event.data.text } };
    case "error":
      return { ...state, error: event.data.message };
  }
}

/**
 * The chat with the agent for the signed-in customer (null while nobody is). It lives in
 * App rather than in the Chat view, so the thread survives a visit to the Console (where a
 * person may answer the ticket) and keeps polling for that answer meanwhile.
 *
 * When the customer changes (sign-out, expiry, sign-in), the stored state is discarded and
 * the in-flight request is aborted in the same commit, so coming back to a customer is a
 * fresh start and nothing is left streaming. A response that still arrives is dropped by the
 * `signal.aborted` checks. Only the draft can outlive the change: see stateFor.
 */
export function useChatSession(customerId: number | null, keepDraft: boolean): ChatSession {
  const [stored, setStored] = useState<SessionState>(() => initialState(customerId));
  // Reset while rendering rather than in an effect: React re-renders before committing, so
  // the reset lands in the same commit as the effect cleanup below that aborts the
  // controller. Merely hiding the old state would bring it back on returning to the customer.
  const state = stored.customerId === customerId ? stored : stateFor(stored, customerId, keepDraft);
  if (state !== stored) {
    setStored(state);
  }
  // One controller per conversation: replaced by New conversation, aborted when the
  // customer changes or the app unmounts.
  const controllerRef = useRef<OwnedController | null>(null);

  useEffect(() => {
    const ref = controllerRef;
    return () => {
      // Only this customer's controller. React runs this cleanup after the next commit, and
      // a click can land in between: right after sign-in, New conversation can make the new
      // customer's controller before the cleanup from before sign-in (customer null) runs.
      if (ref.current?.customerId === customerId) {
        ref.current.controller.abort();
        ref.current = null;
      }
    };
  }, [customerId]);

  /** The signal of the signed-in customer's conversation, if one was started. */
  const currentSignal = useCallback(
    (): AbortSignal | undefined =>
      controllerRef.current?.customerId === customerId ? controllerRef.current.controller.signal : undefined,
    [customerId],
  );

  // An update only ever changes this customer's state. One that lands after the customer
  // changed (between the commit and the abort in the effect cleanup) is dropped, so it can
  // neither bring the old customer's state back nor wipe a kept draft.
  const update = useCallback(
    (change: (previous: SessionState) => SessionState): void => {
      setStored((previous) => (previous.customerId === customerId ? change(previous) : previous));
    },
    [customerId],
  );

  const start = useCallback(async (): Promise<void> => {
    if (customerId === null) {
      return;
    }
    controllerRef.current?.controller.abort();
    const controller = new AbortController();
    controllerRef.current = { customerId, controller };
    const signal = controller.signal;
    update((previous) => ({ ...initialState(customerId), draft: previous.draft, starting: true }));
    try {
      const conversation = await agentApi.startConversation();
      if (!signal.aborted) {
        update((previous) => ({ ...previous, conversation, starting: false }));
      }
    } catch (error: unknown) {
      if (!signal.aborted) {
        update((previous) => ({ ...previous, starting: false, error: errorMessage(error) }));
      }
    }
  }, [customerId, update]);

  const loadTranscript = useCallback(
    async (conversationId: number, signal: AbortSignal): Promise<void> => {
      try {
        const transcript = await agentApi.getTranscript(conversationId);
        if (!signal.aborted) {
          update((previous) => ({ ...previous, transcript, pending: null, unconfirmed: [] }));
        }
      } catch (error: unknown) {
        if (!signal.aborted) {
          update((previous) => ({
            ...previous,
            pending: null,
            unconfirmed: previous.pending === null ? previous.unconfirmed : [...previous.unconfirmed, previous.pending],
            error: previous.error ?? `The trace could not be loaded. ${errorMessage(error)}`,
          }));
        }
      }
    },
    [update],
  );

  const { conversation, transcript, draft, unconfirmed } = state;

  const sendDraft = useCallback(async (): Promise<void> => {
    const signal = currentSignal();
    const text = draft.trim();
    if (conversation === null || signal === undefined || text === "") {
      return;
    }
    // Turns not yet read back are not in the transcript, but they did happen.
    const turnIndex = userMessageCount(transcript) + unconfirmed.length;
    update((previous) => ({
      ...previous,
      draft: "",
      pending: { text, turnIndex, steps: [], reply: null },
      streaming: true,
      error: null,
    }));

    let failure: unknown = null;
    try {
      await agentApi.streamMessage(
        conversation.id,
        text,
        (event) => {
          if (!signal.aborted) {
            update((previous) => applyEvent(previous, event, turnIndex));
          }
        },
        signal,
      );
    } catch (error: unknown) {
      if (signal.aborted) {
        return;
      }
      failure = error;
    }

    // An ApiError with a status other than 200 means the request was refused before any
    // stream began, so nothing was saved: drop the pending turn and give the text back.
    if (failure instanceof ApiError && failure.status !== 200) {
      const ended = failure.code === "conversation_ended";
      update((previous) => ({
        ...previous,
        pending: null,
        streaming: false,
        error: errorMessage(failure),
        ended: previous.ended || ended,
        draft: previous.draft === "" ? text : previous.draft,
      }));
      return;
    }
    if (failure !== null) {
      update((previous) => ({ ...previous, error: errorMessage(failure) }));
    }
    // Reply, error event or a cut stream: the transcript holds what was actually saved,
    // with each tool's full output, so the trace is built from it.
    await loadTranscript(conversation.id, signal);
    if (!signal.aborted) {
      update((previous) => ({ ...previous, streaming: false, turnsFinished: previous.turnsFinished + 1 }));
    }
  }, [conversation, transcript, draft, unconfirmed, update, loadTranscript, currentSignal]);

  const setDraft = useCallback((next: string) => update((previous) => ({ ...previous, draft: next })), [update]);

  const finish = useCallback(async (): Promise<void> => {
    const signal = currentSignal();
    if (conversation === null || signal === undefined) {
      return;
    }
    update((previous) => ({ ...previous, end: { phase: "saving" } }));
    try {
      const result = await agentApi.endConversation(conversation.id);
      if (!signal.aborted) {
        update((previous) => ({ ...previous, ended: true, end: { phase: "done", result } }));
      }
    } catch (error: unknown) {
      if (!signal.aborted) {
        update((previous) => ({ ...previous, end: { phase: "failed", message: errorMessage(error) } }));
      }
    }
  }, [conversation, update, currentSignal]);

  // While a ticket is open, re-read the transcript for human replies and for the ticket
  // closing. Polling stops when the conversation is open again or the customer changes.
  const conversationId = conversation?.id;
  const escalated = transcript?.status === "escalated";
  useEffect(() => {
    if (conversationId === undefined || !escalated) {
      return;
    }
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;

    async function poll(id: number): Promise<void> {
      try {
        const next = await agentApi.getTranscript(id);
        if (!controller.signal.aborted) {
          // Not while a turn streams: the transcript would already hold the pending message
          // and show it twice. The turn reloads the transcript when it ends.
          update((previous) =>
            previous.streaming
              ? previous
              : { ...previous, transcript: next, pending: null, unconfirmed: [], pollError: null },
          );
        }
      } catch (error: unknown) {
        if (!controller.signal.aborted) {
          update((previous) => ({
            ...previous,
            pollError: `Could not check for replies from the support team. ${errorMessage(error)}`,
          }));
        }
      }
      if (!controller.signal.aborted) {
        timer = setTimeout(() => void poll(id), ESCALATED_POLL_MS);
      }
    }

    timer = setTimeout(() => void poll(conversationId), ESCALATED_POLL_MS);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [conversationId, escalated, update]);

  return { ...state, draftKept: state.keptDraft !== null, start, sendDraft, setDraft, finish };
}
