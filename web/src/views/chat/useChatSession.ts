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

interface SessionState {
  /** The customer this state belongs to. State for another customer is never shown. */
  customerId: number;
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
}

function initialState(customerId: number): SessionState {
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
  };
}

export interface ChatSession extends SessionState {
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
 * The chat with the agent for the selected customer. It lives in App rather than in the Chat
 * view, so the thread survives a visit to the Console (where a person may answer the
 * ticket) and keeps polling for that answer meanwhile.
 *
 * When the customer changes, the stored state is discarded and the in-flight request is
 * aborted in the same commit, so coming back to a customer is a fresh start and nothing is
 * left streaming. A response that still arrives is dropped by the `signal.aborted` checks.
 */
export function useChatSession(customerId: number): ChatSession {
  const [stored, setStored] = useState<SessionState>(() => initialState(customerId));
  // Reset while rendering rather than in an effect: React re-renders before committing, so
  // the reset lands in the same commit as the effect cleanup below that aborts the
  // controller. Merely hiding the old state would bring it back on returning to the customer.
  if (stored.customerId !== customerId) {
    setStored(initialState(customerId));
  }
  const state = stored.customerId === customerId ? stored : initialState(customerId);
  // One controller per conversation: replaced by New conversation, aborted when the
  // customer changes or the app unmounts.
  const controllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const ref = controllerRef;
    return () => {
      ref.current?.abort();
      ref.current = null;
    };
  }, [customerId]);

  // Every update starts from this customer's state, so a leftover from the previous
  // customer is never carried forward.
  const update = useCallback(
    (change: (previous: SessionState) => SessionState): void => {
      setStored((previous) => change(previous.customerId === customerId ? previous : initialState(customerId)));
    },
    [customerId],
  );

  const start = useCallback(async (): Promise<void> => {
    controllerRef.current?.abort();
    const controller = new AbortController();
    controllerRef.current = controller;
    const signal = controller.signal;
    update((previous) => ({ ...initialState(customerId), draft: previous.draft, starting: true }));
    try {
      const conversation = await agentApi.startConversation(customerId);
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
    const signal = controllerRef.current?.signal;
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
  }, [conversation, transcript, draft, unconfirmed, update, loadTranscript]);

  const setDraft = useCallback((next: string) => update((previous) => ({ ...previous, draft: next })), [update]);

  const finish = useCallback(async (): Promise<void> => {
    const signal = controllerRef.current?.signal;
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
  }, [conversation, update]);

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

  return { ...state, start, sendDraft, setDraft, finish };
}
