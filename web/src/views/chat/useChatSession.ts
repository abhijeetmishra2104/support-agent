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
  conversation: Conversation | null;
  starting: boolean;
  transcript: Transcript | null;
  pending: PendingTurn | null;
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
}

const INITIAL: SessionState = {
  conversation: null,
  starting: false,
  transcript: null,
  pending: null,
  streaming: false,
  memories: new Map(),
  error: null,
  pollError: null,
  ended: false,
  end: { phase: "idle" },
};

export interface ChatSession extends SessionState {
  start: () => Promise<void>;
  /** Resolves false when the agent refused the message before streaming (unreachable,
   * conversation ended, invalid), so the caller can give the text back to the composer. */
  send: (text: string) => Promise<boolean>;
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
 * One chat with the agent for one customer. The component using it is keyed by customer,
 * so a customer change unmounts it: the in-flight request is aborted and any response that
 * still arrives is dropped by the `signal.aborted` checks.
 */
export function useChatSession(customerId: number, onTurnFinished: () => void): ChatSession {
  const [state, setState] = useState<SessionState>(INITIAL);
  // One controller per conversation: replaced by New conversation, aborted on unmount.
  const controllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const ref = controllerRef;
    return () => ref.current?.abort();
  }, []);

  const renew = useCallback((): AbortSignal => {
    controllerRef.current?.abort();
    const controller = new AbortController();
    controllerRef.current = controller;
    return controller.signal;
  }, []);

  const start = useCallback(async (): Promise<void> => {
    const signal = renew();
    setState({ ...INITIAL, memories: new Map(), starting: true });
    try {
      const conversation = await agentApi.startConversation(customerId);
      if (!signal.aborted) {
        setState((previous) => ({ ...previous, conversation, starting: false }));
      }
    } catch (error: unknown) {
      if (!signal.aborted) {
        setState((previous) => ({ ...previous, starting: false, error: errorMessage(error) }));
      }
    }
  }, [customerId, renew]);

  const loadTranscript = useCallback(async (conversationId: number, signal: AbortSignal): Promise<void> => {
    try {
      const transcript = await agentApi.getTranscript(conversationId);
      if (!signal.aborted) {
        setState((previous) => ({ ...previous, transcript, pending: null }));
      }
    } catch (error: unknown) {
      if (!signal.aborted) {
        setState((previous) => ({
          ...previous,
          error: previous.error ?? `The trace could not be loaded. ${errorMessage(error)}`,
        }));
      }
    }
  }, []);

  const conversation = state.conversation;
  const transcript = state.transcript;

  const send = useCallback(
    async (text: string): Promise<boolean> => {
      const signal = controllerRef.current?.signal;
      if (conversation === null || signal === undefined) {
        return false;
      }
      const turnIndex = userMessageCount(transcript);
      setState((previous) => ({
        ...previous,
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
              setState((previous) => applyEvent(previous, event, turnIndex));
            }
          },
          signal,
        );
      } catch (error: unknown) {
        if (signal.aborted) {
          return true;
        }
        failure = error;
      }

      // An ApiError with a status other than 200 means the request was refused before any
      // stream began, so nothing was saved: drop the pending turn.
      if (failure instanceof ApiError && failure.status !== 200) {
        const ended = failure.code === "conversation_ended";
        setState((previous) => ({
          ...previous,
          pending: null,
          streaming: false,
          error: errorMessage(failure),
          ended: previous.ended || ended,
        }));
        return false;
      }
      if (failure !== null) {
        setState((previous) => ({ ...previous, error: errorMessage(failure) }));
      }
      // Reply, error event or a cut stream: the transcript holds what was actually saved,
      // with each tool's full output, so the trace is built from it.
      await loadTranscript(conversation.id, signal);
      if (!signal.aborted) {
        setState((previous) => ({ ...previous, streaming: false }));
        onTurnFinished();
      }
      return true;
    },
    [conversation, transcript, loadTranscript, onTurnFinished],
  );

  const finish = useCallback(async (): Promise<void> => {
    const signal = controllerRef.current?.signal;
    if (conversation === null || signal === undefined) {
      return;
    }
    setState((previous) => ({ ...previous, end: { phase: "saving" } }));
    try {
      const result = await agentApi.endConversation(conversation.id);
      if (!signal.aborted) {
        setState((previous) => ({ ...previous, ended: true, end: { phase: "done", result } }));
      }
    } catch (error: unknown) {
      if (!signal.aborted) {
        setState((previous) => ({ ...previous, end: { phase: "failed", message: errorMessage(error) } }));
      }
    }
  }, [conversation]);

  // While a ticket is open, re-read the transcript for human replies and for the ticket
  // closing. Polling stops when the conversation is open again or the session goes away.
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
          setState((previous) =>
            previous.streaming ? previous : { ...previous, transcript: next, pending: null, pollError: null },
          );
        }
      } catch (error: unknown) {
        if (!controller.signal.aborted) {
          setState((previous) => ({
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
  }, [conversationId, escalated]);

  return { ...state, start, send, finish };
}
