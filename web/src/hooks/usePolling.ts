import { useCallback, useEffect, useRef, useState } from "react";

export interface PollResult<T> {
  /** The latest data for the current key, kept while a refresh is in flight. */
  data: T | undefined;
  /** The last failure for the current key; cleared by the next success. */
  error: unknown;
  /** True until the first answer (data or error) for the current key arrives. */
  loading: boolean;
  /** Load again now, without waiting for the next tick. */
  refresh: () => void;
}

interface Snapshot<T> {
  key: string;
  data: T | undefined;
  error: unknown;
  settled: boolean;
}

/**
 * Calls `load` now and then every `intervalMs` (or once, when it is null), restarting
 * whenever `key` changes. The next call is scheduled only after the previous one settles,
 * so slow responses never pile up. Setting `intervalMs` to null later stops polling without
 * one more call (a closed ticket has nothing left to change); `refresh` still loads once.
 * Stopping is one-way: setting a number again does not restart polling until `key` changes
 * or `refresh` is called, because the stopped loop has no timer left to pick it up.
 * A response that arrives after the key changed or the component unmounted is dropped, so a
 * previous customer's data never shows for the next.
 */
export function usePolling<T>(
  load: (signal: AbortSignal) => Promise<T>,
  intervalMs: number | null,
  key: string = "",
): PollResult<T> {
  const [snapshot, setSnapshot] = useState<Snapshot<T>>({
    key,
    data: undefined,
    error: null,
    settled: false,
  });
  const [tick, setTick] = useState(0);
  // The latest `load`, so an inline function does not restart polling on every render.
  const loadRef = useRef(load);
  // Read when each call is due rather than listed as an effect dependency: a change would
  // restart the effect, and restarting loads at once.
  const intervalRef = useRef(intervalMs);
  useEffect(() => {
    loadRef.current = load;
    intervalRef.current = intervalMs;
  });

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;

    async function run(): Promise<void> {
      try {
        const data = await loadRef.current(controller.signal);
        if (!controller.signal.aborted) {
          setSnapshot({ key, data, error: null, settled: true });
        }
      } catch (error: unknown) {
        if (!controller.signal.aborted) {
          setSnapshot((previous) => ({
            key,
            data: previous.key === key ? previous.data : undefined,
            error,
            settled: true,
          }));
        }
      }
      const interval = intervalRef.current;
      if (!controller.signal.aborted && interval !== null) {
        timer = setTimeout(() => {
          if (intervalRef.current !== null) {
            void run();
          }
        }, interval);
      }
    }

    void run();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [key, tick]);

  const refresh = useCallback(() => setTick((value) => value + 1), []);
  const current = snapshot.key === key;
  return {
    data: current ? snapshot.data : undefined,
    error: current ? snapshot.error : null,
    loading: !current || !snapshot.settled,
    refresh,
  };
}
