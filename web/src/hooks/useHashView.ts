import { useCallback, useSyncExternalStore } from "react";

export type View = "chat" | "console" | "memory";

export const VIEWS: readonly View[] = ["chat", "memory", "console"];
const DEFAULT_VIEW: View = "chat";

export function viewFromHash(hash: string): View {
  const name = /^#\/([a-z]+)\/?$/.exec(hash)?.[1];
  return VIEWS.find((view) => view === name) ?? DEFAULT_VIEW;
}

function subscribe(onChange: () => void): () => void {
  window.addEventListener("hashchange", onChange);
  return () => window.removeEventListener("hashchange", onChange);
}

function currentHash(): string {
  return window.location.hash;
}

/** The view named in the URL hash (#/chat, #/console, #/memory), and a way to change it.
 * The hash keeps the view across reloads and makes the back button work without a router. */
export function useHashView(): [View, (view: View) => void] {
  const hash = useSyncExternalStore(subscribe, currentHash);
  const navigate = useCallback((view: View) => {
    window.location.hash = `#/${view}`;
  }, []);
  return [viewFromHash(hash), navigate];
}
