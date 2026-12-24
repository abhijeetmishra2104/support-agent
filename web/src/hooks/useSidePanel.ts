import { useCallback, useRef, useState } from "react";

/** The one side panel's element id, for the openers' aria-controls. */
export const SIDE_PANEL_ID = "side-panel";

/** What the side panel can show: one reply's steps, the customer's orders or the usage
 * figures. Only one at a time. */
export type PanelContent =
  | { kind: "steps"; conversationId: number; turnIndex: number }
  | { kind: "orders" }
  | { kind: "usage" };

export function samePanelContent(a: PanelContent, b: PanelContent): boolean {
  if (a.kind === "steps" && b.kind === "steps") {
    return a.conversationId === b.conversationId && a.turnIndex === b.turnIndex;
  }
  return a.kind === b.kind;
}

export interface SidePanelControl {
  /** Kept after closing, so the panel can slide out with its content still in it. */
  content: PanelContent | null;
  open: boolean;
  /** True while the panel is open on exactly this content. */
  isShowing: (content: PanelContent) => boolean;
  /** Opens the panel on `content` (replacing what it showed), or closes it when it already
   * shows that content. `opener` gets focus back when the panel closes. */
  toggle: (content: PanelContent, opener: HTMLElement) => void;
  close: () => void;
}

interface PanelState {
  resetKey: string;
  content: PanelContent | null;
  open: boolean;
}

/** Focus goes back to the opener only if it was in the panel (or nowhere): pressing Escape
 * while typing in the composer must not pull the caret away. */
function returnFocus(opener: HTMLElement | null): void {
  const active = document.activeElement;
  const panel = document.getElementById(SIDE_PANEL_ID);
  const inPanel = active !== null && panel !== null && panel.contains(active);
  if (!inPanel && active !== null && active !== document.body) {
    return;
  }
  if (opener !== null && opener.isConnected) {
    opener.focus();
    return;
  }
  document.getElementById("view-heading")?.focus();
}

/**
 * The side panel's state, held by App so the top bar's buttons and the views' pills share
 * it. It starts closed and closes again whenever `resetKey` changes (another view, role or
 * account), so a view always loads without a panel.
 */
export function useSidePanel(resetKey: string): SidePanelControl {
  const [stored, setStored] = useState<PanelState>({ resetKey, content: null, open: false });
  // Reset while rendering rather than in an effect, like the chat session: the stale
  // panel is never committed for the new view.
  const state = stored.resetKey === resetKey ? stored : { resetKey, content: null, open: false };
  if (state !== stored) {
    setStored(state);
  }
  const openerRef = useRef<HTMLElement | null>(null);
  const { content, open } = state;

  const close = useCallback(() => {
    setStored((current) => (current.open ? { ...current, open: false } : current));
    returnFocus(openerRef.current);
  }, []);

  const isShowing = useCallback(
    (candidate: PanelContent) => open && content !== null && samePanelContent(content, candidate),
    [open, content],
  );

  const toggle = useCallback(
    (next: PanelContent, opener: HTMLElement) => {
      if (isShowing(next)) {
        close();
        return;
      }
      openerRef.current = opener;
      setStored((current) => ({ ...current, content: next, open: true }));
    },
    [isShowing, close],
  );

  return { content, open, isShowing, toggle, close };
}
