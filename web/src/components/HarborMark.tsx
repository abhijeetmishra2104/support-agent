import type { JSX } from "react";

// The mark's geometry, shared with web/public/favicon.svg (which repeats it by hand, since
// a static file cannot import) and pinned by the brand tests.
export const MARK_VIEWBOX = "0 0 32 32";
export const MARK_LINE_PATH = "M12 14Q16 19 20 14";

export interface HarborMarkProps {
  /** True where the mark stands for the brand on its own: it is then an image named
   * "Harbor". False where the word "Harbor" sits next to it: it is then hidden. */
  labelled: boolean;
  className?: string;
}

/**
 * The Harbor mark: an abstract "H" of two posts (the quay) joined by a curved mooring
 * line. Drawn inline, so it needs no request and no change to the content security
 * policy. The line is drawn first so the posts cover its rounded ends.
 */
export function HarborMark({ labelled, className }: HarborMarkProps): JSX.Element {
  return (
    <svg
      className={className === undefined ? "harbor-mark" : `harbor-mark ${className}`}
      viewBox={MARK_VIEWBOX}
      width="32"
      height="32"
      focusable="false"
      role={labelled ? "img" : undefined}
      aria-label={labelled ? "Harbor" : undefined}
      aria-hidden={labelled ? undefined : "true"}
    >
      <path className="harbor-mark-line" d={MARK_LINE_PATH} fill="none" strokeWidth="3" />
      <rect className="harbor-mark-post" x="7" y="5" width="5" height="22" rx="1.5" fill="currentColor" />
      <rect className="harbor-mark-post" x="20" y="5" width="5" height="22" rx="1.5" fill="currentColor" />
    </svg>
  );
}
