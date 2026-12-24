import type { JSX } from "react";

// The mark's geometry, shared with web/public/favicon.svg (which repeats it by hand, since
// a static file cannot import) and pinned by the brand tests.
export const MARK_VIEWBOX = "0 0 32 32";
export const MARK_LINE_PATH = "M13 18.5Q16 22 19 18.5";

export interface HarborMarkProps {
  /** True where the mark stands for the brand on its own: it is then an image named
   * "Harbor". False where the word "Harbor" sits next to it: it is then hidden. */
  labelled: boolean;
  className?: string;
}

/**
 * The Harbor mark: a rounded green tile holding an abstract "H" of two posts (the quay)
 * joined low by a curved mooring line. Drawn inline, so it needs no request and no change
 * to the content security policy. The tile is part of the drawing rather than a CSS
 * background, so it survives forced colours; the line is drawn before the posts so they
 * cover its rounded ends.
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
      <rect className="harbor-mark-tile" width="32" height="32" rx="9" />
      <path className="harbor-mark-line" d={MARK_LINE_PATH} fill="none" strokeWidth="2.5" />
      <rect className="harbor-mark-post" x="9.5" y="8" width="3.5" height="16" rx="1.4" />
      <rect className="harbor-mark-post" x="19" y="8" width="3.5" height="16" rx="1.4" />
    </svg>
  );
}
