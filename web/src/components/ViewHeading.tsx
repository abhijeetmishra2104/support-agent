import { useEffect, useRef, type ReactNode } from "react";

interface ViewHeadingProps {
  children: ReactNode;
  /** Move focus here on mount: true after the user switches views, false on first load. */
  focusOnMount: boolean;
}

/** The view's main heading. Focus lands here on a view switch, so keyboard and screen
 * reader users start at the top of the new view instead of on the tab they pressed. */
export function ViewHeading({ children, focusOnMount }: ViewHeadingProps) {
  const ref = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    if (focusOnMount) {
      ref.current?.focus();
    }
  }, [focusOnMount]);
  return (
    <h1 ref={ref} id="view-heading" tabIndex={-1} className="view-heading">
      {children}
    </h1>
  );
}
