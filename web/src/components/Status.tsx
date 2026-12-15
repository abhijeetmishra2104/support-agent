import type { ReactNode } from "react";

/** Shown while a view's first request is in flight. */
export function Loading({ children }: { children: ReactNode }) {
  return (
    <p className="status status-loading" role="status">
      {children}
    </p>
  );
}

/** Shown when a request succeeded but there is nothing to list. */
export function Empty({ children }: { children: ReactNode }) {
  return <p className="status status-empty">{children}</p>;
}

interface ErrorMessageProps {
  message: string;
  onRetry?: (() => void) | undefined;
}

/** Shown when a request failed. Announced at once, so a failure is never a silent blank. */
export function ErrorMessage({ message, onRetry }: ErrorMessageProps) {
  return (
    <div className="status status-error" role="alert">
      <p>{message}</p>
      {onRetry !== undefined && (
        <button type="button" onClick={onRetry}>
          Try again
        </button>
      )}
    </div>
  );
}
