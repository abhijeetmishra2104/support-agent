import { Component, type ErrorInfo, type ReactNode } from "react";

interface ViewErrorBoundaryProps {
  /** When this changes (another view or customer was picked), the failed view is retried. */
  resetKey: string;
  children: ReactNode;
}

interface ViewErrorBoundaryState {
  failed: boolean;
}

/**
 * Catches an error thrown while a view renders, so one bad response shows a message inside
 * the page instead of unmounting the whole app: the top bar and tabs stay usable. A class,
 * because React offers error boundaries only as class components.
 */
export class ViewErrorBoundary extends Component<ViewErrorBoundaryProps, ViewErrorBoundaryState> {
  override state: ViewErrorBoundaryState = { failed: false };

  static getDerivedStateFromError(): ViewErrorBoundaryState {
    return { failed: true };
  }

  override componentDidCatch(error: Error, info: ErrorInfo): void {
    // Kept for whoever opens the console; the message on screen stays generic.
    console.error("A view failed to render", error, info.componentStack);
  }

  override componentDidUpdate(previous: ViewErrorBoundaryProps): void {
    if (this.state.failed && previous.resetKey !== this.props.resetKey) {
      this.setState({ failed: false });
    }
  }

  override render(): ReactNode {
    if (this.state.failed) {
      return (
        <div className="status status-error" role="alert">
          <p>This view could not be shown. Pick another view or customer, or reload the page.</p>
        </div>
      );
    }
    return this.props.children;
  }
}
