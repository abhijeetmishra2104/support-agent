import { cleanup } from "@testing-library/react";
import { afterEach, vi } from "vitest";

// Each test starts from an empty document, real timers, the real fetch and no hash, so
// no test sees another's fake server, clock or view.
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  // Files that run under the node environment (the lint test) have no window.
  if (typeof window !== "undefined") {
    window.location.hash = "";
  }
});
