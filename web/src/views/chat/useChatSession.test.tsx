// The chat session's request cancelling, at the hook level, where React's commit order can
// be pinned down without timing.

import { render, screen, waitFor } from "@testing-library/react";
import { useLayoutEffect, useRef } from "react";
import { beforeEach, describe, expect, it } from "vitest";
import { CONVERSATION_ID, CUSTOMER_ID, type FakeApi, createFakeApi } from "../../test/fixtures.ts";
import { useChatSession } from "./useChatSession.ts";

let api: FakeApi;

beforeEach(() => {
  api = createFakeApi();
});

/** Starts a conversation in a layout effect as soon as a customer is signed in. Layout
 * effects run in the commit, before the passive effects' cleanups, which is where a click
 * lands when it comes right after sign-in renders the Chat view. */
function StartOnSignIn({ customerId }: { customerId: number | null }) {
  const session = useChatSession(customerId, false);
  const { start } = session;
  const started = useRef(false);
  useLayoutEffect(() => {
    if (customerId !== null && !started.current) {
      started.current = true;
      void start();
    }
  }, [customerId, start]);
  return (
    <p>
      {session.starting ? "starting" : "idle"} {session.conversation?.id ?? "none"}
    </p>
  );
}

describe("useChatSession", () => {
  it("keeps a conversation started right after sign-in", async () => {
    const { rerender } = render(<StartOnSignIn customerId={null} />);
    rerender(<StartOnSignIn customerId={CUSTOMER_ID} />);

    await waitFor(() => expect(screen.getByText(`idle ${CONVERSATION_ID}`)).toBeTruthy());
    expect(api.callsTo("POST", "agent", "/conversations")).toHaveLength(1);
  });
});
