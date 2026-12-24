// Feature 21: the top bar on every screen. The mark and the word Harbor on the left, the
// three views as a segmented control in the middle, and on the right the view's own
// actions, the signed-in person as initials (their name kept for assistive technology) and
// Sign out. The views keep their headings for focus and screen readers, visually hidden.

import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import indexHtml from "../../index.html?raw";
import {
  CUSTOMER_ACCOUNT,
  STAFF_ACCOUNT,
  createFakeApi,
  renderApp,
  selectView,
  startConversation,
} from "../test/fixtures.ts";

function banner(): HTMLElement {
  return screen.getByRole("banner");
}

function nav(): HTMLElement {
  return screen.getByRole("navigation", { name: "Views" });
}

async function renderSignedIn(hash: string): Promise<ReturnType<typeof renderApp>> {
  createFakeApi();
  const rendered = renderApp(hash);
  await within(banner()).findByRole("button", { name: /sign out/i });
  return rendered;
}

function isHidden(element: Element): boolean {
  return element.closest('[aria-hidden="true"]') !== null;
}

describe("the segmented control", () => {
  it("lists Chat, Memory and Console, in that order", async () => {
    await renderSignedIn("#/chat");
    const names = within(nav())
      .getAllByRole("button")
      .map((button) => button.textContent.trim());
    expect(names).toEqual(["Chat", "Memory", "Console"]);
  });

  it.each([
    ["#/chat", "Chat"],
    ["#/memory", "Memory"],
    ["#/console", "Console"],
  ])("marks only the current view on %s with aria-current", async (hash, current) => {
    await renderSignedIn(hash);
    for (const button of within(nav()).getAllByRole("button")) {
      const expected = button.textContent.trim() === current ? "page" : null;
      expect(button.getAttribute("aria-current"), button.textContent).toBe(expected);
    }
  });

  it("follows the view when another is picked", async () => {
    const { user } = await renderSignedIn("#/chat");
    await selectView(user, "Console");
    expect(within(nav()).getByRole("button", { name: "Console" }).getAttribute("aria-current")).toBe("page");
    expect(within(nav()).getByRole("button", { name: "Chat" }).getAttribute("aria-current")).toBeNull();
    expect(window.location.hash).toBe("#/console");
  });
});

describe("the brand", () => {
  it.each(["#/chat", "#/memory", "#/console"])("shows the word Harbor beside a hidden mark on %s", async (hash) => {
    await renderSignedIn(hash);
    expect(within(banner()).getByText("Harbor")).toBeTruthy();
    const mark = banner().querySelector("svg");
    expect(mark?.getAttribute("aria-hidden")).toBe("true");
    expect(within(banner()).queryAllByRole("img")).toHaveLength(0);
  });

  it("keeps the document titled Harbor support", () => {
    expect(/<title>([\s\S]*?)<\/title>/i.exec(indexHtml)?.[1]?.trim()).toBe("Harbor support");
  });
});

describe("the signed-in person", () => {
  it("shows the customer's initials, hidden from assistive technology", async () => {
    await renderSignedIn("#/chat");
    const initials = within(banner()).getByText("AL");
    expect(isHidden(initials)).toBe(true);
  });

  it("keeps the customer's full name for assistive technology", async () => {
    await renderSignedIn("#/chat");
    const name = within(banner()).getByText(CUSTOMER_ACCOUNT.name);
    expect(isHidden(name)).toBe(false);
    expect(banner().textContent).toMatch(/Signed in as\s*Ada Lovelace/);
  });

  it("shows the staff member's initials and says they are staff", async () => {
    await renderSignedIn("#/console");
    expect(isHidden(within(banner()).getByText("SS"))).toBe(true);
    expect(within(banner()).getByText(STAFF_ACCOUNT.name)).toBeTruthy();
    expect(banner().textContent).toContain(`${STAFF_ACCOUNT.name} (staff)`);
  });

  it("shows no initials or name when nobody is signed in", async () => {
    createFakeApi({ signedIn: { customer: null, staff: null } });
    renderApp("#/chat");
    await screen.findByLabelText(/^email/i);
    expect(within(banner()).queryByText("AL")).toBeNull();
    expect(within(banner()).queryByText(CUSTOMER_ACCOUNT.name)).toBeNull();
    expect(within(banner()).queryByRole("button", { name: /sign out/i })).toBeNull();
  });
});

describe("view actions", () => {
  it("puts New conversation and Orders in the top bar on Chat, and the conversation number once started", async () => {
    const { user } = await renderSignedIn("#/chat");
    expect(within(banner()).getByRole("button", { name: /new conversation/i })).toBeTruthy();
    expect(within(banner()).getByRole("button", { name: "Orders" })).toBeTruthy();
    expect(within(banner()).queryByRole("button", { name: "Usage" })).toBeNull();
    await startConversation(user);
    expect(within(banner()).getByRole("button", { name: /end conversation/i })).toBeTruthy();
    expect(within(banner()).getByText("Conversation #42")).toBeTruthy();
  });

  it("puts Usage in the top bar on the Console", async () => {
    await renderSignedIn("#/console");
    expect(within(banner()).getByRole("button", { name: "Usage" })).toBeTruthy();
    expect(within(banner()).queryByRole("button", { name: "Orders" })).toBeNull();
    expect(within(banner()).queryByRole("button", { name: /new conversation/i })).toBeNull();
  });

  it("has no view actions on Memory", async () => {
    await renderSignedIn("#/memory");
    for (const name of [/new conversation/i, /end conversation/i, /^orders$/i, /^usage$/i]) {
      expect(within(banner()).queryByRole("button", { name })).toBeNull();
    }
  });

  it.each(["#/chat", "#/console"])("has no view actions on the sign-in page for %s", async (hash) => {
    createFakeApi({ signedIn: { customer: null, staff: null } });
    renderApp(hash);
    await screen.findByLabelText(/^email/i);
    for (const name of [/new conversation/i, /end conversation/i, /^orders$/i, /^usage$/i]) {
      expect(within(banner()).queryByRole("button", { name })).toBeNull();
    }
  });
});

describe("view headings", () => {
  it.each([
    ["#/chat", "Chat"],
    ["#/memory", "Memory"],
    ["#/console", "Console"],
  ])("keeps the %s heading for screen readers but hides it visually", async (hash, name) => {
    await renderSignedIn(hash);
    const heading = screen.getByRole("heading", { level: 1, name });
    expect(heading.classList.contains("visually-hidden")).toBe(true);
  });

  it("moves focus to the hidden heading on a view switch", async () => {
    const { user } = await renderSignedIn("#/chat");
    await selectView(user, "Memory");
    const heading = screen.getByRole("heading", { level: 1, name: "Memory" });
    await waitFor(() => expect(document.activeElement).toBe(heading));
  });

  it("keeps the sign-in heading visible", async () => {
    createFakeApi({ signedIn: { customer: null, staff: null } });
    renderApp("#/chat");
    const heading = await screen.findByRole("heading", { level: 1, name: "Help with your orders, any time" });
    expect(heading.classList.contains("visually-hidden")).toBe(false);
  });
});
