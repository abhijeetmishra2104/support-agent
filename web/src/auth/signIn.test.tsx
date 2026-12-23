// Sign-in, sign-out and session expiry: the customer page gates Chat and Memory, the staff
// page gates the Console, and an expired session brings back sign-in without losing the
// message being written.

import { screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { DEMO_CUSTOMERS, DEMO_STAFF } from "../views/signin/demoAccounts.ts";
import {
  CONVERSATION_ID,
  CUSTOMER_ACCOUNT,
  CUSTOMER_ID,
  INVALID_CREDENTIALS,
  OTHER_CUSTOMER_ACCOUNT,
  STAFF_ACCOUNT,
  type FakeApi,
  composer,
  createFakeApi,
  findAlert,
  jsonResponse,
  mainRegion,
  memory,
  memoryList,
  renderApp,
  selectView,
  sendMessage,
  signIn,
  signOut,
  startConversation,
  ticket,
  ticketSummary,
} from "../test/fixtures.ts";

const MESSAGES = `/conversations/${CONVERSATION_ID}/messages`;
const DRAFT = "Where is my order 1002? It was due yesterday.";

let api: FakeApi;

function banner(): HTMLElement {
  return screen.getByRole("banner");
}

async function findSignInHeading(name: "Sign in" | "Staff sign-in"): Promise<HTMLElement> {
  return screen.findByRole("heading", { level: 1, name });
}

describe("the customer sign-in page", () => {
  beforeEach(() => {
    api = createFakeApi({ signedIn: { customer: null, staff: null } });
  });

  it.each(["#/chat", "#/memory"])("is shown on %s without a customer session", async (hash) => {
    renderApp(hash);
    await findSignInHeading("Sign in");
    expect(screen.getByLabelText<HTMLInputElement>(/^email/i).type).toBe("email");
    expect(screen.getByLabelText<HTMLInputElement>(/^password/i).type).toBe("password");
    expect(api.callsTo("POST", "agent", "/conversations")).toHaveLength(0);
    expect(api.calls.some((call) => call.path.startsWith("/customers/"))).toBe(false);
  });

  it("lists every demo customer with the email and password to use", async () => {
    renderApp("#/chat");
    await findSignInHeading("Sign in");
    const text = mainRegion().textContent;
    expect(DEMO_CUSTOMERS).toHaveLength(4);
    for (const account of DEMO_CUSTOMERS) {
      expect(text).toContain(account.name);
      expect(text).toContain(account.email);
      expect(text).toContain(account.password);
    }
    expect(text).toContain("uma.patel.1@example.com");
    expect(text).toContain("demo-customer-pass");
  });

  it("fills in the form from a demo account without signing in", async () => {
    const { user } = renderApp("#/chat");
    await findSignInHeading("Sign in");
    const [first] = DEMO_CUSTOMERS;
    if (first === undefined) {
      throw new Error("no demo customers");
    }
    await user.click(screen.getByRole("button", { name: `Use ${first.name}` }));
    expect(screen.getByLabelText<HTMLInputElement>(/^email/i).value).toBe(first.email);
    expect(screen.getByLabelText<HTMLInputElement>(/^password/i).value).toBe(first.password);
    expect(api.callsTo("POST", "agent", "/auth/login")).toHaveLength(0);
  });

  it("signs in and shows the chat with the customer's name in the top bar", async () => {
    const { user } = renderApp("#/chat");
    await findSignInHeading("Sign in");
    await signIn(user, CUSTOMER_ACCOUNT);

    expect(await screen.findByRole("heading", { level: 1, name: "Chat" })).toBeTruthy();
    expect(within(banner()).getByText(CUSTOMER_ACCOUNT.name)).toBeTruthy();
    expect(within(banner()).getByRole("button", { name: /sign out/i })).toBeTruthy();
    expect(api.callsTo("POST", "agent", "/auth/login")[0]?.body).toEqual({
      email: CUSTOMER_ACCOUNT.email,
      password: CUSTOMER_ACCOUNT.password,
    });
    await startConversation(user);
    expect(api.callsTo("POST", "agent", "/conversations")[0]?.body).toEqual({});
  });

  it("shows the server's message for a wrong email or password and stays on sign-in", async () => {
    const { user } = renderApp("#/chat");
    await findSignInHeading("Sign in");
    await signIn(user, { email: CUSTOMER_ACCOUNT.email, password: "not-the-password" });

    await findAlert(mainRegion(), new RegExp(INVALID_CREDENTIALS.message));
    expect(screen.getByRole("heading", { level: 1, name: "Sign in" })).toBeTruthy();
    expect(within(banner()).queryByRole("button", { name: /sign out/i })).toBeNull();
  });

  it("never shows the password it was given in an error", async () => {
    api.error("POST", "agent", "/auth/login", 429, "rate_limited", "Too many attempts. Try again in a minute.");
    const { user } = renderApp("#/chat");
    await findSignInHeading("Sign in");
    await signIn(user, { email: CUSTOMER_ACCOUNT.email, password: "secret-typed-password" });
    await findAlert(mainRegion(), /Too many attempts/);
    expect(document.body.textContent).not.toContain("secret-typed-password");
  });

  it("does not open the Console with a customer session alone", async () => {
    const { user } = renderApp("#/chat");
    await signIn(user, CUSTOMER_ACCOUNT);
    await screen.findByRole("heading", { level: 1, name: "Chat" });

    await user.click(within(screen.getByRole("navigation", { name: /views/i })).getByRole("button", { name: "Console" }));
    await findSignInHeading("Staff sign-in");
    expect(api.calls.some((call) => call.path.startsWith("/console/"))).toBe(false);
  });

  it("shows an error with a retry when the sign-in check cannot reach the agent", async () => {
    api.down.agent = true;
    const { user } = renderApp("#/chat");
    await findAlert(mainRegion(), /Agent API/);
    expect(screen.getByRole("heading", { level: 1, name: "Chat" })).toBeTruthy();

    api.down.agent = false;
    await user.click(within(mainRegion()).getByRole("button", { name: /try again/i }));
    await findSignInHeading("Sign in");
  });

  it("has no customer picker anywhere", async () => {
    const { user } = renderApp("#/chat");
    await findSignInHeading("Sign in");
    expect(screen.queryByRole("combobox")).toBeNull();
    await signIn(user, CUSTOMER_ACCOUNT);
    await screen.findByRole("heading", { level: 1, name: "Chat" });
    expect(screen.queryByRole("combobox")).toBeNull();
    await selectView(user, "Memory");
    expect(screen.queryByRole("combobox")).toBeNull();
  });
});

describe("signing out", () => {
  beforeEach(() => {
    api = createFakeApi();
  });

  it("calls /auth/logout and returns to sign-in without an expiry message", async () => {
    const { user } = renderApp("#/chat");
    await screen.findByRole("heading", { level: 1, name: "Chat" });
    await signOut(user);

    expect(api.callsTo("POST", "agent", "/auth/logout")).toHaveLength(1);
    expect(await findSignInHeading("Sign in")).toBeTruthy();
    expect(mainRegion().textContent).not.toMatch(/expired/i);
    expect(within(banner()).queryByText(CUSTOMER_ACCOUNT.name)).toBeNull();
  });

  it("drops the draft, so the next sign-in starts with an empty composer", async () => {
    const { user } = renderApp("#/chat");
    const box = await startConversation(user);
    await user.click(box);
    await user.paste(DRAFT);
    await signOut(user);
    await signIn(user, CUSTOMER_ACCOUNT);
    await screen.findByRole("heading", { level: 1, name: "Chat" });
    expect(composer().value).toBe("");
  });

  it("shows an error and stays signed in when sign-out fails", async () => {
    api.error("POST", "agent", "/auth/logout", 503, "unavailable", "The agent is busy. Please try again.");
    const { user } = renderApp("#/chat");
    await screen.findByRole("heading", { level: 1, name: "Chat" });
    await user.click(within(banner()).getByRole("button", { name: /sign out/i }));
    await findAlert(document.body, /agent is busy/);
    expect(within(banner()).getByText(CUSTOMER_ACCOUNT.name)).toBeTruthy();
  });
});

describe("an expired customer session", () => {
  beforeEach(() => {
    api = createFakeApi();
  });

  async function expireWhileSending(): Promise<ReturnType<typeof renderApp>> {
    const rendered = renderApp("#/chat");
    await startConversation(rendered.user);
    // The cookie ran out on the server: the next request is refused.
    api.session.customer = null;
    await sendMessage(rendered.user, DRAFT);
    await findSignInHeading("Sign in");
    return rendered;
  }

  it("returns to sign-in with an expired message when a send is refused", async () => {
    await expireWhileSending();
    expect(api.callsTo("POST", "agent", MESSAGES)).toHaveLength(1);
    expect(mainRegion().textContent).toMatch(/expired/i);
    expect(within(banner()).queryByText(CUSTOMER_ACCOUNT.name)).toBeNull();
  });

  it("gives the draft back when the same customer signs in again", async () => {
    const { user } = await expireWhileSending();
    await signIn(user, CUSTOMER_ACCOUNT);
    await screen.findByRole("heading", { level: 1, name: "Chat" });
    expect(composer().value).toBe(DRAFT);

    // The kept text goes into the next conversation.
    await startConversation(user);
    expect(composer().value).toBe(DRAFT);
  });

  it("drops the draft when a different customer signs in", async () => {
    const { user } = await expireWhileSending();
    await signIn(user, OTHER_CUSTOMER_ACCOUNT);
    await screen.findByRole("heading", { level: 1, name: "Chat" });
    expect(composer().value).toBe("");
    expect(document.body.textContent).not.toContain(DRAFT);

    // Nor does it come back for the first customer later.
    await signOut(user);
    await signIn(user, CUSTOMER_ACCOUNT);
    await screen.findByRole("heading", { level: 1, name: "Chat" });
    expect(composer().value).toBe("");
  });

  it("keeps an unsent draft when the session ends during another request", async () => {
    const { user } = renderApp("#/chat");
    const box = await startConversation(user);
    await user.click(box);
    await user.paste(DRAFT);
    api.session.customer = null;
    // Starting a new conversation is refused; what was typed must survive.
    await user.click(screen.getByRole("button", { name: /new conversation/i }));
    await findSignInHeading("Sign in");
    await signIn(user, CUSTOMER_ACCOUNT);
    await screen.findByRole("heading", { level: 1, name: "Chat" });
    expect(composer().value).toBe(DRAFT);
  });

  it("returns to sign-in from Memory when the list is refused", async () => {
    api.session.customer = null;
    api.json("GET", "agent", "/auth/me", { customer: { id: CUSTOMER_ID, name: CUSTOMER_ACCOUNT.name }, staff: null });
    api.json("GET", "agent", `/customers/${CUSTOMER_ID}/memories`, memoryList(CUSTOMER_ID, [memory(1)]));
    renderApp("#/memory");
    await findSignInHeading("Sign in");
    expect(mainRegion().textContent).toMatch(/expired/i);
  });
});

describe("the staff console", () => {
  const REASON = "Refund above the limit";

  beforeEach(() => {
    api = createFakeApi({ signedIn: { staff: null } });
    api.json("GET", "agent", "/console/tickets", [ticketSummary(7, { reason: REASON })]);
    api.on("GET", "agent", "/console/tickets/7", () => jsonResponse(ticket(7, { reason: REASON })));
  });

  it("asks for a staff sign-in and lists the demo staff account", async () => {
    renderApp("#/console");
    await findSignInHeading("Staff sign-in");
    const text = mainRegion().textContent;
    for (const account of DEMO_STAFF) {
      expect(text).toContain(account.email);
      expect(text).toContain(account.password);
    }
    expect(text).toContain("staff@example.com");
    expect(text).not.toContain(DEMO_CUSTOMERS[0]?.email ?? "missing");
    expect(api.calls.some((call) => call.path.startsWith("/console/"))).toBe(false);
  });

  it("opens the console after a staff sign-in and names the staff member", async () => {
    const { user } = renderApp("#/console");
    await findSignInHeading("Staff sign-in");
    await signIn(user, STAFF_ACCOUNT);

    expect(await screen.findByRole("heading", { level: 1, name: "Console" })).toBeTruthy();
    expect((await screen.findAllByText(REASON)).length).toBeGreaterThan(0);
    expect(within(banner()).getByText(STAFF_ACCOUNT.name)).toBeTruthy();
    expect(api.callsTo("POST", "agent", "/auth/staff/login")[0]?.body).toEqual({
      email: STAFF_ACCOUNT.email,
      password: STAFF_ACCOUNT.password,
    });
    expect(api.callsTo("POST", "agent", "/auth/login")).toHaveLength(0);
  });

  it("refuses customer credentials on the staff page", async () => {
    const { user } = renderApp("#/console");
    await findSignInHeading("Staff sign-in");
    await signIn(user, CUSTOMER_ACCOUNT);
    await findAlert(mainRegion(), new RegExp(INVALID_CREDENTIALS.message));
    expect(screen.getByRole("heading", { level: 1, name: "Staff sign-in" })).toBeTruthy();
  });

  it("signs staff out with /auth/staff/logout and leaves the customer signed in", async () => {
    const { user } = renderApp("#/console");
    await signIn(user, STAFF_ACCOUNT);
    await screen.findByRole("heading", { level: 1, name: "Console" });
    await signOut(user);

    expect(api.callsTo("POST", "agent", "/auth/staff/logout")).toHaveLength(1);
    expect(api.callsTo("POST", "agent", "/auth/logout")).toHaveLength(0);
    await findSignInHeading("Staff sign-in");
    await selectView(user, "Chat");
    expect(within(banner()).getByText(CUSTOMER_ACCOUNT.name)).toBeTruthy();
  });

  it("returns to the staff sign-in with an expired message when a ticket is refused", async () => {
    const { user } = renderApp("#/console");
    await signIn(user, STAFF_ACCOUNT);
    const [item] = await screen.findAllByText(REASON);
    if (item === undefined) {
      throw new Error("ticket not listed");
    }
    api.session.staff = null;
    await user.click(item);
    await findSignInHeading("Staff sign-in");
    expect(mainRegion().textContent).toMatch(/expired/i);
  });

  it("is not opened by a staff session on the customer pages", async () => {
    api = createFakeApi({ signedIn: { customer: null } });
    renderApp("#/chat");
    await findSignInHeading("Sign in");
  });
});

describe("what the browser sends", () => {
  beforeEach(() => {
    api = createFakeApi();
    api.json("GET", "agent", "/console/tickets", [ticketSummary(7, { reason: "Credentials check" })]);
    api.json("GET", "agent", "/console/tickets/7", ticket(7, { reason: "Credentials check" }));
  });

  it("sends cookies to the agent API only, and calls the store for /health alone", async () => {
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await waitFor(() => expect(api.callsTo("GET", "agent", `/customers/${CUSTOMER_ID}/orders`).length).toBeGreaterThan(0));
    await selectView(user, "Memory");
    await waitFor(() => expect(api.callsTo("GET", "agent", `/customers/${CUSTOMER_ID}/memories`).length).toBeGreaterThan(0));
    await selectView(user, "Console");
    const [item] = await screen.findAllByText("Credentials check");
    if (item === undefined) {
      throw new Error("ticket not listed");
    }
    await user.click(item);
    await waitFor(() => expect(api.callsTo("GET", "agent", "/console/tickets/7").length).toBeGreaterThan(0));
    await waitFor(() => expect(api.callsTo("GET", "store", "/health").length).toBeGreaterThan(0));

    const agentCalls = api.calls.filter((call) => call.service === "agent");
    const storeCalls = api.calls.filter((call) => call.service === "store");
    expect(agentCalls.length).toBeGreaterThan(0);
    for (const call of agentCalls) {
      expect(call.init.credentials, `${call.method} ${call.path}`).toBe("include");
    }
    for (const call of storeCalls) {
      expect(call.path).toBe("/health");
      expect(call.init.credentials).toBe("omit");
    }
    expect(api.unmatched).toEqual([]);
  });
});
