// Sign-in, sign-out and session expiry: the customer page gates Chat and Memory, the staff
// page gates the Console, and an expired session brings back sign-in without losing the
// message being written. Feature 21: each demo account is a tile that signs in with one
// press through the same sign-in call, and the email-and-password form sits in a
// disclosure that opens by itself when a sign-in fails or the session expired.

import { screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { DEMO_CUSTOMERS, DEMO_STAFF, type DemoAccount } from "../views/signin/demoAccounts.ts";
import {
  CONVERSATION_ID,
  CUSTOMER_ACCOUNT,
  CUSTOMER_ID,
  EMAIL_FORM_SUMMARY,
  INVALID_CREDENTIALS,
  OTHER_CUSTOMER_ACCOUNT,
  SIGN_IN_HEADING,
  STAFF_ACCOUNT,
  type FakeApi,
  composer,
  createFakeApi,
  deferred,
  findAlert,
  findEmailFormDisclosure,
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

async function findSignInHeading(role: keyof typeof SIGN_IN_HEADING): Promise<HTMLElement> {
  return screen.findByRole("heading", { level: 1, name: SIGN_IN_HEADING[role] });
}

const CUSTOMER_LEAD =
  "Ask about an order, a refund or your address, and Harbor brings in a person when it needs one.";
const STAFF_LEAD = "Read what Harbor handed over, then reply to the customer or close the ticket.";

function tile(account: Pick<DemoAccount, "name">): HTMLButtonElement {
  return screen.getByRole<HTMLButtonElement>("button", { name: `Continue as ${account.name}` });
}

function isUnavailable(element: HTMLElement): boolean {
  return (element as HTMLButtonElement).disabled || element.getAttribute("aria-disabled") === "true";
}

/** The description a tile points at through aria-describedby. */
function descriptionOf(element: HTMLElement): string {
  const ids = (element.getAttribute("aria-describedby") ?? "").split(/\s+/).filter((id) => id !== "");
  return ids.map((id) => document.getElementById(id)?.textContent ?? "").join(" ").trim();
}

/** The form's own submit button, whether or not its disclosure is open. */
function submitButton(): HTMLButtonElement {
  return screen.getByRole<HTMLButtonElement>("button", { name: /^sign in$/i, hidden: true });
}

function first<T>(list: readonly T[]): T {
  const item = list[0];
  if (item === undefined) {
    throw new Error("empty list");
  }
  return item;
}

/** Lets the fake agent API sign `account` in, as the seed does for the demo accounts. */
function acceptDemoAccount(api: FakeApi, account: DemoAccount, id: number): void {
  api.accounts.push({ role: account.role, id, name: account.name, email: account.email, password: account.password });
}

describe("the customer sign-in page", () => {
  beforeEach(() => {
    api = createFakeApi({ signedIn: { customer: null, staff: null } });
  });

  it.each(["#/chat", "#/memory"])("is shown on %s without a customer session", async (hash) => {
    renderApp(hash);
    await findSignInHeading("customer");
    expect(screen.getByLabelText<HTMLInputElement>(/^email/i).type).toBe("email");
    expect(screen.getByLabelText<HTMLInputElement>(/^password/i).type).toBe("password");
    expect(api.callsTo("POST", "agent", "/conversations")).toHaveLength(0);
    expect(api.calls.some((call) => call.path.startsWith("/customers/"))).toBe(false);
  });

  it("offers a tile for every demo customer, saying who it is, with no email or password shown", async () => {
    renderApp("#/chat");
    await findSignInHeading("customer");
    expect(DEMO_CUSTOMERS).toHaveLength(4);
    for (const account of DEMO_CUSTOMERS) {
      const button = tile(account);
      expect(button.textContent).toContain(account.name);
      expect(account.description.trim()).not.toBe("");
      expect(descriptionOf(button)).toBe(account.description);
    }
    const text = document.body.textContent;
    for (const account of DEMO_CUSTOMERS) {
      expect(text).not.toContain(account.email);
      expect(text).not.toContain(account.password);
    }
    expect(text).not.toContain("uma.patel.1@example.com");
    expect(text).not.toContain("demo-customer-pass");
    expect(screen.queryByRole("button", { name: /continue as store staff/i })).toBeNull();
  });

  it("says the demo accounts are public and hold made-up data", async () => {
    renderApp("#/chat");
    await findSignInHeading("customer");
    expect(mainRegion().textContent).toMatch(/public demo accounts/i);
    expect(mainRegion().textContent).toMatch(/made-up data/i);
  });

  it("shows the Harbor mark, the heading and one lead line", async () => {
    renderApp("#/chat");
    await findSignInHeading("customer");
    expect(within(mainRegion()).getAllByRole("img", { name: "Harbor" })).toHaveLength(1);
    expect(within(mainRegion()).getByText(CUSTOMER_LEAD)).toBeTruthy();
  });

  it("keeps the email-and-password form in a closed disclosure", async () => {
    renderApp("#/chat");
    await findSignInHeading("customer");
    const details = await findEmailFormDisclosure();
    expect(details.open).toBe(false);
    expect(details.querySelector("summary")?.textContent.trim()).toBe(EMAIL_FORM_SUMMARY);
    expect(details.contains(screen.getByLabelText(/^password/i))).toBe(true);
    expect(details.contains(submitButton())).toBe(true);
  });

  it("signs in and shows the chat with the customer's name in the top bar", async () => {
    const { user } = renderApp("#/chat");
    await findSignInHeading("customer");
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
    await findSignInHeading("customer");
    await signIn(user, { email: CUSTOMER_ACCOUNT.email, password: "not-the-password" });

    await findAlert(mainRegion(), new RegExp(INVALID_CREDENTIALS.message));
    expect(screen.getByRole("heading", { level: 1, name: SIGN_IN_HEADING.customer })).toBeTruthy();
    expect(within(banner()).queryByRole("button", { name: /sign out/i })).toBeNull();
  });

  it("never shows the password it was given in an error", async () => {
    api.error("POST", "agent", "/auth/login", 429, "rate_limited", "Too many attempts. Try again in a minute.");
    const { user } = renderApp("#/chat");
    await findSignInHeading("customer");
    await signIn(user, { email: CUSTOMER_ACCOUNT.email, password: "secret-typed-password" });
    await findAlert(mainRegion(), /Too many attempts/);
    expect(document.body.textContent).not.toContain("secret-typed-password");
  });

  it("does not open the Console with a customer session alone", async () => {
    const { user } = renderApp("#/chat");
    await signIn(user, CUSTOMER_ACCOUNT);
    await screen.findByRole("heading", { level: 1, name: "Chat" });

    await user.click(within(screen.getByRole("navigation", { name: /views/i })).getByRole("button", { name: "Console" }));
    await findSignInHeading("staff");
    expect(api.calls.some((call) => call.path.startsWith("/console/"))).toBe(false);
  });

  it("shows an error with a retry when the sign-in check cannot reach the agent", async () => {
    api.down.agent = true;
    const { user } = renderApp("#/chat");
    await findAlert(mainRegion(), /Agent API/);
    expect(screen.getByRole("heading", { level: 1, name: "Chat" })).toBeTruthy();

    api.down.agent = false;
    await user.click(within(mainRegion()).getByRole("button", { name: /try again/i }));
    await findSignInHeading("customer");
  });

  it("has no customer picker anywhere", async () => {
    const { user } = renderApp("#/chat");
    await findSignInHeading("customer");
    expect(screen.queryByRole("combobox")).toBeNull();
    await signIn(user, CUSTOMER_ACCOUNT);
    await screen.findByRole("heading", { level: 1, name: "Chat" });
    expect(screen.queryByRole("combobox")).toBeNull();
    await selectView(user, "Memory");
    expect(screen.queryByRole("combobox")).toBeNull();
  });
});

describe("a demo tile", () => {
  const UMA = first(DEMO_CUSTOMERS);
  const NADIA = first(DEMO_CUSTOMERS.slice(1));
  const STAFF_DEMO = first(DEMO_STAFF);

  beforeEach(() => {
    api = createFakeApi({ signedIn: { customer: null, staff: null } });
  });

  it("signs in with that account's email and password through the sign-in call", async () => {
    acceptDemoAccount(api, UMA, 101);
    const { user } = renderApp("#/chat");
    await findSignInHeading("customer");
    await user.click(tile(UMA));

    expect(await screen.findByRole("heading", { level: 1, name: "Chat" })).toBeTruthy();
    expect(api.callsTo("POST", "agent", "/auth/login")).toHaveLength(1);
    expect(api.callsTo("POST", "agent", "/auth/login")[0]?.body).toEqual({ email: UMA.email, password: UMA.password });
    expect(api.callsTo("POST", "agent", "/auth/staff/login")).toHaveLength(0);
    expect(within(banner()).getByText(UMA.name)).toBeTruthy();
  });

  it("signs in with the tile pressed, not the first one", async () => {
    acceptDemoAccount(api, NADIA, 102);
    const { user } = renderApp("#/chat");
    await findSignInHeading("customer");
    await user.click(tile(NADIA));
    await screen.findByRole("heading", { level: 1, name: "Chat" });
    expect(api.callsTo("POST", "agent", "/auth/login")[0]?.body).toEqual({ email: NADIA.email, password: NADIA.password });
  });

  it("shows a busy tile, makes the other tiles and the form unavailable, and sends once", async () => {
    const pending = deferred<Response>();
    api.on("POST", "agent", "/auth/login", () => pending.promise);
    const { user } = renderApp("#/chat");
    await findSignInHeading("customer");
    const busy = tile(UMA);
    await user.click(busy);

    await waitFor(() => expect(busy.getAttribute("aria-busy")).toBe("true"));
    expect(busy.textContent).toContain("Signing in…");
    for (const account of DEMO_CUSTOMERS.slice(1)) {
      expect(isUnavailable(tile(account)), account.name).toBe(true);
    }
    expect(isUnavailable(submitButton())).toBe(true);

    await user.click(busy);
    await user.click(tile(NADIA));
    expect(api.callsTo("POST", "agent", "/auth/login")).toHaveLength(1);

    api.signInAs({ role: "customer", id: 101, name: UMA.name, email: UMA.email, password: UMA.password });
    pending.resolve(jsonResponse({ id: 101, name: UMA.name, role: "customer" }));
    expect(await screen.findByRole("heading", { level: 1, name: "Chat" })).toBeTruthy();
    expect(api.callsTo("POST", "agent", "/auth/login")).toHaveLength(1);
  });

  it("announces the busy tile to assistive technology", async () => {
    const pending = deferred<Response>();
    api.on("POST", "agent", "/auth/login", () => pending.promise);
    const { user } = renderApp("#/chat");
    await findSignInHeading("customer");
    const busy = tile(UMA);
    await user.click(busy);
    await waitFor(() => expect(busy.getAttribute("aria-busy")).toBe("true"));

    // aria-busy alone is not read out: the tile's description or a polite live region
    // must say it is signing in.
    const politeRegions = Array.from(
      document.querySelectorAll<HTMLElement>('[role="status"], [aria-live="polite"]'),
    ).filter((region) => region.getAttribute("aria-live") !== "off");
    const announced =
      descriptionOf(busy).includes("Signing in…") ||
      politeRegions.some((region) => region.textContent.includes("Signing in…"));
    expect(announced, "the busy state is not in the tile's description or a polite live region").toBe(true);
    pending.resolve(jsonResponse({ code: "invalid_credentials", message: "x" }, 401));
  });

  it("on failure shows the server's message in the opened form and clears the busy state", async () => {
    const { user } = renderApp("#/chat");
    await findSignInHeading("customer");
    const details = await findEmailFormDisclosure();
    expect(details.open).toBe(false);
    await user.click(tile(UMA));

    const alert = await findAlert(mainRegion(), new RegExp(INVALID_CREDENTIALS.message));
    await waitFor(() => expect(details.open).toBe(true));
    expect(details.contains(alert)).toBe(true);
    expect(tile(UMA).getAttribute("aria-busy")).not.toBe("true");
    for (const account of DEMO_CUSTOMERS) {
      expect(isUnavailable(tile(account)), account.name).toBe(false);
    }
    expect(isUnavailable(submitButton())).toBe(false);
    expect(document.body.textContent).not.toContain(UMA.password);
    expect(screen.getByRole("heading", { level: 1, name: SIGN_IN_HEADING.customer })).toBeTruthy();
    expect(within(banner()).queryByRole("button", { name: /sign out/i })).toBeNull();
  });

  it("can be pressed again after a failure", async () => {
    const { user } = renderApp("#/chat");
    await findSignInHeading("customer");
    await user.click(tile(UMA));
    await findAlert(mainRegion(), new RegExp(INVALID_CREDENTIALS.message));

    acceptDemoAccount(api, UMA, 101);
    await user.click(tile(UMA));
    expect(await screen.findByRole("heading", { level: 1, name: "Chat" })).toBeTruthy();
    expect(api.callsTo("POST", "agent", "/auth/login")).toHaveLength(2);
  });

  it("signs staff in through the staff sign-in call", async () => {
    acceptDemoAccount(api, STAFF_DEMO, 201);
    const { user } = renderApp("#/console");
    await findSignInHeading("staff");
    await user.click(tile(STAFF_DEMO));

    expect(await screen.findByRole("heading", { level: 1, name: "Console" })).toBeTruthy();
    expect(api.callsTo("POST", "agent", "/auth/staff/login")[0]?.body).toEqual({
      email: STAFF_DEMO.email,
      password: STAFF_DEMO.password,
    });
    expect(api.callsTo("POST", "agent", "/auth/login")).toHaveLength(0);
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
    expect(await findSignInHeading("customer")).toBeTruthy();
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
    await findSignInHeading("customer");
    return rendered;
  }

  it("returns to sign-in with an expired message when a send is refused", async () => {
    await expireWhileSending();
    expect(api.callsTo("POST", "agent", MESSAGES)).toHaveLength(1);
    expect(mainRegion().textContent).toMatch(/expired/i);
    expect(within(banner()).queryByText(CUSTOMER_ACCOUNT.name)).toBeNull();
  });

  it("opens the email-and-password form by itself after the session expired", async () => {
    await expireWhileSending();
    expect((await findEmailFormDisclosure()).open).toBe(true);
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
    await findSignInHeading("customer");
    await signIn(user, CUSTOMER_ACCOUNT);
    await screen.findByRole("heading", { level: 1, name: "Chat" });
    expect(composer().value).toBe(DRAFT);
  });

  it("returns to sign-in from Memory when the list is refused", async () => {
    api.session.customer = null;
    api.json("GET", "agent", "/auth/me", { customer: { id: CUSTOMER_ID, name: CUSTOMER_ACCOUNT.name }, staff: null });
    api.json("GET", "agent", `/customers/${CUSTOMER_ID}/memories`, memoryList(CUSTOMER_ID, [memory(1)]));
    renderApp("#/memory");
    await findSignInHeading("customer");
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

  it("asks for a staff sign-in and offers only the demo staff tile, with no credentials shown", async () => {
    renderApp("#/console");
    await findSignInHeading("staff");
    for (const account of DEMO_STAFF) {
      expect(descriptionOf(tile(account))).toBe(account.description);
    }
    for (const account of DEMO_CUSTOMERS) {
      expect(screen.queryByRole("button", { name: `Continue as ${account.name}` })).toBeNull();
    }
    const text = document.body.textContent;
    expect(text).not.toContain("staff@example.com");
    expect(text).not.toContain("demo-staff-pass");
    expect(text).not.toContain(DEMO_CUSTOMERS[0]?.email ?? "missing");
    expect(within(mainRegion()).getByText(STAFF_LEAD)).toBeTruthy();
    expect((await findEmailFormDisclosure()).open).toBe(false);
    expect(api.calls.some((call) => call.path.startsWith("/console/"))).toBe(false);
  });

  it("opens the console after a staff sign-in and names the staff member", async () => {
    const { user } = renderApp("#/console");
    await findSignInHeading("staff");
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
    await findSignInHeading("staff");
    await signIn(user, CUSTOMER_ACCOUNT);
    await findAlert(mainRegion(), new RegExp(INVALID_CREDENTIALS.message));
    expect(screen.getByRole("heading", { level: 1, name: SIGN_IN_HEADING.staff })).toBeTruthy();
  });

  it("signs staff out with /auth/staff/logout and leaves the customer signed in", async () => {
    const { user } = renderApp("#/console");
    await signIn(user, STAFF_ACCOUNT);
    await screen.findByRole("heading", { level: 1, name: "Console" });
    await signOut(user);

    expect(api.callsTo("POST", "agent", "/auth/staff/logout")).toHaveLength(1);
    expect(api.callsTo("POST", "agent", "/auth/logout")).toHaveLength(0);
    await findSignInHeading("staff");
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
    await findSignInHeading("staff");
    expect(mainRegion().textContent).toMatch(/expired/i);
  });

  it("is not opened by a staff session on the customer pages", async () => {
    api = createFakeApi({ signedIn: { customer: null } });
    renderApp("#/chat");
    await findSignInHeading("customer");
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
