// Features 20 and 21: the Harbor brand. The mark is an accent tile, named "Harbor" once
// where it stands for the brand (sign-in) and hidden where the word "Harbor" sits next to
// it (the top bar, the agent's replies); the document title and favicon match the spec,
// the tagline and the "Support" label are gone, and nothing adds inline styles or images.

import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import indexHtml from "../index.html?raw";
import {
  CONVERSATION_ID,
  assistantEntry,
  createFakeApi,
  mainRegion,
  renderApp,
  sendMessage,
  sseEvent,
  sseResponse,
  startConversation,
  transcript,
  userEntry,
} from "./test/fixtures.ts";

const TAGLINE = "Sorted, or handed to a person.";
const SIGN_IN_HEADINGS = {
  "#/chat": "Help with your orders, any time",
  "#/console": "Answer what Harbor hands over",
} as const;
const OLD_TITLE = "Support agent demo";

// A glob, not an import: the favicon is a new file, and a missing file must fail these
// tests rather than stop the whole file from loading.
const FAVICONS = import.meta.glob<string>("../public/favicon.svg", { query: "?raw", import: "default", eager: true });

function favicon(): string {
  const text = FAVICONS["../public/favicon.svg"];
  if (text === undefined) {
    throw new Error("web/public/favicon.svg does not exist");
  }
  return text;
}

function banner(): HTMLElement {
  return screen.getByRole("banner");
}

/** Every element named "Harbor" by role img, wherever it is. */
function namedMarks(): HTMLElement[] {
  return screen.queryAllByRole("img", { name: "Harbor" });
}

/** A mark's geometry read from the DOM: its tile, its line path and its two posts. */
function markGeometry(svg: SVGSVGElement): {
  viewBox: string | null;
  tile: Element | null;
  line: string | null;
  posts: Element[];
} {
  return {
    viewBox: svg.getAttribute("viewBox"),
    tile: svg.querySelector("rect.harbor-mark-tile"),
    line: svg.querySelector("path")?.getAttribute("d") ?? null,
    posts: Array.from(svg.querySelectorAll("rect.harbor-mark-post")),
  };
}

function attributes(element: Element | null, names: string[]): string {
  return names.map((name) => element?.getAttribute(name) ?? "").join(",");
}

function topBarMark(): SVGSVGElement {
  const svg = banner().querySelector("svg");
  expect(svg, "the top bar draws no svg mark").not.toBeNull();
  return svg as SVGSVGElement;
}

async function renderSignedIn(hash: string): Promise<void> {
  createFakeApi();
  renderApp(hash);
  await waitFor(() => expect(within(banner()).getByRole("button", { name: /sign out/i })).toBeTruthy());
}

async function renderSignIn(hash: "#/chat" | "#/console"): Promise<void> {
  createFakeApi({ signedIn: { customer: null, staff: null } });
  renderApp(hash);
  await screen.findByRole("heading", { level: 1, name: SIGN_IN_HEADINGS[hash] });
}

describe("the top bar while signed in", () => {
  it.each(["#/chat", "#/memory", "#/console"])("shows the word Harbor and no Support label on %s", async (hash) => {
    await renderSignedIn(hash);
    expect(within(banner()).getByText("Harbor")).toBeTruthy();
    expect(within(banner()).queryByText("Support")).toBeNull();
  });

  it.each(["#/chat", "#/memory", "#/console"])("hides the mark next to the word Harbor on %s", async (hash) => {
    await renderSignedIn(hash);
    expect(topBarMark().getAttribute("aria-hidden")).toBe("true");
    expect(within(banner()).queryAllByRole("img")).toHaveLength(0);
    expect(namedMarks()).toHaveLength(0);
  });

  it.each(["#/chat", "#/memory", "#/console"])("shows no tagline on %s", async (hash) => {
    await renderSignedIn(hash);
    expect(screen.queryByText(TAGLINE)).toBeNull();
    expect(document.body.textContent).not.toContain(TAGLINE);
  });

  it("hides the mark used as the agent's avatar next to the name Harbor", async () => {
    const api = createFakeApi();
    const reply = "Your order 1002 was delivered on 4 December.";
    api.on("POST", "agent", `/conversations/${CONVERSATION_ID}/messages`, () =>
      sseResponse(sseEvent("reply", { text: reply, outcome: "answered" })),
    );
    api.json("GET", "agent", `/conversations/${CONVERSATION_ID}`, transcript([userEntry("Where is it?"), assistantEntry(reply)]));
    const { user } = renderApp("#/chat");
    await startConversation(user);
    await sendMessage(user, "Where is it?");
    await screen.findByText(reply);
    expect(namedMarks()).toHaveLength(0);
    const marks = Array.from(mainRegion().querySelectorAll("svg.harbor-mark"));
    for (const mark of marks) {
      expect(mark.closest('[aria-hidden="true"]'), "a mark in the chat is not hidden").not.toBeNull();
    }
  });

  it("no longer shows the old app title", async () => {
    await renderSignedIn("#/chat");
    expect(screen.queryByText(new RegExp(OLD_TITLE))).toBeNull();
  });
});

describe("the sign-in view", () => {
  it.each(["#/chat", "#/console"] as const)("names the Harbor mark exactly once on %s, inside the page", async (hash) => {
    await renderSignIn(hash);
    const marks = namedMarks();
    expect(marks).toHaveLength(1);
    const mark = marks[0] as HTMLElement;
    expect(mainRegion().contains(mark)).toBe(true);
    expect(mark.tagName.toLowerCase()).toBe("svg");
  });

  it.each(["#/chat", "#/console"] as const)("keeps the top bar's mark hidden on %s", async (hash) => {
    await renderSignIn(hash);
    expect(within(banner()).queryAllByRole("img")).toHaveLength(0);
    expect(topBarMark().getAttribute("aria-hidden")).toBe("true");
  });

  it.each(["#/chat", "#/console"] as const)("shows no tagline on %s", async (hash) => {
    await renderSignIn(hash);
    expect(screen.queryByText(TAGLINE)).toBeNull();
    expect(document.body.textContent).not.toContain(TAGLINE);
  });

  it.each([
    ["#/chat", SIGN_IN_HEADINGS["#/chat"]],
    ["#/console", SIGN_IN_HEADINGS["#/console"]],
  ] as const)("heads the sign-in on %s with %s", async (hash, heading) => {
    await renderSignIn(hash);
    expect(screen.getAllByRole("heading", { level: 1 }).map((h) => h.textContent)).toEqual([heading]);
  });

  it("draws the same mark as the top bar", async () => {
    await renderSignIn("#/chat");
    expect(namedMarks()).toHaveLength(1);
    const named = namedMarks()[0] as unknown as SVGSVGElement;
    const signIn = markGeometry(named);
    const top = markGeometry(topBarMark());
    expect(signIn.viewBox).toBe(top.viewBox);
    expect(signIn.line).toBe(top.line);
    const shape = (rect: Element): string => attributes(rect, ["x", "y", "width", "height"]);
    expect(signIn.posts).toHaveLength(2);
    expect(signIn.posts.map(shape)).toEqual(top.posts.map(shape));
    expect(signIn.tile, "the sign-in mark has no tile").not.toBeNull();
    expect(attributes(signIn.tile, ["width", "height", "rx"])).toBe(attributes(top.tile, ["width", "height", "rx"]));
  });

  it("draws the mark as a full-size rounded tile behind the line and posts", async () => {
    await renderSignIn("#/chat");
    const svg = namedMarks()[0] as unknown as SVGSVGElement;
    const { viewBox, tile, posts } = markGeometry(svg);
    expect(viewBox).toBe("0 0 32 32");
    expect(tile, "the mark has no rect.harbor-mark-tile").not.toBeNull();
    expect(tile?.getAttribute("width")).toBe("32");
    expect(tile?.getAttribute("height")).toBe("32");
    expect(Number(tile?.getAttribute("rx") ?? "0")).toBeGreaterThan(0);
    // The tile is drawn first, so it sits behind the glyph.
    expect(svg.firstElementChild).toBe(tile);
    expect(posts).toHaveLength(2);
  });
});

describe("the document", () => {
  function titleOf(html: string): string | undefined {
    return /<title>([\s\S]*?)<\/title>/i.exec(html)?.[1];
  }

  /** The attributes of every <link> tag, as name → value maps. */
  function links(html: string): Array<Record<string, string>> {
    return Array.from(html.matchAll(/<link\b([^>]*)>/gi), (match) => {
      const attributes: Record<string, string> = {};
      for (const attribute of (match[1] ?? "").matchAll(/([a-z-]+)\s*=\s*"([^"]*)"/gi)) {
        attributes[(attribute[1] ?? "").toLowerCase()] = attribute[2] ?? "";
      }
      return attributes;
    });
  }

  it("is titled Harbor support", () => {
    expect(indexHtml.length).toBeGreaterThan(100);
    expect(titleOf(indexHtml)?.trim()).toBe("Harbor support");
  });

  it("no longer mentions the old title", () => {
    expect(indexHtml).not.toContain(OLD_TITLE);
  });

  it("links the SVG favicon from the same origin", () => {
    const icons = links(indexHtml).filter((link) => (link.rel ?? "").split(/\s+/).includes("icon"));
    expect(icons).toHaveLength(1);
    const icon = icons[0] ?? {};
    expect(icon.type).toBe("image/svg+xml");
    expect(icon.href).toBe("/favicon.svg");
    expect(icon.href?.startsWith("//")).toBe(false);
  });
});

/** `name="value"` pairs of `element`, space-separated, as written in an SVG file. */
function attributesText(element: Element | null, names: string[]): string {
  return names.map((name) => `${name}="${element?.getAttribute(name) ?? ""}"`).join(" ");
}

describe("the favicon", () => {
  it("is an SVG file", () => {
    expect(favicon()).toMatch(/^\s*<svg\b/);
    expect(favicon()).toContain('xmlns="http://www.w3.org/2000/svg"');
  });

  it("draws the same tile, line and posts as the mark in the app", async () => {
    const icon = favicon();
    await renderSignedIn("#/chat");
    const { viewBox, tile, line, posts } = markGeometry(topBarMark());
    expect(tile, "the top bar mark has no tile").not.toBeNull();
    expect(icon).toContain(attributesText(tile, ["width", "height", "rx"]));
    expect(viewBox).not.toBeNull();
    expect(icon).toContain(`viewBox="${viewBox ?? ""}"`);
    expect(line).not.toBeNull();
    expect(icon).toContain(`d="${line ?? ""}"`);
    expect(posts).toHaveLength(2);
    for (const post of posts) {
      const geometry = ["x", "y", "width", "height"]
        .map((name) => `${name}="${post.getAttribute(name) ?? ""}"`)
        .join(" ");
      expect(icon, `favicon has no post ${geometry}`).toContain(geometry);
    }
  });

  it("fills the tile with the accent and draws the glyph in white", () => {
    const icon = favicon();
    expect(icon).toMatch(/<rect\b[^>]*width="32"[^>]*height="32"[^>]*fill="#1F6F5C"/i);
    expect(icon).toMatch(/#FFFFFF/i);
    expect(icon).not.toMatch(/#E2553A|#17233B|#F6F2EA/i);
  });

  it("holds no script, style, embedded image, foreign object or link", () => {
    const icon = favicon();
    for (const banned of [/<script/i, /<style/i, /<image/i, /<foreignObject/i, /href/i, /url\(/i]) {
      expect(icon).not.toMatch(banned);
    }
  });
});

describe("the rendered app", () => {
  function expectNoStylesOrImages(): void {
    expect(document.querySelector("[style]")).toBeNull();
    expect(document.querySelector("style")).toBeNull();
    expect(document.querySelector("img")).toBeNull();
  }

  it("adds no inline style or image to the sign-in view", async () => {
    await renderSignIn("#/chat");
    expectNoStylesOrImages();
  });

  it("adds no inline style or image to the chat", async () => {
    createFakeApi();
    const { user } = renderApp("#/chat");
    await startConversation(user);
    expectNoStylesOrImages();
  });

  it("adds no inline style or image to the console", async () => {
    await renderSignedIn("#/console");
    await screen.findByRole("heading", { level: 1, name: "Console" });
    expectNoStylesOrImages();
  });
});
