// Feature 20: the Harbor brand. The mark is named "Harbor" once where it stands for the
// brand (sign-in) and hidden where the word "Harbor" sits next to it (the top bar); the
// document title, favicon and tagline match the spec; nothing adds inline styles or images.

import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import indexHtml from "../index.html?raw";
import { createFakeApi, mainRegion, renderApp, startConversation } from "./test/fixtures.ts";

const TAGLINE = "Sorted, or handed to a person.";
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

/** The mark drawn in the top bar: its line path and its two posts, read from the DOM. */
function markGeometry(svg: SVGSVGElement): { viewBox: string | null; line: string | null; posts: Element[] } {
  return {
    viewBox: svg.getAttribute("viewBox"),
    line: svg.querySelector("path")?.getAttribute("d") ?? null,
    posts: Array.from(svg.querySelectorAll("rect")),
  };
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
  await screen.findByRole("heading", { level: 1, name: hash === "#/chat" ? "Sign in" : "Staff sign-in" });
}

describe("the top bar while signed in", () => {
  it.each(["#/chat", "#/memory", "#/console"])("shows the word Harbor with a Support label on %s", async (hash) => {
    await renderSignedIn(hash);
    expect(within(banner()).getByText("Harbor")).toBeTruthy();
    expect(within(banner()).getByText("Support")).toBeTruthy();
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

  it.each(["#/chat", "#/console"] as const)("shows the tagline once on %s", async (hash) => {
    await renderSignIn(hash);
    const taglines = screen.getAllByText(TAGLINE);
    expect(taglines).toHaveLength(1);
    expect(mainRegion().contains(taglines[0] as HTMLElement)).toBe(true);
  });

  it.each([
    ["#/chat", "Sign in"],
    ["#/console", "Staff sign-in"],
  ] as const)("keeps the heading on %s as %s", async (hash, heading) => {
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
    const shape = (rect: Element): string =>
      ["x", "y", "width", "height"].map((name) => rect.getAttribute(name) ?? "").join(",");
    expect(signIn.posts.map(shape)).toEqual(top.posts.map(shape));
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

describe("the favicon", () => {
  it("is an SVG file", () => {
    expect(favicon()).toMatch(/^\s*<svg\b/);
    expect(favicon()).toContain('xmlns="http://www.w3.org/2000/svg"');
  });

  it("draws the same line and posts as the mark in the app", async () => {
    const icon = favicon();
    await renderSignedIn("#/chat");
    const { viewBox, line, posts } = markGeometry(topBarMark());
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
