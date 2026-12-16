// @vitest-environment node
// The project's lint bans every way customer, agent or memory text could be turned into
// markup. Each case below is one way to write that; each must be reported by
// no-restricted-syntax, so a ban cannot be loosened or bypassed without a test failing.

import { ESLint } from "eslint";
import { beforeAll, describe, expect, it } from "vitest";

// The web/ folder, so the project's eslint.config.js and tsconfig apply. Built from the URL
// rather than node:path because this file is type-checked with the browser app's settings.
const WEB_DIR = decodeURIComponent(new URL("../../", import.meta.url).pathname);

// A real file the tsconfig covers (typed linting refuses any other path), holding only a
// placeholder. Each sample is passed as text and linted as if it were that file, so the
// banned code is never on disk for `npm run lint`, `tsc -b` or the build to see.
const SAMPLE_PATH = `${WEB_DIR}src/test/fixtures/lintSample.tsx`;

const PRELUDE = `
declare const html: string;
declare const url: string;
declare const el: HTMLElement;
declare const parser: DOMParser;
`;

interface Case {
  name: string;
  code: string;
}

const BANNED: Case[] = [
  { name: "JSX dangerouslySetInnerHTML", code: "export const A = <div dangerouslySetInnerHTML={{ __html: html }} />;" },
  {
    name: "dangerouslySetInnerHTML spread from an object",
    code: "export const A = <div {...{ dangerouslySetInnerHTML: { __html: html } }} />;",
  },
  { name: "innerHTML assignment", code: "el.innerHTML = html;" },
  { name: "outerHTML assignment", code: "el.outerHTML = html;" },
  { name: "innerHTML by string key", code: 'el["innerHTML"] = html;' },
  { name: "outerHTML by string key", code: 'el["outerHTML"] = html;' },
  { name: "insertAdjacentHTML", code: 'el.insertAdjacentHTML("beforeend", html);' },
  { name: "document.write", code: "document.write(html);" },
  { name: "document.writeln", code: "document.writeln(html);" },
  { name: "href expression", code: "export const A = <a href={url}>x</a>;" },
  { name: "src expression", code: 'export const A = <img src={url} alt="" />;' },
  { name: "srcDoc expression", code: "export const A = <iframe srcDoc={html} />;" },
  { name: "action expression", code: "export const A = <form action={url} />;" },
  { name: "formAction expression", code: "export const A = <button formAction={url}>x</button>;" },
  { name: "setHTMLUnsafe", code: "el.setHTMLUnsafe(html);" },
  { name: "createContextualFragment", code: "document.createRange().createContextualFragment(html);" },
  { name: "parseFromString", code: 'parser.parseFromString(html, "text/html");' },
  { name: "new DOMParser()", code: "export const p = new DOMParser();" },
  // Bypasses of the bans above, found in security review.
  {
    name: "dangerouslySetInnerHTML spread with a string-literal key",
    code: 'export const A = <div {...{ "dangerouslySetInnerHTML": { __html: html } }} />;',
  },
  { name: "href spread from an object", code: "export const A = <a {...{ href: url }}>x</a>;" },
  { name: "lowercase srcdoc expression", code: "export const A = <iframe srcdoc={html} />;" },
  { name: "new window.DOMParser()", code: "export const p = new window.DOMParser();" },
  { name: "innerHTML set through Object.assign", code: "Object.assign(el, { innerHTML: html });" },
];

// Ordinary code the app writes every day: none of it may trip the bans.
const ALLOWED: Case[] = [
  { name: "text as a JSX child", code: "export const A = <p>{html}</p>;" },
  { name: "textContent assignment", code: "el.textContent = html;" },
  { name: "fixed href", code: 'export const A = <a href="#/chat">Chat</a>;' },
  { name: "fixed src", code: 'export const A = <img src="/logo.svg" alt="" />;' },
];

let eslint: ESLint;

beforeAll(() => {
  eslint = new ESLint({ cwd: WEB_DIR });
});

async function lint(code: string): Promise<ESLint.LintResult> {
  const [result] = await eslint.lintText(`${PRELUDE}\n${code}\n`, { filePath: SAMPLE_PATH });
  if (result === undefined) {
    throw new Error("ESLint returned no result");
  }
  const fatal = result.messages.filter((message) => message.fatal === true);
  // A sample that does not parse, or a path the config skips, would pass for the wrong reason.
  expect(fatal.map((message) => message.message)).toEqual([]);
  expect(result.messages.map((message) => message.message).join("\n")).not.toMatch(/ignored/i);
  return result;
}

function bans(result: ESLint.LintResult): string[] {
  return result.messages
    .filter((message) => message.ruleId === "no-restricted-syntax" && message.severity === 2)
    .map((message) => message.message);
}

// Typed linting builds a TypeScript program on the first call, which takes a few seconds.
const TIMEOUT_MS = 60_000;

describe("html injection lint bans", () => {
  it.each(BANNED)("reports $name", async ({ code }) => {
    expect(bans(await lint(code))).not.toEqual([]);
  }, TIMEOUT_MS);

  it.each(ALLOWED)("allows $name", async ({ code }) => {
    expect(bans(await lint(code))).toEqual([]);
  }, TIMEOUT_MS);
});
