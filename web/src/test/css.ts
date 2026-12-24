// A small reader for web/src/styles.css, enough for the stylesheet tests: it finds rules
// with the at-rules they sit in, their declarations and the design tokens on :root. It
// is not a full CSS parser; it handles what a hand-written stylesheet uses (comments,
// strings, nested at-rules, nested rule blocks).

export interface CssRule {
  /** The rule's selector list as written, whitespace collapsed. */
  selector: string;
  /** Each selector of the list, split on top-level commas. */
  selectors: string[];
  /** The preludes of the at-rules (and parent rules) around this rule, outermost first,
   * for example ["@media (hover: hover) and (pointer: fine)"]. */
  context: string[];
  declarations: CssDeclaration[];
}

export interface CssDeclaration {
  /** Lower case, except custom properties, which keep their case. */
  property: string;
  /** Trimmed, without !important. */
  value: string;
}

/** The minimum a stylesheet test needs before asserting anything: a guard against a raw
 * import that came back empty, which would make every "no X" check pass vacuously. */
export const MIN_STYLESHEET_LENGTH = 1000;

export function stripComments(css: string): string {
  let out = "";
  let i = 0;
  let quote: string | null = null;
  while (i < css.length) {
    const ch = css[i] ?? "";
    if (quote !== null) {
      out += ch;
      if (ch === "\\") {
        out += css[i + 1] ?? "";
        i += 2;
        continue;
      }
      if (ch === quote) {
        quote = null;
      }
      i += 1;
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      out += ch;
      i += 1;
      continue;
    }
    if (ch === "/" && css[i + 1] === "*") {
      const end = css.indexOf("*/", i + 2);
      i = end === -1 ? css.length : end + 2;
      out += " ";
      continue;
    }
    out += ch;
    i += 1;
  }
  return out;
}

function collapse(text: string): string {
  return text.replace(/\s+/g, " ").trim();
}

/** Splits `text` on `separator` where it is not inside parentheses, brackets or quotes. */
export function splitTopLevel(text: string, separator: string): string[] {
  const parts: string[] = [];
  let depth = 0;
  let quote: string | null = null;
  let current = "";
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i] ?? "";
    if (quote !== null) {
      current += ch;
      if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === "(" || ch === "[") {
      depth += 1;
    } else if (ch === ")" || ch === "]") {
      depth -= 1;
    } else if (depth === 0 && (separator === " " ? /\s/.test(ch) : ch === separator)) {
      parts.push(current);
      current = "";
      continue;
    }
    current += ch;
  }
  parts.push(current);
  return parts.map((part) => part.trim()).filter((part) => part !== "");
}

function parseDeclaration(text: string): CssDeclaration | null {
  const colon = text.indexOf(":");
  if (colon === -1) {
    return null;
  }
  const rawProperty = text.slice(0, colon).trim();
  if (rawProperty === "" || rawProperty.startsWith("@")) {
    return null;
  }
  const property = rawProperty.startsWith("--") ? rawProperty : rawProperty.toLowerCase();
  const value = collapse(text.slice(colon + 1).replace(/!\s*important\s*$/i, ""));
  return { property, value };
}

/** Every style rule in `css`, in source order, with the at-rules around it. A rule nested
 * inside another style rule records its parent's selector in its context. */
export function parseRules(css: string): CssRule[] {
  const source = stripComments(css);
  const rules: CssRule[] = [];
  let i = 0;

  function parseBlock(context: string[], owner: CssRule | null): void {
    let buffer = "";
    let quote: string | null = null;
    let parens = 0;
    while (i < source.length) {
      const ch = source[i] ?? "";
      i += 1;
      if (quote !== null) {
        buffer += ch;
        if (ch === quote) {
          quote = null;
        }
        continue;
      }
      if (ch === '"' || ch === "'") {
        quote = ch;
        buffer += ch;
        continue;
      }
      if (ch === "(") {
        parens += 1;
      } else if (ch === ")") {
        parens -= 1;
      }
      if (ch === ";" && parens === 0) {
        if (owner !== null) {
          const declaration = parseDeclaration(buffer);
          if (declaration !== null) {
            owner.declarations.push(declaration);
          }
        }
        buffer = "";
        continue;
      }
      if (ch === "{") {
        const prelude = collapse(buffer);
        buffer = "";
        if (prelude.startsWith("@")) {
          parseBlock([...context, prelude], null);
        } else {
          const rule: CssRule = {
            selector: prelude,
            selectors: splitTopLevel(prelude, ",").map(collapse),
            context: owner === null ? context : [...context, owner.selector],
            declarations: [],
          };
          rules.push(rule);
          parseBlock(rule.context, rule);
        }
        continue;
      }
      if (ch === "}") {
        if (owner !== null && buffer.trim() !== "") {
          const declaration = parseDeclaration(buffer);
          if (declaration !== null) {
            owner.declarations.push(declaration);
          }
        }
        return;
      }
      buffer += ch;
    }
  }

  parseBlock([], null);
  return rules;
}

/** True for the top-level `:root` rule(s) that hold the design tokens. */
export function isRootRule(rule: CssRule): boolean {
  return rule.selectors.length === 1 && rule.selectors[0] === ":root";
}

/** The custom properties set on `:root` outside any at-rule, last one winning. */
export function rootTokens(rules: CssRule[]): Map<string, string> {
  const tokens = new Map<string, string>();
  for (const rule of rules) {
    if (rule.context.length === 0 && isRootRule(rule)) {
      for (const declaration of rule.declarations) {
        if (declaration.property.startsWith("--")) {
          tokens.set(declaration.property, declaration.value);
        }
      }
    }
  }
  return tokens;
}

const VAR = /var\(\s*(--[A-Za-z0-9_-]+)\s*(?:,\s*([^()]*(?:\([^()]*\)[^()]*)*))?\)/g;

/** Replaces every var() in `value` with the token's value (or the fallback), repeatedly,
 * up to `depth` levels. An unknown token without a fallback is left as written. */
export function resolveVars(value: string, tokens: ReadonlyMap<string, string>, depth = 5): string {
  let current = value;
  for (let level = 0; level < depth; level += 1) {
    const next = current.replace(VAR, (whole, name: string, fallback: string | undefined) => {
      const token = tokens.get(name);
      if (token !== undefined) {
        return token;
      }
      return fallback !== undefined ? fallback.trim() : whole;
    });
    if (next === current) {
      return collapse(next);
    }
    current = next;
  }
  return collapse(current);
}

/** The custom property names a value refers to through var(). */
export function varNames(value: string): string[] {
  return Array.from(value.matchAll(VAR), (match) => match[1] ?? "");
}

/** A CSS time in milliseconds ("140ms", "0.2s"), or null when `text` is not a time. */
export function parseMs(text: string): number | null {
  const match = /^(-?\d*\.?\d+)(ms|s)$/i.exec(text.trim());
  if (match === null) {
    return null;
  }
  const amount = Number(match[1]);
  return match[2]?.toLowerCase() === "s" ? amount * 1000 : amount;
}

/** A CSS length in pixels ("2px", "0", "0px"), or null for anything else. */
export function parsePx(text: string): number | null {
  const trimmed = text.trim();
  if (trimmed === "0") {
    return 0;
  }
  const match = /^(-?\d*\.?\d+)px$/i.exec(trimmed);
  return match === null ? null : Number(match[1]);
}

/** The last value `rule` gives `property`, or undefined. */
export function declared(rule: CssRule, property: string): string | undefined {
  let value: string | undefined;
  for (const declaration of rule.declarations) {
    if (declaration.property === property) {
      value = declaration.value;
    }
  }
  return value;
}

/** True when the rule sits inside an at-rule whose prelude matches `pattern`. */
export function inContext(rule: CssRule, pattern: RegExp): boolean {
  return rule.context.some((prelude) => pattern.test(prelude));
}

/** A readable name for a rule in an assertion message. */
export function describeRule(rule: CssRule): string {
  return [...rule.context, rule.selector].join(" › ");
}

/**
 * Parses the stylesheet after checking it was really read. Under Vitest a `?raw` import
 * of a .css file comes back empty unless the file is listed in `test.css.include` in
 * vite.config.ts; without this check every "nothing forbidden" assertion would pass on
 * an empty string.
 */
export function readStylesheet(css: string): { rules: CssRule[]; tokens: Map<string, string> } {
  if (!css.includes(":root") || css.length <= MIN_STYLESHEET_LENGTH) {
    throw new Error(
      `styles.css was read as ${css.length} characters without a :root block. Under Vitest a ` +
        "?raw CSS import is empty unless vite.config.ts sets test.css.include: [/styles\\.css/].",
    );
  }
  const rules = parseRules(css);
  return { rules, tokens: rootTokens(rules) };
}
