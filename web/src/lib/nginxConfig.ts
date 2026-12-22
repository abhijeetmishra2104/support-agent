// Renders the production web server's nginx config from the same settings vite preview
// reads: the two API URLs (for the Content-Security-Policy) and ALLOWED_HOSTS (for
// server_name). Run at image build time by scripts/write-nginx-config.ts, never by the app.
// Imports only modules that are themselves import-free, so plain `node` can load it.

import { parseAllowedHosts } from "./allowedHosts.ts";
import { DEFAULT_AGENT_API_URL, DEFAULT_STORE_API_URL, contentSecurityPolicy, originOf } from "./csp.ts";

/** The names nginx always answers to, as vite preview does. Other hosts get a 400. */
export const BASE_SERVER_NAMES: readonly string[] = ["localhost", "127.0.0.1"];

export interface NginxSettings {
  agentApiUrl: string | undefined;
  storeApiUrl: string | undefined;
  allowedHosts: string | undefined;
}

export type NginxValues = Record<"SERVER_NAMES" | "CONTENT_SECURITY_POLICY", string>;

/**
 * The base names followed by ALLOWED_HOSTS' names, without repeats. parseAllowedHosts
 * throws on anything that is not a plain host name, so no space, semicolon or line break
 * can reach server_name and add a directive.
 */
export function serverNames(allowedHosts: string | undefined): string[] {
  const listed = parseAllowedHosts(allowedHosts) ?? [];
  return [...new Set([...BASE_SERVER_NAMES, ...listed])];
}

/** The values the two templates use. Throws, naming the variable, on a bad setting. */
export function nginxValues(settings: NginxSettings): NginxValues {
  const agentOrigin = originOf("VITE_AGENT_API_URL", settings.agentApiUrl, DEFAULT_AGENT_API_URL);
  const storeOrigin = originOf("VITE_STORE_API_URL", settings.storeApiUrl, DEFAULT_STORE_API_URL);
  return {
    SERVER_NAMES: serverNames(settings.allowedHosts).join(" "),
    // Origins only (scheme, host, port), so the value is safe inside nginx's double quotes.
    CONTENT_SECURITY_POLICY: contentSecurityPolicy([agentOrigin, storeOrigin]),
  };
}

const TOKEN = /@([A-Z][A-Z0-9_]*)@/g;
const ANY_TOKEN = /@[A-Z][A-Z0-9_]*@/;

/**
 * Replaces every `@NAME@` in `template` with `values[NAME]`, inserted literally. Throws on
 * a token with no value, and on any token left after the single pass (one a value brought
 * in), so a half-rendered config never reaches nginx.
 */
export function renderTemplate(template: string, values: Record<string, string>): string {
  // A replacer function, not a replacement string, so "$&" or "$1" in a value stays as is.
  const rendered = template.replace(TOKEN, (_token, name: string) => {
    const value = Object.hasOwn(values, name) ? values[name] : undefined;
    if (value === undefined) throw new Error(`no value for the template token @${name}@`);
    return value;
  });
  if (ANY_TOKEN.test(rendered)) throw new Error("a template token was left after rendering");
  return rendered;
}
