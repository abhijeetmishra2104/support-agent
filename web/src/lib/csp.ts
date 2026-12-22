// The Content-Security-Policy the web server sends, and the API origins it lets the page
// call. Read by vite.config.ts and by the production web server's config, never by the app.
// Kept free of imports so the Node config, Node scripts and Vitest can all load it.

// Defaults match docker compose's published ports. These are host URLs: the browser,
// not the web server, makes the calls.
export const DEFAULT_AGENT_API_URL = "http://localhost:8001";
export const DEFAULT_STORE_API_URL = "http://localhost:8000";

/** The origin of `value`, or of `fallback` when it is unset or blank. Throws, naming the
 * variable but not echoing its value, unless it is an absolute http(s) URL. */
export function originOf(name: string, value: string | undefined, fallback: string): string {
  const raw = value === undefined || value.trim() === "" ? fallback : value.trim();
  let url: URL;
  try {
    url = new URL(raw);
  } catch {
    throw new Error(`${name} must be an absolute http(s) URL`);
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") {
    throw new Error(`${name} must use http or https`);
  }
  // Only the origin reaches the policy, so a crafted value cannot add directives.
  return url.origin;
}

/** The page may load only its own files and call only itself and `connectOrigins`. */
export function contentSecurityPolicy(connectOrigins: string[]): string {
  return [
    "default-src 'self'",
    `connect-src 'self' ${connectOrigins.join(" ")}`,
    "object-src 'none'",
    "base-uri 'none'",
    "frame-ancestors 'none'",
    "form-action 'none'",
  ].join("; ");
}
