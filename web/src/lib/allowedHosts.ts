// Parses ALLOWED_HOSTS for vite preview's host check. Read by vite.config.ts at start-up,
// never by the app. Kept free of imports so both the Node config and Vitest can load it.

// Plain host names only: dot-separated labels of letters, digits and inner hyphens. This
// refuses wildcards, ports, schemes, paths, spaces and vite's leading-dot form (which would
// allow every subdomain), so a typo cannot quietly widen what the server answers to.
const HOST_NAME = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*$/;
const MAX_HOST_NAME_LENGTH = 253;

// The message names the variable but never echoes its value, so nothing pasted into it by
// mistake lands in the logs.
export const ALLOWED_HOSTS_ERROR =
  "ALLOWED_HOSTS must be a comma-separated list of plain host names " +
  "(no scheme, port, path, wildcard or spaces)";

/**
 * Returns the extra host names vite preview may answer to, or undefined when none are
 * set, so vite's default check (localhost names and IP addresses only) stays exactly as is.
 * Never returns `true`: allowing every host would open the server to DNS rebinding.
 */
export function parseAllowedHosts(value: string | undefined): string[] | undefined {
  if (value === undefined) return undefined;
  // Browsers send the Host header in lower case and vite compares names exactly.
  const names = value
    .split(",")
    .map((name) => name.trim().toLowerCase())
    .filter((name) => name !== "");
  if (names.length === 0) return undefined;
  for (const name of names) {
    if (name.length > MAX_HOST_NAME_LENGTH || !HOST_NAME.test(name)) {
      throw new Error(ALLOWED_HOSTS_ERROR);
    }
  }
  return [...new Set(names)];
}
