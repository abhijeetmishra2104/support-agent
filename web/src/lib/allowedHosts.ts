// Parses ALLOWED_HOSTS for vite preview's host check. Read by vite.config.ts at start-up,
// never by the app. Kept free of imports so both the Node config and Vitest can load it.
// The store and the agent parse the same variable with the same rules (check_allowed_hosts
// in their config modules), so a value either starts all three services or stops all three.

// One DNS name (dot-separated labels of letters, digits and inner hyphens) or an IPv4
// address, which has the same shape. This refuses wildcards, ports, schemes, paths, spaces
// and vite's leading-dot form (which would allow every subdomain), so a typo cannot quietly
// widen what the server answers to.
const HOST_NAME =
  /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*$/;
const MAX_HOST_NAME_LENGTH = 253;
export const MAX_ALLOWED_HOSTS = 20;

// The message names the variable but never echoes its value, so nothing pasted into it by
// mistake lands in the logs. Same wording as the store's and the agent's.
export const ALLOWED_HOSTS_ERROR =
  "ALLOWED_HOSTS must be a comma-separated list of at most 20 host names or IPv4 " +
  "addresses, such as chat.example.com, with no wildcard, port or scheme.";

/**
 * Returns the extra host names vite preview may answer to, or undefined when the value is
 * unset or blank, so vite's default check (localhost names and IP addresses only) stays
 * exactly as is. Any other value must be a list of valid names with no empty entry (as in
 * `a,,b` or a trailing comma) and at most 20 entries, or this throws.
 * Never returns `true`: allowing every host would open the server to DNS rebinding.
 */
export function parseAllowedHosts(value: string | undefined): string[] | undefined {
  const text = (value ?? "").trim();
  if (text === "") return undefined;
  // Browsers send the Host header in lower case and vite compares names exactly.
  const names = text.split(",").map((name) => name.trim().toLowerCase());
  // Counted before repeats are dropped, as the store and the agent count them.
  if (names.length > MAX_ALLOWED_HOSTS) throw new Error(ALLOWED_HOSTS_ERROR);
  for (const name of names) {
    // An empty entry fails the pattern, so `a,,b` and `a,` are refused here.
    if (name.length > MAX_HOST_NAME_LENGTH || !HOST_NAME.test(name)) {
      throw new Error(ALLOWED_HOSTS_ERROR);
    }
  }
  return [...new Set(names)];
}
