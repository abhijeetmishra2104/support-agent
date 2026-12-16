import react from "@vitejs/plugin-react";
import { loadEnv } from "vite";
import { defineConfig } from "vitest/config";
import { parseAllowedHosts } from "./src/lib/allowedHosts.ts";

// Defaults match docker compose's published ports. These are host URLs: the browser,
// not the web server, makes the calls.
const DEFAULT_AGENT_API_URL = "http://localhost:8001";
const DEFAULT_STORE_API_URL = "http://localhost:8000";
const PORT = 5173;

// Only web/ is searched for .env files, so the repository's root .env (which holds the
// API key) can never be read into the bundle.
const envDir = import.meta.dirname;

function originOf(name: string, value: string | undefined, fallback: string): string {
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

function contentSecurityPolicy(connectOrigins: string[]): string {
  return [
    "default-src 'self'",
    `connect-src 'self' ${connectOrigins.join(" ")}`,
    "object-src 'none'",
    "base-uri 'none'",
    "frame-ancestors 'none'",
    "form-action 'none'",
  ].join("; ");
}

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, envDir, "VITE_");
  const agentOrigin = originOf("VITE_AGENT_API_URL", env.VITE_AGENT_API_URL, DEFAULT_AGENT_API_URL);
  const storeOrigin = originOf("VITE_STORE_API_URL", env.VITE_STORE_API_URL, DEFAULT_STORE_API_URL);
  // Read from the process, not loadEnv: it configures the server at start-up and never
  // reaches the bundle. Unset leaves vite's default host check untouched.
  const allowedHosts = parseAllowedHosts(process.env.ALLOWED_HOSTS);

  return {
    plugins: [react()],
    envDir,
    server: { port: PORT, strictPort: true },
    preview: {
      port: PORT,
      strictPort: true,
      ...(allowedHosts === undefined ? {} : { allowedHosts }),
      headers: {
        "Content-Security-Policy": contentSecurityPolicy([agentOrigin, storeOrigin]),
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
      },
    },
    test: {
      environment: "jsdom",
      setupFiles: ["src/test/setup.ts"],
      include: ["src/**/*.test.{ts,tsx}"],
    },
  };
});
