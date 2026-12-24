import react from "@vitejs/plugin-react";
import { loadEnv } from "vite";
import { defineConfig } from "vitest/config";
import { parseAllowedHosts } from "./src/lib/allowedHosts.ts";
import {
  DEFAULT_AGENT_API_URL,
  DEFAULT_STORE_API_URL,
  contentSecurityPolicy,
  originOf,
} from "./src/lib/csp.ts";

const PORT = 5173;

// Only web/ is searched for .env files, so the repository's root .env (which holds the
// API key) can never be read into the bundle.
const envDir = import.meta.dirname;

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
      // The stylesheet tests import styles.css?raw; without this Vitest hands them an
      // empty string for every CSS file.
      css: { include: [/styles\.css/] },
    },
  };
});
