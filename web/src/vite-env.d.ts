/// <reference types="vite/client" />

// Public, non-secret settings baked into the build. Only VITE_* variables reach the
// bundle, and only from .env files in web/ or the build environment.
interface ImportMetaEnv {
  readonly VITE_AGENT_API_URL?: string;
  readonly VITE_STORE_API_URL?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
