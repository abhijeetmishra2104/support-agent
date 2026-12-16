# The web UI: a production build served by `vite preview`, which also sends the
# Content-Security-Policy from vite.config.ts.
# Node 26 LTS on Alpine, pinned by digest (multi-arch index) as well as tag, so a re-pushed
# tag changes nothing.
FROM node:26.15.0-alpine3.25@sha256:86e5f875d14818ce8131f24a3e8936c20694140045b8f03b645e60534852424e

WORKDIR /app
RUN chown node:node /app
USER node

COPY --chown=node:node package.json package-lock.json ./
RUN npm ci --no-audit --no-fund

COPY --chown=node:node . .

# Host URLs, not service names: the browser makes the calls, so they must be what the
# browser can reach. They are public and baked into the bundle at build time; vite.config.ts
# also reads them at start-up to build the policy's connect-src.
ARG VITE_AGENT_API_URL=http://localhost:8001
ARG VITE_STORE_API_URL=http://localhost:8000
ENV VITE_AGENT_API_URL=${VITE_AGENT_API_URL} \
    VITE_STORE_API_URL=${VITE_STORE_API_URL}

# The secret scan runs inside the image build, so an image with a leaked key never exists.
RUN npm run build && npm run check:bundle

EXPOSE 5173
CMD ["node", "node_modules/vite/bin/vite.js", "preview", "--host", "0.0.0.0"]
