import { ApiError, agentApi, storeApi, type Service } from "../api/client.ts";
import { usePolling } from "../hooks/usePolling.ts";

const HEALTH_INTERVAL_MS = 10_000;

const LABELS: Record<Service, string> = {
  agent: "Agent API",
  store: "Store API",
};

function problem(service: Service, error: unknown): string | null {
  if (error === null || error === undefined) {
    return null;
  }
  if (error instanceof ApiError && error.status !== null) {
    return `${LABELS[service]} is not responding normally (HTTP ${error.status}).`;
  }
  return `${LABELS[service]} unreachable.`;
}

/** One line under the top bar, on every view, when either service is down. Each view
 * still shows its own error; this line says which service to start. */
export function ServiceStatus() {
  const agent = usePolling(() => agentApi.health(), HEALTH_INTERVAL_MS);
  const store = usePolling(() => storeApi.health(), HEALTH_INTERVAL_MS);
  const problems = [problem("agent", agent.error), problem("store", store.error)].filter(
    (line): line is string => line !== null,
  );
  if (problems.length === 0) {
    return null;
  }
  return (
    <p className="service-status" role="alert">
      {problems.join(" ")}
    </p>
  );
}
