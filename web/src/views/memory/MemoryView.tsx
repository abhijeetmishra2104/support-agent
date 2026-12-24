import { useEffect, useRef, useState } from "react";
import { ApiError, agentApi, errorMessage } from "../../api/client.ts";
import type { Memory } from "../../api/types.ts";
import { Empty, ErrorMessage, Loading } from "../../components/Status.tsx";
import { ViewHeading } from "../../components/ViewHeading.tsx";
import { usePolling } from "../../hooks/usePolling.ts";
import { plural } from "../../lib/format.ts";
import { formatDate } from "../../lib/time.ts";

interface MemoryViewProps {
  focusHeading: boolean;
  /** The signed-in customer: the agent answers 404 for anyone else's memories. */
  customerId: number;
}

export function MemoryView({ focusHeading, customerId }: MemoryViewProps) {
  return (
    <section className="view view-memory" aria-labelledby="view-heading">
      <ViewHeading focusOnMount={focusHeading} visuallyHidden>
        Memory
      </ViewHeading>
      <div className="column memory-column">
        <div className="page-intro">
          <p className="page-title">What Harbor remembers</p>
          <p className="hint">What the agent remembers about you across conversations.</p>
        </div>
        {/* Keyed by customer, so a pending confirmation or error never carries over. */}
        <CustomerMemories key={customerId} customerId={customerId} />
      </div>
    </section>
  );
}

function CustomerMemories({ customerId }: { customerId: number }) {
  const memories = usePolling(() => agentApi.listMemories(customerId), null, String(customerId));
  const [deletingId, setDeletingId] = useState<number | null>(null);
  const [confirming, setConfirming] = useState(false);
  const [deletingAll, setDeletingAll] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const confirmRef = useRef<HTMLButtonElement>(null);
  const deleteAllRef = useRef<HTMLButtonElement>(null);
  const list = memories.data?.memories;
  const busy = deletingId !== null || deletingAll;

  // Focus follows the confirmation step: onto Confirm when it appears.
  useEffect(() => {
    if (confirming) {
      confirmRef.current?.focus();
    }
  }, [confirming]);

  async function deleteOne(memory: Memory): Promise<void> {
    setDeletingId(memory.id);
    setActionError(null);
    setNotice(null);
    try {
      await agentApi.deleteMemory(customerId, memory.id);
      setNotice("Memory deleted.");
    } catch (error: unknown) {
      // Already gone (deleted elsewhere, or replaced by a newer memory): the reload shows
      // the current list, which is what the person wanted.
      if (!(error instanceof ApiError && error.status === 404)) {
        setActionError(`The memory could not be deleted. ${errorMessage(error)}`);
      }
    } finally {
      setDeletingId(null);
      memories.refresh();
    }
  }

  async function deleteAll(): Promise<void> {
    setConfirming(false);
    setDeletingAll(true);
    setActionError(null);
    setNotice(null);
    try {
      const result = await agentApi.deleteAllMemories(customerId);
      setNotice(`${plural(result.deleted, "memory", "memories")} deleted.`);
    } catch (error: unknown) {
      setActionError(`The memories could not be deleted. ${errorMessage(error)}`);
    } finally {
      setDeletingAll(false);
      memories.refresh();
    }
  }

  function cancel(): void {
    setConfirming(false);
    deleteAllRef.current?.focus();
  }

  return (
    <div className="memories">
      {memories.loading && <Loading>Loading memories…</Loading>}
      {memories.error !== null && (
        <ErrorMessage message={`Memories could not be loaded. ${errorMessage(memories.error)}`} onRetry={memories.refresh} />
      )}
      {actionError !== null && <ErrorMessage message={actionError} />}
      {notice !== null && (
        <p className="status status-ok" role="status">
          {notice}
        </p>
      )}
      {list !== undefined && list.length === 0 && (
        <Empty>No memories for this customer. End a conversation in Chat to save some.</Empty>
      )}
      {list !== undefined && list.length > 0 && (
        <>
          <div className="toolbar memory-toolbar">
            {!confirming && (
              <p className="memory-count">{plural(list.length, "memory", "memories")}</p>
            )}
            {!confirming ? (
              <button
                type="button"
                className="danger"
                ref={deleteAllRef}
                disabled={busy}
                onClick={() => setConfirming(true)}
              >
                Delete all
              </button>
            ) : (
              <div className="confirm" role="group" aria-label="Confirm deleting every memory">
                <p className="confirm-text">
                  Delete all {plural(list.length, "memory", "memories")} for this customer? This cannot be undone.
                </p>
                <button type="button" className="danger" ref={confirmRef} onClick={() => void deleteAll()}>
                  Confirm delete all
                </button>
                <button type="button" onClick={cancel}>
                  Cancel
                </button>
              </div>
            )}
          </div>
          <ul className="memory-list">
            {list.map((memory) => (
              <MemoryItem
                key={memory.id}
                memory={memory}
                deleting={deletingId === memory.id}
                disabled={busy}
                onDelete={() => void deleteOne(memory)}
              />
            ))}
          </ul>
        </>
      )}
    </div>
  );
}

interface MemoryItemProps {
  memory: Memory;
  deleting: boolean;
  disabled: boolean;
  onDelete: () => void;
}

function MemoryItem({ memory, deleting, disabled, onDelete }: MemoryItemProps) {
  const textId = `memory-${memory.id}-text`;
  return (
    <li className="memory">
      <p className="memory-meta">
        <span className="badge">{memory.type}</span>{" "}
        <span>
          {memory.source_conversation_id === null
            ? "source conversation unknown"
            : `from conversation #${memory.source_conversation_id}`}
        </span>{" "}
        · <span>saved {formatDate(memory.created_at)}</span>
      </p>
      <p id={textId} className="memory-text text">
        {memory.text}
      </p>
      <button type="button" className="quiet danger" aria-describedby={textId} disabled={disabled} onClick={onDelete}>
        {deleting ? "Deleting…" : "Delete"}
      </button>
    </li>
  );
}
