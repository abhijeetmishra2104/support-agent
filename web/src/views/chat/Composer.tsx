import { useId, type FormEvent, type KeyboardEvent, type Ref } from "react";

export const MAX_MESSAGE_LENGTH = 4000;

interface ComposerProps {
  value: string;
  onChange: (value: string) => void;
  onSend: () => void;
  /** False until a conversation exists, and after it ends. */
  enabled: boolean;
  /** True while a reply is streaming: typing is allowed, sending is not. */
  busy: boolean;
  textareaRef: Ref<HTMLTextAreaElement>;
}

/** The message box. Enter sends and Shift+Enter starts a new line, as in most chat apps. */
export function Composer({ value, onChange, onSend, enabled, busy, textareaRef }: ComposerProps) {
  const id = useId();
  const hintId = useId();
  const canSend = enabled && !busy && value.trim() !== "";

  function submit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault();
    if (canSend) {
      onSend();
    }
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>): void {
    // isComposing: Enter that confirms an input-method candidate must not send.
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      if (canSend) {
        onSend();
      }
    }
  }

  return (
    <form className="composer" onSubmit={submit}>
      <label htmlFor={id} className="visually-hidden">
        Message
      </label>
      <textarea
        id={id}
        ref={textareaRef}
        value={value}
        rows={2}
        maxLength={MAX_MESSAGE_LENGTH}
        disabled={!enabled}
        placeholder="Message Harbor…"
        autoComplete="off"
        aria-describedby={hintId}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={onKeyDown}
      />
      <div className="composer-row">
        <p id={hintId} className="composer-hint">
          Enter sends, Shift+Enter starts a new line.{" "}
          <span className="composer-count">
            {value.length}/{MAX_MESSAGE_LENGTH}
          </span>
        </p>
        <button type="submit" className="send-button" disabled={!canSend}>
          <svg aria-hidden="true" focusable="false" viewBox="0 0 16 16" width="16" height="16" className="icon">
            <path d="M8 13V3M3.5 7.5 8 3l4.5 4.5" />
          </svg>
          <span className="visually-hidden">Send</span>
        </button>
      </div>
    </form>
  );
}
