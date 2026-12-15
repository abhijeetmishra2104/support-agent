/**
 * A server-sent events parser for streams read through fetch. EventSource cannot be used:
 * it only sends GET, and a message is sent with POST.
 *
 * Follows the WHATWG event stream rules: lines end in LF, CRLF or CR; a blank line
 * dispatches the event; "data" lines are joined with LF; lines starting with ":" are
 * comments (the server's keep-alive pings); one space after the field's colon is dropped;
 * "id" and "retry" are ignored because a turn is never resumed. Chunks may split anywhere,
 * even between the CR and LF of one line ending. An event still incomplete when the
 * stream ends is never dispatched, as the rules require.
 */
export function createSseParser(
  onMessage: (event: string, data: string) => void,
): (chunk: string) => void {
  let buffer = "";
  let eventName = "";
  let dataLines: string[] = [];
  let started = false;
  // The previous chunk ended in CR, so an LF at the start of this one ends the same line.
  let afterCarriageReturn = false;

  function dispatch(): void {
    if (dataLines.length > 0) {
      onMessage(eventName === "" ? "message" : eventName, dataLines.join("\n"));
    }
    eventName = "";
    dataLines = [];
  }

  function processLine(line: string): void {
    if (line === "") {
      dispatch();
      return;
    }
    if (line.startsWith(":")) {
      return;
    }
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) {
      value = value.slice(1);
    }
    if (field === "event") {
      eventName = value;
    } else if (field === "data") {
      dataLines.push(value);
    }
  }

  return (chunk: string): void => {
    let text = chunk;
    if (!started && text.length > 0) {
      started = true;
      if (text.startsWith("\uFEFF")) {
        text = text.slice(1);
      }
    }
    if (afterCarriageReturn && text.length > 0) {
      afterCarriageReturn = false;
      if (text.startsWith("\n")) {
        text = text.slice(1);
      }
    }
    buffer += text;

    let lineStart = 0;
    for (let index = 0; index < buffer.length; index += 1) {
      const char = buffer[index];
      if (char !== "\n" && char !== "\r") {
        continue;
      }
      processLine(buffer.slice(lineStart, index));
      if (char === "\r") {
        if (index + 1 === buffer.length) {
          afterCarriageReturn = true;
        } else if (buffer[index + 1] === "\n") {
          index += 1;
        }
      }
      lineStart = index + 1;
    }
    buffer = buffer.slice(lineStart);
  };
}
