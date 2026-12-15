import { describe, expect, it } from "vitest";
import { createSseParser } from "./sse.ts";

type Message = [event: string, data: string];

function collect(): { messages: Message[]; feed: (chunk: string) => void } {
  const messages: Message[] = [];
  const feed = createSseParser((event, data) => messages.push([event, data]));
  return { messages, feed };
}

function parseAll(chunks: string[]): Message[] {
  const { messages, feed } = collect();
  for (const chunk of chunks) {
    feed(chunk);
  }
  return messages;
}

/** Every way of cutting `text` into pieces of `size` characters. */
function chunked(text: string, size: number): string[] {
  const chunks: string[] = [];
  for (let start = 0; start < text.length; start += size) {
    chunks.push(text.slice(start, start + size));
  }
  return chunks;
}

const TURN =
  'event: tool_call\ndata: {"call_id":"c1","name":"get_order","arguments":"{\\"order_id\\":1002}"}\n\n' +
  ": ping\n\n" +
  'event: tool_result\ndata: {"call_id":"c1","name":"get_order","ok":true,"error":null}\n\n' +
  'event: reply\ndata: {"text":"Delivered — merci ☕","outcome":"answered"}\n\n';

const TURN_MESSAGES: Message[] = [
  ["tool_call", '{"call_id":"c1","name":"get_order","arguments":"{\\"order_id\\":1002}"}'],
  ["tool_result", '{"call_id":"c1","name":"get_order","ok":true,"error":null}'],
  ["reply", '{"text":"Delivered — merci ☕","outcome":"answered"}'],
];

describe("createSseParser", () => {
  it("dispatches a named event on the blank line", () => {
    expect(parseAll(['event: reply\ndata: {"text":"hi"}\n\n'])).toEqual([["reply", '{"text":"hi"}']]);
  });

  it("does not dispatch before the blank line arrives", () => {
    expect(parseAll(["event: reply\ndata: x\n"])).toEqual([]);
  });

  it("names an event without an event field message", () => {
    expect(parseAll(["data: plain\n\n"])).toEqual([["message", "plain"]]);
  });

  it("ignores ping comment lines", () => {
    expect(parseAll([": ping\n\n", ":\n\n", "event: reply\n: keep-alive\ndata: x\n\n"])).toEqual([
      ["reply", "x"],
    ]);
  });

  it("joins multi-line data with a line feed", () => {
    expect(parseAll(["event: reply\ndata: first\ndata: second\ndata:\n\n"])).toEqual([
      ["reply", "first\nsecond\n"],
    ]);
  });

  it("accepts CRLF line endings", () => {
    expect(parseAll(["event: reply\r\ndata: a\r\ndata: b\r\n\r\n"])).toEqual([["reply", "a\nb"]]);
  });

  it("accepts lone CR line endings", () => {
    expect(parseAll(["event: reply\rdata: a\r\r"])).toEqual([["reply", "a"]]);
  });

  it("treats a CRLF split across two chunks as one line ending", () => {
    expect(parseAll(["event: reply\r", "\ndata: a\r", "\n\r", "\n"])).toEqual([["reply", "a"]]);
  });

  it("drops only one space after the colon", () => {
    expect(parseAll(["data:  two spaces\n\n", "data:none\n\n"])).toEqual([
      ["message", " two spaces"],
      ["message", "none"],
    ]);
  });

  it("does not dispatch an event that has no data", () => {
    expect(parseAll(["event: reply\n\n"])).toEqual([]);
  });

  it("resets the event name after each dispatch", () => {
    expect(parseAll(["event: reply\ndata: a\n\ndata: b\n\n"])).toEqual([
      ["reply", "a"],
      ["message", "b"],
    ]);
  });

  it("ignores id, retry and unknown fields", () => {
    expect(parseAll(["id: 7\nretry: 100\nfoo: bar\nevent: reply\ndata: x\n\n"])).toEqual([["reply", "x"]]);
  });

  it("passes unknown event names through for the caller to skip", () => {
    expect(parseAll(["event: surprise\ndata: {}\n\n"])).toEqual([["surprise", "{}"]]);
  });

  it("strips a leading byte order mark", () => {
    expect(parseAll(["﻿event: reply\ndata: x\n\n"])).toEqual([["reply", "x"]]);
  });

  it("never dispatches an event left incomplete at the end of the stream", () => {
    expect(parseAll(["event: reply\ndata: done\n\nevent: reply\ndata: cut off"])).toEqual([["reply", "done"]]);
  });

  it("gives the same events whatever size the chunks are", () => {
    expect(parseAll([TURN])).toEqual(TURN_MESSAGES);
    for (let size = 1; size <= TURN.length; size += 1) {
      expect(parseAll(chunked(TURN, size)), `chunk size ${size}`).toEqual(TURN_MESSAGES);
    }
  });

  it("gives the same events with CRLF endings at every chunk size", () => {
    const crlf = TURN.replace(/\n/g, "\r\n");
    for (let size = 1; size <= crlf.length; size += 1) {
      expect(parseAll(chunked(crlf, size)), `chunk size ${size}`).toEqual(TURN_MESSAGES);
    }
  });

  it("gives the same events with lone CR endings at every chunk size", () => {
    const cr = TURN.replace(/\n/g, "\r");
    for (let size = 1; size <= cr.length; size += 1) {
      expect(parseAll(chunked(cr, size)), `chunk size ${size}`).toEqual(TURN_MESSAGES);
    }
  });
});
