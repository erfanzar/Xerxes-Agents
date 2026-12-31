// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from "bun:test";
import { mkdtemp } from "node:fs/promises";
import { connect } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { AcpTurnTranscriptRecorder, DaemonServer, projectedHistoryPage } from "../src/daemon/server.js";
import type { DaemonSession } from "../src/daemon/runtime.js";
import { summarizeTranscriptRepair } from "../src/session/resumeRepair.js";
import { waitUntil } from "./support/tempWorkspace.js";

class FakeSocket {
  destroyed = false;
  readonly written: string[] = [];
  writable = true;
  write(data: string): boolean { this.written.push(data); return this.writable }
  end(data: string, callback?: () => void): void {
    this.written.push(data); callback?.(); this.destroyed = true
  }
  destroy(): void { this.destroyed = true; }
}

interface FakeConnection {
  activeSessionKey: string; buffer: string; pendingRequestBytes: number; pendingRequestCount: number; queuedOutputBytes: number; outputQueue: string[];
  outputBlocked: boolean; queue: Promise<void>; readonly socket: FakeSocket
}

function fakeConnection(socket: FakeSocket): FakeConnection {
  return {
    activeSessionKey: "tui:test", buffer: "", pendingRequestBytes: 0, pendingRequestCount: 0, queuedOutputBytes: 0, outputQueue: [], outputBlocked: false,
    queue: Promise.resolve(), socket
  };
}

function frameSender(
  server: DaemonServer,
): (connection: FakeConnection, frame: object) => void {
  const raw = (server as unknown as Record<string, unknown>).sendSocketFrame as
    | ((this: DaemonServer, connection: FakeConnection, frame: object) => void)
    | undefined;
  if (!raw) throw new Error("sendSocketFrame not found on DaemonServer"); return raw.bind(server)
}

async function startedServer(maxSocketOutputBytes: number): Promise<{ server: DaemonServer; dispose: () => Promise<void>; }> {
  const directory = await mkdtemp(join(tmpdir(), "xerxes-socket-guard-"));
  const server = new DaemonServer({ socketPath: join(directory, "daemon.sock"), maxSocketOutputBytes });
  return { server, dispose: async () => { await server.stop(); } };
}

test("an oversized response fails only that request: a correlated error, and the connection stays open", async () => {
  const { server, dispose } = await startedServer(256);
  try {
    const socket = new FakeSocket(); const connection = fakeConnection(socket)
    frameSender(server)(connection, { jsonrpc: "2.0", id: 7, ok: true, result: { transcript: "x".repeat(1_024) } }); expect(socket.written).toHaveLength(1)
    const failure = JSON.parse(socket.written[0]?.trim() ?? "{}") as { error?: { code?: number; message?: string }; id?: unknown; jsonrpc?: string; };
    expect(failure.jsonrpc).toBe("2.0"); expect(failure.id).toBe(7); expect(failure.error?.message).toContain("response exceeds socket output limit")
    expect(typeof failure.error?.code).toBe("number"); expect(socket.destroyed).toBe(false)
    frameSender(server)(connection, { jsonrpc: "2.0", id: 8, ok: true }); expect(socket.written).toHaveLength(2); expect(socket.destroyed).toBe(false)
  } finally {
    await dispose();
  }
});

test("an oversized event frame destroys the connection without inventing an error id", async () => {
  const { server, dispose } = await startedServer(256);
  try {
    const socket = new FakeSocket(); const connection = fakeConnection(socket)
    frameSender(server)(connection, { jsonrpc: "2.0", method: "event", params: { type: "turn_end", payload: { text: "y".repeat(1_024) } } });
    expect(socket.written).toHaveLength(0); expect(socket.destroyed).toBe(true)
  } finally {
    await dispose();
  }
});

test("frames under the cap still flow normally through write and queue", async () => {
  const { server, dispose } = await startedServer(512);
  try {
    const socket = new FakeSocket(); const connection = fakeConnection(socket); const send = frameSender(server)
    send(connection, { jsonrpc: "2.0", id: 1, ok: true }); expect(socket.written).toHaveLength(1); expect(connection.outputQueue).toHaveLength(0)

    socket.writable = false; socket.written.length = 0; send(connection, { jsonrpc: "2.0", id: 2, ok: true }); expect(socket.written).toHaveLength(1) // attempted write still lands
    send(connection, { jsonrpc: "2.0", id: 3, ok: true }); expect(connection.outputQueue).toHaveLength(1)
    expect(connection.queuedOutputBytes).toBeGreaterThan(0);

    send(connection, { jsonrpc: "2.0", id: 4, ok: true, result: { blob: "z".repeat(440) } }); expect(socket.destroyed).toBe(true)
    expect(socket.written.at(-1)).toContain("response exceeds socket output limit");
  } finally {
    await dispose();
  }
});

test("AcpTurnTranscriptRecorder keeps parallel interleaved tool results paired with their declaring assistant turn", () => {
  const recorder = new AcpTurnTranscriptRecorder(); recorder.addUser("Run two tools and narrate in parallel"); recorder.addThought("Launching both tools.")
  recorder.addToolCall("t1", "exec_command", '{"cmd":"one"}'); recorder.addToolCall("t2", "exec_command", '{"cmd":"two"}')
  recorder.addToolResult(
    { role: "tool", tool_call_id: "t1", name: "exec_command", content: "out-1", duration_ms: 10 },
    { toolCallId: "t1", name: "exec_command", inputs: { cmd: "one" }, result: "out-1", permitted: true, durationMs: 10 },
  );
  recorder.addThought("Waiting for t2 while starting t3."); recorder.addToolCall("t3", "exec_command", '{"cmd":"three"}')
  recorder.addToolResult(
    { role: "tool", tool_call_id: "t2", name: "exec_command", content: "out-2", duration_ms: 40 },
    { toolCallId: "t2", name: "exec_command", inputs: { cmd: "two" }, result: "out-2", permitted: true, durationMs: 40 },
  );
  recorder.addToolResult(
    { role: "tool", tool_call_id: "t3", name: "exec_command", content: "out-3", duration_ms: 20 },
    { toolCallId: "t3", name: "exec_command", inputs: { cmd: "three" }, result: "out-3", permitted: true, durationMs: 20 },
  );
  recorder.addText("All three finished."); const session = { messages: [], toolExecutions: [], thinkingContent: [] } as unknown as DaemonSession
  expect(recorder.commitTo(session)).toBe(true); const repair = summarizeTranscriptRepair(session.messages); expect(repair.malformedMessagesDropped).toBe(0)
  expect(repair.stats.orphanedToolRepliesDropped).toBe(0); expect(repair.stats.replaySentinelsInserted).toBe(0)
});

test("projectedHistoryPage bounds massive diffs, object tool arguments, and content blocks below the socket cap", () => {
  const huge = "x".repeat(600_000);
  const session = {
    id: "sess-huge",
    messages: [
      { role: "user", content: "edit huge files" },
      { role: "assistant", content: "", tool_calls: [{ id: "c1", type: "function", function: { name: "FileEditTool", arguments: { content: huge } } }] },
      { role: "tool", tool_call_id: "c1", content: huge },
    ],
    toolExecutions: [
      {
        toolCallId: "c1", name: "FileEditTool", inputs: { content: huge }, result: huge, diff: { path: "big.py", old_text: huge, new_text: huge },
        diffs: Array.from({ length: 12 }, (_, i) => ({ path: `f${i}.py`, old_text: huge, new_text: huge })),
        content_blocks: Array.from({ length: 20 }, () => ({ type: "text", text: huge })), permitted: true, durationMs: 50
      },
    ],
    thinkingContent: [],
  } as unknown as DaemonSession;
  const page = projectedHistoryPage(session, 100); const wireBytes = Buffer.byteLength(JSON.stringify(page), "utf8")
  expect(page.actions.length).toBeGreaterThan(0); expect(wireBytes).toBeLessThan(4 * 1024 * 1024)
});

async function socketServer() {
  const directory = await mkdtemp(join(tmpdir(), "xerxes-socket-drop-")), socketPath = join(directory, "daemon.sock");
  const server = new DaemonServer({ socketPath }), open = (server as unknown as { connections: Set<{ send(frame: object): void }> }).connections;
  await server.start();
  const client = async () => {
    const socket = connect({ path: socketPath, allowHalfOpen: true }); socket.on("error", () => {});
    await new Promise<void>(done => socket.once("connect", () => done())); await waitUntil(() => open.size === 1);
    return { socket, connection: [...open][0]! };
  };
  return { server, open, client };
}

test("a client that vanishes while the daemon is still sending is released", async () => {
  const { server, open, client } = await socketServer();
  try {
    for (const size of [10, 2_000_000]) {
      const { socket, connection } = await client();
      socket.destroy(); connection.send({ late: "x".repeat(size) });
      await waitUntil(() => open.size === 0);
    }
  } finally { await server.stop(); }
});

// A half-closed client on Bun 1.3 never receives the reply, whatever the daemon does.
test.skipIf(Bun.semver.satisfies(Bun.version, "<1.4.0"))("a client that only finished sending still gets a long reply", async () => {
  const { server, open, client } = await socketServer(), long = "x".repeat(2_000_000);
  try {
    const { socket, connection } = await client(); let received = 0;
    connection.send({ long }); socket.end(); await Bun.sleep(50);
    socket.on("data", chunk => { received += chunk.length; });
    await waitUntil(() => open.size === 0 && received > long.length);
  } finally { await server.stop(); }
});
