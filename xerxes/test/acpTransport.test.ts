// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { AcpAgentRunner } from '../src/acp/runner.js'
import { AcpServer } from '../src/acp/server.js'
import { AcpFrameByteCounter, MAX_ACP_FRAME_BYTES, StdioJsonRpcServer, serveACPStdio } from '../src/acp/transport.js'
import type { CompletionRequest, LlmClient, LlmDelta } from '../src/llms/client.js'

const enc = new TextEncoder()
const readableByteChunks = (chunks: readonly Uint8Array[]) => new ReadableStream<Uint8Array>({
  start(c) { for (const ch of chunks) c.enqueue(ch); c.close() },
})
const readableChunks = (chunks: readonly string[]) => readableByteChunks(chunks.map(c => enc.encode(c)))
const rpcLine = (body: Record<string, unknown>) => `${JSON.stringify({ jsonrpc: '2.0', ...body })}\n`
const noopServer = () => new AcpServer({ promptHandler: () => ({ ok: true }) })
async function runStdio(server: AcpServer, chunks: readonly string[]) {
  const output: string[] = []
  await serveACPStdio(server, readableChunks(chunks), l => { output.push(l) })
  return { output, frames: output.map(l => JSON.parse(l) as Record<string, unknown>) }
}

test('ACP stdio transport preserves NDJSON framing, aliases, streamed updates, and final result', async () => {
  const server = new AcpServer({
    promptHandler: async ({ text, emit }) => {
      if (emit) {
        await emit({ kind: 'text_delta', text: 'hello ' })
        await emit({ kind: 'text_delta', text })
        await emit({ kind: 'turn_end', output_tokens: 2, model: 'gpt-4o' })
      }
      return { ok: true, echo: text, output_tokens: 2 }
    },
    toolListProvider: () => [{ type: 'function', function: { name: 'echo', description: 'Echo text.', parameters: { type: 'object' } } }],
    modelListProvider: () => [{ id: 'gpt-4o', name: 'GPT-4o' }],
  })
  const sessionId = String(server.openSession('/tmp').session_id)
  const { frames } = await runStdio(server, [
    '{"jsonrpc":"2.0","id":1,"method":"initial',
    'ize","params":{"client_info":{"name":"editor"}}}\n',
    rpcLine({ id: 2, method: 'tools/list', params: {} }),
    rpcLine({ id: 3, method: 'session/prompt', params: { session_id: sessionId, text: 'world' } }),
  ])
  const byId = new Map(frames.filter(f => typeof f.id === 'number').map(f => [f.id, f]))
  expect(byId.get(1)?.result).toMatchObject({ server_name: 'xerxes', capabilities: { protocol_version: '0.9' } })
  expect(byId.get(2)?.result).toEqual([{ type: 'function', function: { name: 'echo', description: 'Echo text.', parameters: { type: 'object' } } }])
  expect(byId.get(3)?.result).toEqual({ ok: true, echo: 'world', output_tokens: 2 })

  const updates = frames.filter(f => f.method === 'session/update')
  expect(updates.map(f => (f.params as { event: { kind: string } }).event.kind)).toEqual(['text_delta', 'text_delta', 'turn_end'])
  expect(updates.map(f => (f.params as { event: { text?: string } }).event.text).filter(Boolean)).toEqual(['hello ', 'world'])
  expect(updates.every(f => (f.params as { session_id: string }).session_id === sessionId)).toBe(true)
  expect(updates.every(f => (f.params as { request_id: number }).request_id === 3)).toBe(true)
})

test('ACP respond_permission requires a strictly boolean allow parameter', async () => {
  const { frames } = await runStdio(noopServer(), [
    rpcLine({ id: 1, method: 'respond_permission', params: { permission_id: 'p1', allow: 'false' } }),
    rpcLine({ id: 2, method: 'respond_permission', params: { permission_id: 'p1', allow: 1 } }),
    rpcLine({ id: 3, method: 'respond_permission', params: { permission_id: 'p1', allow: false } }),
    rpcLine({ id: 4, method: 'permission/respond', params: { permission_id: 'p1', allow: true } }),
  ])
  const byId = new Map(frames.map(f => [f.id, f]))
  expect((byId.get(1)?.error as { code: number } | undefined)?.code).toBe(-32602)
  expect((byId.get(2)?.error as { code: number } | undefined)?.code).toBe(-32602)
  expect(byId.get(3)?.result).toEqual({ ok: false })
  expect(byId.get(4)?.result).toEqual({ ok: false })
})

test('ACP notifications with invalid params receive no response', async () => {
  const { output } = await runStdio(noopServer(), [
    rpcLine({ method: 'initialize', params: [] }),
    rpcLine({ method: 'respond_permission', params: { permission_id: 'p1', allow: 'false' } }),
  ])
  expect(output).toEqual([])
})

test('ACP treats an explicit null id as a request and omitted ids as notifications', async () => {
  const { frames } = await runStdio(noopServer(), [
    rpcLine({ id: null, method: 'initialize', params: {} }),
    rpcLine({ method: 'initialize', params: {} }),
    rpcLine({ id: null, method: 'does_not_exist', params: {} }),
    rpcLine({ method: 'does_not_exist', params: {} }),
  ])
  expect(frames).toHaveLength(2)
  expect(frames[0]).toMatchObject({ jsonrpc: '2.0', id: null, result: { server_name: 'xerxes' } })
  expect(frames[1]).toMatchObject({ jsonrpc: '2.0', id: null, error: { code: -32601 } })
})

test('ACP frame cap measures UTF-8 bytes rather than UTF-16 code units', async () => {
  const { frames } = await runStdio(noopServer(), [`{"jsonrpc":"2.0","id":1,"method":"initialize","padding":"${'😀'.repeat(Math.ceil(MAX_ACP_FRAME_BYTES / 4))}`])
  expect(frames).toHaveLength(1)
  expect((frames[0] as { error?: { code: number } }).error?.code).toBe(-32600)
  expect((frames[0] as { error?: { message: string } }).error?.message).toContain('maximum size')
}, 10_000)

test('ACP frame accounting scans fragmented multibyte input exactly once', async () => {
  const encoded = enc.encode(rpcLine({ id: 1, method: 'initialize', params: { client_info: { name: '编😀辑器' } } }))
  const counter = new AcpFrameByteCounter(encoded.byteLength)
  const fragments = [...encoded].map(b => Uint8Array.of(b))
  for (const f of fragments) counter.append(f)
  expect(counter.bytesScanned).toBe(encoded.byteLength)
  expect(counter.exceedsLimit).toBe(false)

  const output: string[] = []
  await serveACPStdio(noopServer(), readableByteChunks(fragments), l => { output.push(l) })
  expect(output).toHaveLength(1)
  expect(JSON.parse(output[0] ?? '{}')).toMatchObject({ jsonrpc: '2.0', id: 1, result: { server_name: 'xerxes' } })
})

test('ACP stdio transport reports parse and method errors but does not answer notifications', async () => {
  const output: string[] = []
  await new StdioJsonRpcServer(noopServer()).serve(readableChunks([
    '{not json}\n',
    rpcLine({ id: 1, method: 'does_not_exist', params: {} }),
    rpcLine({ method: 'does_not_exist', params: {} }),
    rpcLine({ id: 2, method: 'initialize', params: {} }),
  ]), l => { output.push(l) })
  const frames = output.map(l => JSON.parse(l) as Record<string, unknown>)
  expect(frames.filter(f => f.error).map(f => (f.error as { code: number }).code)).toEqual([-32700, -32601])
  expect(frames.some(f => f.id === 2 && f.result)).toBe(true)
  expect(frames.filter(f => f.id === undefined)).toHaveLength(0)
})

test('ACP EOF aborts active runner prompts before awaiting transport workers', async () => {
  const started = Promise.withResolvers<void>()
  const llm: LlmClient = {
    async *stream(_req: CompletionRequest, signal?: AbortSignal): AsyncGenerator<LlmDelta> {
      started.resolve()
      await new Promise<void>(r => { if (signal?.aborted) return r(); signal?.addEventListener('abort', () => r(), { once: true }) })
      throw signal?.reason ?? new Error('expected ACP shutdown cancellation')
    },
  }
  const server = new AcpServer({ runner: new AcpAgentRunner({ llm, model: 'test-model' }) })
  const sessionId = String(server.openSession('/tmp').session_id)
  const output: string[] = []
  const serving = serveACPStdio(server, readableChunks([rpcLine({ id: 1, method: 'session/prompt', params: { session_id: sessionId, text: 'wait' } })]), l => { output.push(l) })
  await started.promise
  await expect(Promise.race([serving.then(() => 'done'), Bun.sleep(500).then(() => 'timeout')])).resolves.toBe('done')
  expect(output.some(l => l.includes('ACP prompt cancelled'))).toBe(true)
})

test('ACP shutdown does not await a non-settling prompt handler', async () => {
  const started = Promise.withResolvers<void>()
  const neverSettles = Promise.withResolvers<unknown>()
  const server = new AcpServer({ promptHandler: () => { started.resolve(); return neverSettles.promise } })
  const sessionId = String(server.openSession('/tmp').session_id)
  let ctrl: ReadableStreamDefaultController<Uint8Array> | undefined
  const input = new ReadableStream<Uint8Array>({
    start(c) { ctrl = c; c.enqueue(enc.encode(rpcLine({ id: 1, method: 'session/prompt', params: { session_id: sessionId, text: 'wait forever' } }))) },
  })
  const output: string[] = []
  const serving = serveACPStdio(server, input, l => { output.push(l) })
  await started.promise
  ctrl?.enqueue(enc.encode(rpcLine({ id: 2, method: 'shutdown', params: {} })))
  ctrl?.close()

  await expect(Promise.race([serving.then(() => 'done'), Bun.sleep(500).then(() => 'timeout')])).resolves.toBe('done')
  const frames = output.map(l => JSON.parse(l) as Record<string, unknown>)
  expect(frames.find(f => f.id === 2)?.result).toEqual({ ok: true })
  expect(frames.some(f => f.id === 1)).toBe(false)
  expect(server.sessions.get(sessionId)?.cancelled).toBe(true)
})

test('ACP prompt worker cleanup observes writer rejection', async () => {
  const unhandled: unknown[] = []
  const onUnhandled = (r: unknown) => { unhandled.push(r) }
  process.on('unhandledRejection', onUnhandled)
  try {
    const server = new AcpServer({ promptHandler: async ({ emit }) => { await emit?.({ kind: 'text_delta', text: 'update' }); return { ok: true } } })
    const sessionId = String(server.openSession('/tmp').session_id)
    await serveACPStdio(server, readableChunks([rpcLine({ id: 1, method: 'session/prompt', params: { session_id: sessionId, text: 'write' } })]), async () => { throw new Error('writer rejected') })
    await Bun.sleep(20)
    expect(unhandled).toEqual([])
  } finally {
    process.removeListener('unhandledRejection', onUnhandled)
  }
})

test('ACP stdio transport rejects an unterminated oversized frame and stops reading', async () => {
  const output: string[] = []
  const input = new ReadableStream<Uint8Array>({
    start(c) { c.enqueue(enc.encode(`{"jsonrpc":"2.0","id":1,"padding":"${'x'.repeat(MAX_ACP_FRAME_BYTES)}`)) },
  })
  await expect(Promise.race([serveACPStdio(noopServer(), input, l => { output.push(l) }).then(() => 'done'), Bun.sleep(2_000).then(() => 'timeout')])).resolves.toBe('done')
  const frames = output.map(l => JSON.parse(l) as { error?: { code: number; message: string } })
  expect(frames).toHaveLength(1)
  expect(frames[0]?.error?.code).toBe(-32600)
  expect(frames[0]?.error?.message).toContain('maximum size')
}, 10_000)

test('ACP stdio transport accepts spec sessionId + prompt ContentBlock[] and session/cancel with sessionId', async () => {
  const receivedPrompts: Array<{ sessionId: string; text: string }> = []
  const server = new AcpServer({
    promptHandler: async ({ session, text, emit }) => {
      receivedPrompts.push({ sessionId: session.sessionId, text })
      await emit?.({ kind: 'text_delta', text: `echo:${text}` })
      return { ok: true, stopReason: 'end_turn' }
    },
  })
  const sessionId = String(server.openSession('/tmp').session_id)
  const { frames } = await runStdio(server, [
    rpcLine({
      id: 1, method: 'session/prompt',
      params: { sessionId, prompt: [{ type: 'text', text: 'line one' }, { type: 'resource', resource: { uri: 'file:///tmp/a.ts', text: 'const x = 1' } }] },
    }),
    rpcLine({ id: 2, method: 'session/cancel', params: { sessionId } }),
  ])
  expect(receivedPrompts).toEqual([{ sessionId, text: 'line one\nconst x = 1' }])
  expect(frames.find(f => f.id === 1)?.result).toEqual({ ok: true, stopReason: 'end_turn' })
  expect(frames.find(f => f.id === 2)?.result).toEqual({ ok: true })
  expect(server.sessions.get(sessionId)?.cancelled).toBe(true)
})
