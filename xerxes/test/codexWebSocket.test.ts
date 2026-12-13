// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import {
  CODEX_SSE_COMPRESSION_HEADER,
  CodexWsApiError,
  CodexWsProtocolError,
  buildCachedWebSocketRequestBody,
  clearCodexWebSocketFallback,
  closeCodexWebSocketSessions,
  codexContinuationFor,
  codexWebSocketFallbackActive,
  codexWebSocketFallbackNote,
  compressRequestBodyZstd,
  continuationFromResponse,
  getCodexWebSocketDebugStats,
  isCodexRetryableWebSocketError,
  recordCodexWebSocketFallback,
  rememberCodexContinuation,
  resolveCodexWebSocketUrl,
  streamCodexWebSocket,
  type CodexWebSocketOptions,
  type WebSocketEventLike,
  type WebSocketLike,
} from '../src/streaming/codexWebSocket.js'

class FakeWebSocket implements WebSocketLike {
  readonly sent: string[] = []
  readonly closeCalls: Array<{ code: number | undefined; reason: string | undefined }> = []
  readyState = 0
  private readonly listeners = new Map<string, Array<(e: WebSocketEventLike) => void>>()
  constructor(readonly url: string, readonly headers: Record<string, string>, private readonly onSend?: (s: FakeWebSocket, d: string) => void) {}
  addEventListener(type: 'close' | 'error' | 'message' | 'open', fn: (e: WebSocketEventLike) => void) {
    const list = this.listeners.get(type) ?? []
    list.push(fn); this.listeners.set(type, list)
  }
  emit(type: 'close' | 'error' | 'message' | 'open', ev: WebSocketEventLike = {}) {
    for (const fn of [...(this.listeners.get(type) ?? [])]) fn({ type, ...ev })
  }
  open() { if (this.readyState === 0) { this.readyState = 1; this.emit('open') } }
  messageJson(v: Record<string, unknown>) { this.emit('message', { data: JSON.stringify(v) }) }
  terminate(code = 1008, reason = '') { if (this.readyState !== 3) { this.readyState = 3; this.emit('close', { code, reason }) } }
  send(data: string) { this.sent.push(data); this.onSend?.(this, data) }
  close(code?: number, reason?: string) { this.closeCalls.push({ code, reason }); this.terminate(code ?? 1000, reason ?? '') }
}

const mkHarness = (onSend?: (s: FakeWebSocket, d: string) => void, autoOpen = true) => {
  const sockets: FakeWebSocket[] = []
  const factory: NonNullable<CodexWebSocketOptions['webSocketFactory']> = (url, init) => {
    const s = new FakeWebSocket(url, init.headers, onSend)
    sockets.push(s)
    if (autoOpen) queueMicrotask(() => s.open())
    return s
  }
  return { sockets, factory }
}
const tick = () => Bun.sleep(2)
const collect = async (gen: AsyncGenerator<Record<string, unknown>>) => {
  const out: Record<string, unknown>[] = []
  for await (const e of gen) out.push(e)
  return out
}
const opts = (o: Partial<CodexWebSocketOptions> = {}): CodexWebSocketOptions => ({ baseUrl: 'https://chatgpt.test/backend-api', headers: { Authorization: 'Bearer acct-a' }, ...o })
const body = (): Record<string, unknown> => ({ model: 'gpt-5.3-codex', stream: true, store: false, input: [{ type: 'message', role: 'user', content: [{ type: 'input_text', text: 'hi' }] }] })
const terminal = (id: string): Record<string, unknown> => ({ type: 'response.completed', response: { id } })
const failOf = async (p: Promise<unknown>) => { try { await p } catch (e) { return e } throw new Error('expected the stream to reject') }

test('resolveCodexWebSocketUrl derives the codex/responses socket endpoint', () => {
  for (const url of ['https://chatgpt.com/backend-api', 'https://chatgpt.com/backend-api/', 'https://chatgpt.com/backend-api/codex', 'https://chatgpt.com/backend-api/codex/responses']) {
    expect(resolveCodexWebSocketUrl(url)).toBe('wss://chatgpt.com/backend-api/codex/responses')
  }
  expect(resolveCodexWebSocketUrl('http://127.0.0.1:8080')).toBe('ws://127.0.0.1:8080/codex/responses')
})

test('the socket factory receives the derived URL and headers verbatim', async () => {
  const { sockets, factory } = mkHarness(s => s.messageJson(terminal('resp_auto')))
  await collect(streamCodexWebSocket(body(), opts({ headers: { Authorization: 'Bearer tok', 'chatgpt-account-id': 'acct-9' }, webSocketFactory: factory })))
  expect(sockets).toHaveLength(1)
  expect(sockets[0]!.url).toBe(resolveCodexWebSocketUrl('https://chatgpt.test/backend-api'))
  expect(sockets[0]!.headers).toEqual({ Authorization: 'Bearer tok', 'chatgpt-account-id': 'acct-9' })
})

test('one uncompressed response.create text frame goes out per request', async () => {
  const { sockets, factory } = mkHarness()
  const pending = collect(streamCodexWebSocket(body(), opts({ webSocketFactory: factory })))
  await tick()
  sockets[0]!.messageJson(terminal('resp_1'))
  await pending
  expect(sockets[0]!.sent).toHaveLength(1)
  expect(JSON.parse(sockets[0]!.sent[0]!)).toEqual({ type: 'response.create', ...body() })
})

test('events stream parsed and in order until the terminal event', async () => {
  const { sockets, factory } = mkHarness()
  const pending = collect(streamCodexWebSocket(body(), opts({ webSocketFactory: factory })))
  await tick()
  sockets[0]!.messageJson({ type: 'response.output_text.delta', delta: 'he' })
  sockets[0]!.messageJson({ type: 'response.output_text.delta', delta: 'y' })
  sockets[0]!.messageJson(terminal('resp_1'))
  expect(await pending).toEqual([{ type: 'response.output_text.delta', delta: 'he' }, { type: 'response.output_text.delta', delta: 'y' }, terminal('resp_1')])
})

test('response.done and response.incomplete are yielded as-is and end the stream', async () => {
  for (const type of ['response.done', 'response.incomplete']) {
    const { sockets, factory } = mkHarness()
    const pending = collect(streamCodexWebSocket(body(), opts({ webSocketFactory: factory })))
    await tick()
    sockets[0]!.messageJson({ type, response: { id: 'r' } })
    expect(await pending).toEqual([{ type, response: { id: 'r' } }])
  }
})

test("an error event raises CodexWsApiError carrying the event's code", async () => {
  const { sockets, factory } = mkHarness()
  const pending = collect(streamCodexWebSocket(body(), opts({ webSocketFactory: factory })))
  await tick()
  sockets[0]!.messageJson({ type: 'error', code: 'websocket_connection_limit_reached', message: 'connection limit reached' })
  const f = await failOf(pending)
  expect(f).toBeInstanceOf(CodexWsApiError)
  expect((f as CodexWsApiError).code).toBe('websocket_connection_limit_reached')
  expect((f as Error).message).toContain('connection limit reached')
  expect(isCodexRetryableWebSocketError(f)).toBe(true)
})

test('response.failed raises CodexWsApiError with the nested error code', async () => {
  const { sockets, factory } = mkHarness()
  const pending = collect(streamCodexWebSocket(body(), opts({ webSocketFactory: factory })))
  await tick()
  sockets[0]!.messageJson({ type: 'response.failed', error: { code: 'server_error', message: 'boom' } })
  const f = await failOf(pending)
  expect((f as CodexWsApiError).code).toBe('server_error')
  expect(isCodexRetryableWebSocketError(f)).toBe(false)
})

test('a close code of 1009 classifies the failure as retryable', async () => {
  const { sockets, factory } = mkHarness()
  const pending = collect(streamCodexWebSocket(body(), opts({ webSocketFactory: factory })))
  await tick()
  sockets[0]!.terminate(1009, 'frame too large')
  const f = await failOf(pending)
  expect(f).toBeInstanceOf(CodexWsApiError)
  expect((f as CodexWsApiError).closeCode).toBe(1009)
  expect(isCodexRetryableWebSocketError(f)).toBe(true)
})

test('malformed JSON frames raise the protocol error', async () => {
  const { sockets, factory } = mkHarness()
  const pending = collect(streamCodexWebSocket(body(), opts({ webSocketFactory: factory })))
  await tick()
  sockets[0]!.emit('message', { data: 'not json {' })
  const f = await failOf(pending)
  expect(f).toBeInstanceOf(CodexWsProtocolError)
  expect((f as Error).message).toContain('malformed JSON')
})

test('connect timeout closes the socket and reports connect_timeout', async () => {
  const { sockets, factory } = mkHarness(undefined, false)
  await expect(collect(streamCodexWebSocket(body(), opts({ connectTimeoutMs: 15, webSocketFactory: factory })))).rejects.toThrow('connect_timeout')
  expect(sockets[0]!.closeCalls).toContainEqual({ code: 1000, reason: 'connect_timeout' })
})

test('premature close mid-stream reports the close code', async () => {
  const { sockets, factory } = mkHarness()
  const pending = collect(streamCodexWebSocket(body(), opts({ webSocketFactory: factory })))
  await tick()
  sockets[0]!.terminate(1011, 'server gone')
  const f = await failOf(pending)
  expect((f as CodexWsApiError).closeCode).toBe(1011)
  expect((f as Error).message).toContain('before a terminal event')
})

test('an idle gap closes the socket and reports idle_timeout', async () => {
  const { sockets, factory } = mkHarness()
  const pending = collect(streamCodexWebSocket(body(), opts({ idleTimeoutMs: 20, webSocketFactory: factory })))
  await tick()
  await expect(pending).rejects.toThrow('idle_timeout')
  expect(sockets[0]!.closeCalls).toContainEqual({ code: 1000, reason: 'idle_timeout' })
})

test('an abort closes the socket and throws the plain aborted error', async () => {
  const ac = new AbortController()
  const { sockets, factory } = mkHarness()
  const pending = collect(streamCodexWebSocket(body(), opts({ signal: ac.signal, webSocketFactory: factory })))
  await tick()
  ac.abort()
  const f = await failOf(pending)
  expect(f).toBeInstanceOf(Error)
  expect((f as Error).message).toBe('aborted')
  expect(sockets[0]!.closeCalls).toContainEqual({ code: 1000, reason: 'aborted' })
})

test("transport 'sse' is refused by the WebSocket stream", async () => {
  await expect(collect(streamCodexWebSocket(body(), opts({ transport: 'sse' })))).rejects.toThrow('sse')
})

test('pooled sockets are reused per session and account across turns', async () => {
  const sessionId = 'ws-reuse-test'
  const { sockets, factory } = mkHarness(s => s.messageJson(terminal('resp_auto')))
  const o = opts({ sessionId, webSocketFactory: factory })
  const before = getCodexWebSocketDebugStats()
  await collect(streamCodexWebSocket(body(), o))
  await collect(streamCodexWebSocket(body(), o))
  const after = getCodexWebSocketDebugStats()
  expect(after.connectionsCreated - before.connectionsCreated).toBe(1)
  expect(after.connectionsReused - before.connectionsReused).toBe(1)
  expect(sockets).toHaveLength(1)
  expect(sockets[0]!.sent).toHaveLength(2)
  await collect(streamCodexWebSocket(body(), opts({ sessionId, headers: { Authorization: 'Bearer acct-b' }, webSocketFactory: factory })))
  expect(sockets).toHaveLength(2)
  closeCodexWebSocketSessions(sessionId)
})

test('a busy session gets a throwaway socket that is never cached', async () => {
  const sessionId = 'ws-busy-test'
  const { sockets, factory } = mkHarness()
  const o = opts({ sessionId, webSocketFactory: factory })
  const pendingA = collect(streamCodexWebSocket(body(), o))
  await tick()
  sockets[0]!.messageJson({ type: 'response.output_text.delta', delta: 'partial' })
  await tick()
  const pendingB = collect(streamCodexWebSocket(body(), o))
  await tick()
  expect(sockets).toHaveLength(2)
  sockets[1]!.messageJson(terminal('resp_b'))
  await pendingB
  expect(sockets[1]!.closeCalls.some(c => c.reason === 'done')).toBe(true)
  sockets[0]!.messageJson(terminal('resp_a'))
  await pendingA
  const pendingC = collect(streamCodexWebSocket(body(), o))
  await tick()
  expect(sockets).toHaveLength(2)
  expect(sockets[0]!.sent).toHaveLength(2)
  sockets[0]!.messageJson(terminal('resp_c'))
  await pendingC
  closeCodexWebSocketSessions(sessionId)
})

test('pooled sockets are evicted once they exceed the max age', async () => {
  const sessionId = 'ws-evict-test'
  const { sockets, factory } = mkHarness(s => s.messageJson(terminal('resp_auto')))
  const o = opts({ sessionId, poolMaxAgeMs: 5, webSocketFactory: factory })
  await collect(streamCodexWebSocket(body(), o))
  await Bun.sleep(10)
  await collect(streamCodexWebSocket(body(), o))
  expect(sockets).toHaveLength(2)
  expect(sockets[0]!.closeCalls.some(c => c.reason === 'evicted')).toBe(true)
  closeCodexWebSocketSessions(sessionId)
})

test('an idle pooled socket closes itself after the idle window', async () => {
  const sessionId = 'ws-idle-test'
  const { sockets, factory } = mkHarness(s => s.messageJson(terminal('resp_auto')))
  await collect(streamCodexWebSocket(body(), opts({ sessionId, poolIdleTimeoutMs: 15, webSocketFactory: factory })))
  expect(sockets[0]!.closeCalls.some(c => c.reason === 'idle_timeout')).toBe(false)
  await Bun.sleep(45)
  expect(sockets[0]!.closeCalls.some(c => c.reason === 'idle_timeout')).toBe(true)
  closeCodexWebSocketSessions(sessionId)
})

test("a session's continuation is released with its last pooled socket", async () => {
  const sessionId = 'ws-idle-continuation'
  const { factory } = mkHarness(s => s.messageJson(terminal('resp_idle')))
  const cont = continuationFromResponse(body(), 'resp_idle', [])!
  rememberCodexContinuation(sessionId, cont)
  expect(codexContinuationFor(sessionId)).toBeUndefined()
  await collect(streamCodexWebSocket(body(), opts({ sessionId, poolIdleTimeoutMs: 15, webSocketFactory: factory })))
  rememberCodexContinuation(sessionId, cont)
  expect(codexContinuationFor(sessionId)).toBe(cont)
  await Bun.sleep(45)
  expect(codexContinuationFor(sessionId)).toBeUndefined()
})

test('closeCodexWebSocketSessions closes pooled sockets for one session or all', async () => {
  const { sockets, factory } = mkHarness(s => s.messageJson(terminal('resp_auto')))
  await collect(streamCodexWebSocket(body(), opts({ sessionId: 'ws-close-a', webSocketFactory: factory })))
  await collect(streamCodexWebSocket(body(), opts({ sessionId: 'ws-close-b', webSocketFactory: factory })))
  expect(sockets.every(s => s.readyState === 1)).toBe(true)
  closeCodexWebSocketSessions('ws-close-a')
  expect(sockets[0]!.closeCalls.some(c => c.reason === 'session_closed')).toBe(true)
  expect(sockets[1]!.readyState).toBe(1)
  closeCodexWebSocketSessions()
  expect(sockets[1]!.closeCalls.some(c => c.reason === 'session_closed')).toBe(true)
})

test('the SSE fallback flag is sticky per session until cleared', () => {
  clearCodexWebSocketFallback()
  recordCodexWebSocketFallback('sess-x')
  expect(codexWebSocketFallbackActive('sess-x')).toBe(true)
  expect(codexWebSocketFallbackActive('sess-y')).toBe(false)
  clearCodexWebSocketFallback('sess-x')
  expect(codexWebSocketFallbackActive('sess-x')).toBe(false)
  recordCodexWebSocketFallback('sess-y')
  clearCodexWebSocketFallback()
  expect(codexWebSocketFallbackActive('sess-y')).toBe(false)
})

test('the discarded WebSocket failure is described without leaking request data', () => {
  expect(codexWebSocketFallbackNote(new CodexWsApiError('websocket_closed', 'connection closed before it opened', 1006))).toBe('websocket_closed (close 1006)')
  expect(codexWebSocketFallbackNote(new CodexWsApiError('connect_timeout', 'no open frame within 15000ms'))).toBe('connect_timeout')
  expect(codexWebSocketFallbackNote(new TypeError('Authorization: Bearer secret-value'))).toBe('TypeError')
  expect(codexWebSocketFallbackNote('not an error')).toBe('error')
  expect(codexWebSocketFallbackNote(new CodexWsApiError('x'.repeat(400), 'long'))).toHaveLength(120)
})

test('continuationFromResponse rejects empty response ids', () => {
  expect(continuationFromResponse(body(), '  ', [])).toBeUndefined()
})

test('a strict prefix-extension becomes a delta; anything else stays full', () => {
  const req = body()
  const assistant = [{ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'hello' }] }]
  const cont = continuationFromResponse(req, 'resp_1', assistant)
  expect(cont).toBeDefined()
  const nextUser = { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'more' }] }
  const input = req.input as unknown[]
  const extended = { ...req, input: [...input, ...assistant, nextUser] }
  const delta = buildCachedWebSocketRequestBody(extended, cont!)
  expect(delta.usedDelta).toBe(true)
  expect(delta.body.previous_response_id).toBe('resp_1')
  expect(delta.body.input).toEqual([nextUser])
  expect(buildCachedWebSocketRequestBody({ ...req, input: [...input, ...assistant] }, cont!).usedDelta).toBe(false)
  expect(buildCachedWebSocketRequestBody({ ...extended, model: 'other-model' }, cont!)).toEqual({ body: { ...extended, model: 'other-model' }, usedDelta: false })
  expect(buildCachedWebSocketRequestBody({ ...req, input: [{ type: 'message', role: 'user', content: 'rewritten' }, ...assistant, nextUser] }, cont!).usedDelta).toBe(false)
})

test('zstd compression round-trips and ships the SSE content-encoding header', () => {
  const payload = JSON.stringify({ model: 'gpt-5.3-codex', input: 'x'.repeat(2_048) })
  const compressed = compressRequestBodyZstd(payload)
  expect(compressed).toBeInstanceOf(Uint8Array)
  expect(compressed!.length).toBeLessThan(Buffer.byteLength(payload))
  expect(Bun.zstdDecompressSync(compressed!).toString()).toBe(payload)
  expect(CODEX_SSE_COMPRESSION_HEADER).toEqual({ 'content-encoding': 'zstd' })
})
