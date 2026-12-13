// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { MCPClient } from '../src/mcp/client.js'
import { MCPConnectionError, MCPProtocolError } from '../src/mcp/types.js'

interface CapturedRequest {
  readonly headers: Readonly<Record<string, string | null>>
  readonly message: Record<string, unknown> | undefined
  readonly method: string
  readonly path: string
}

const enc = new TextEncoder()
const asRec = (v: unknown): Record<string, unknown> => {
  if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new Error('Expected a JSON object')
  return v as Record<string, unknown>
}
const captureReq = (req: Request, url: URL, message: Record<string, unknown> | undefined): CapturedRequest => ({
  headers: {
    accept: req.headers.get('accept'), authorization: req.headers.get('authorization'), 'content-type': req.headers.get('content-type'),
    'mcp-protocol-version': req.headers.get('mcp-protocol-version'), 'mcp-session-id': req.headers.get('mcp-session-id'), 'x-fixture': req.headers.get('x-fixture'),
  },
  message, method: req.method, path: url.pathname,
})
const jsonRpcRes = (id: unknown, result: Record<string, unknown>, headers: HeadersInit = {}) =>
  new Response(JSON.stringify({ id, jsonrpc: '2.0', result }), { headers: { 'Content-Type': 'application/json', ...headers } })
const sseSplit = (frames: readonly Record<string, unknown>[]) => {
  const bytes = enc.encode(frames.map(f => `event: message\ndata: ${JSON.stringify(f)}\n\n`).join(''))
  const mid = Math.floor(bytes.length / 2)
  return new Response(new ReadableStream<Uint8Array>({
    start(c) { c.enqueue(bytes.slice(0, mid)); c.enqueue(bytes.slice(mid)); c.close() },
  }), { headers: { 'Content-Type': 'text/event-stream' } })
}
const reqFor = (reqs: readonly CapturedRequest[], method: string) => {
  const found = reqs.find(r => r.message?.method === method)
  if (!found) throw new Error(`No ${method} request was captured`)
  return found
}
const protoVer = (r: CapturedRequest) => asRec(r.message?.params).protocolVersion
const asFetch = (handler: (req: Request) => Promise<Response> | Response): typeof fetch =>
  ((input: RequestInfo | URL, init?: RequestInit) => handler(new Request(input instanceof Request ? input : String(input), init))) as typeof fetch

test('MCPClient uses Streamable HTTP JSON and SSE responses with negotiated session headers', async () => {
  const requests: CapturedRequest[] = []
  const mockFetch = asFetch(async req => {
    const url = new URL(req.url)
    if (req.method === 'DELETE') { requests.push(captureReq(req, url, undefined)); return new Response(null, { status: 204 }) }
    const msg = asRec(await req.json())
    requests.push(captureReq(req, url, msg))
    if (msg.method === 'initialize') return jsonRpcRes(msg.id, { capabilities: { tools: {} }, protocolVersion: '2025-06-18', serverInfo: { name: 'streamable-fixture', version: '1.0.0' } }, { 'Mcp-Session-Id': 'session-abc' })
    if (msg.method === 'notifications/initialized') return new Response(null, { status: 202 })
    if (msg.method === 'tools/list') return sseSplit([
      { jsonrpc: '2.0', method: 'notifications/progress', params: { progress: 1, total: 1 } },
      { id: msg.id, jsonrpc: '2.0', result: { tools: [{ name: 'echo', inputSchema: { type: 'object' } }] } },
    ])
    if (msg.method === 'resources/list') return jsonRpcRes(msg.id, { resources: [] })
    if (msg.method === 'prompts/list') return jsonRpcRes(msg.id, { prompts: [] })
    if (msg.method === 'tools/call') return jsonRpcRes(msg.id, { content: [{ text: 'ok', type: 'text' }] })
    return new Response(JSON.stringify({ error: { code: -32601, message: 'method not found' }, id: msg.id, jsonrpc: '2.0' }), { headers: { 'Content-Type': 'application/json' } })
  })

  const client = new MCPClient({
    allowPrivateNetwork: true, headers: { Authorization: 'Bearer fixture-token' }, name: 'streamable',
    timeoutMs: 5_000, transport: 'streamable_http', url: 'http://127.0.0.1:18080/mcp',
  }, { fetch: mockFetch })
  const notifications: string[] = []
  const unsub = client.onNotification(n => notifications.push(n.method))

  try {
    await client.connect()
    expect(client.connected).toBeTrue()
    expect(client.sessionId).toBe('session-abc')
    expect(client.tools).toEqual([{ name: 'echo', inputSchema: { type: 'object' }, serverName: 'streamable' }])
    expect(notifications).toEqual(['notifications/progress'])
    await expect(client.callTool('echo')).resolves.toEqual({ content: [{ text: 'ok', type: 'text' }] })

    const init = reqFor(requests, 'initialize')
    expect(init.headers.accept).toBe('application/json, text/event-stream')
    expect(init.headers.authorization).toBe('Bearer fixture-token')
    expect(init.headers['content-type']).toBe('application/json')
    expect(init.headers['mcp-protocol-version']).toBeNull()
    expect(init.headers['mcp-session-id']).toBeNull()
    expect(protoVer(init)).toBe('2025-06-18')

    const listed = reqFor(requests, 'tools/list')
    expect(listed.headers['mcp-protocol-version']).toBe('2025-06-18')
    expect(listed.headers['mcp-session-id']).toBe('session-abc')
  } finally {
    unsub()
    await client.disconnect()
  }

  expect(requests.find(r => r.method === 'DELETE')).toMatchObject({
    headers: { 'mcp-protocol-version': '2025-06-18', 'mcp-session-id': 'session-abc' },
    path: '/mcp',
  })
})

test('MCPClient completes the legacy SSE endpoint handshake and receives split message events', async () => {
  const requests: CapturedRequest[] = []
  let controller: ReadableStreamDefaultController<Uint8Array> | undefined
  const legacyResult = (msg: Record<string, unknown>): Record<string, unknown> => {
    const id = msg.id
    const map: Record<string, unknown> = {
      initialize: { capabilities: { tools: {} }, protocolVersion: '2024-11-05', serverInfo: { name: 'legacy-fixture', version: '1.0.0' } },
      'tools/list': { tools: [{ name: 'legacy_echo', inputSchema: { type: 'object' } }] },
      'resources/list': { resources: [] },
      'prompts/list': { prompts: [] },
      'tools/call': { content: [{ text: 'legacy ok', type: 'text' }] },
    }
    const result = map[String(msg.method)]
    return result ? { id, jsonrpc: '2.0', result } : { error: { code: -32601, message: 'method not found' }, id, jsonrpc: '2.0' }
  }
  const mockFetch = asFetch(async req => {
    const url = new URL(req.url)
    if (req.method === 'GET' && url.pathname === '/sse') {
      requests.push(captureReq(req, url, undefined))
      return new Response(new ReadableStream<Uint8Array>({
        start(s) { controller = s; s.enqueue(enc.encode('event: end')); s.enqueue(enc.encode('point\ndata: /message?connection=fixture\n\n')) },
      }), { headers: { 'Content-Type': 'text/event-stream; charset=utf-8' } })
    }
    if (req.method !== 'POST' || url.pathname !== '/message') return new Response('not found', { status: 404 })
    const msg = asRec(await req.json())
    requests.push(captureReq(req, url, msg))
    if (msg.method !== 'notifications/initialized') {
      if (!controller) throw new Error('Legacy SSE controller was not established')
      const text = `event: message\ndata: ${JSON.stringify(legacyResult(msg))}\n\n`
      const mid = Math.floor(text.length / 2)
      controller.enqueue(enc.encode(text.slice(0, mid)))
      controller.enqueue(enc.encode(text.slice(mid)))
    }
    return new Response(null, { status: 202 })
  })
  const client = new MCPClient({
    allowPrivateNetwork: true, headers: { 'X-Fixture': 'legacy' }, name: 'legacy',
    timeoutMs: 5_000, transport: 'sse', url: 'http://127.0.0.1:18081/sse',
  }, { fetch: mockFetch })

  try {
    await client.connect()
    expect(client.connected).toBeTrue()
    expect(client.tools).toEqual([{ name: 'legacy_echo', inputSchema: { type: 'object' }, serverName: 'legacy' }])
    await expect(client.callTool('legacy_echo')).resolves.toEqual({ content: [{ text: 'legacy ok', type: 'text' }] })

    expect(requests.find(r => r.method === 'GET')).toMatchObject({ headers: { accept: 'text/event-stream', 'x-fixture': 'legacy' }, path: '/sse' })
    const init = reqFor(requests, 'initialize')
    expect(init.path).toBe('/message')
    expect(init.headers['content-type']).toBe('application/json')
    expect(init.headers['mcp-protocol-version']).toBeNull()
    expect(init.headers['mcp-session-id']).toBeNull()
    expect(protoVer(init)).toBe('2024-11-05')
  } finally {
    await client.disconnect()
  }
})

test('MCP HTTP configuration rejects unsafe protocol header overrides and malformed endpoints', async () => {
  await expect(new MCPClient({ headers: { 'Mcp-Session-Id': 'not-allowed' }, name: 'invalid-header', transport: 'streamable_http', url: 'https://mcp.example.test/mcp' }).connect()).rejects.toBeInstanceOf(MCPConnectionError)
  await expect(new MCPClient({ name: 'invalid-url', transport: 'streamable_http', url: 'ftp://mcp.example.test/mcp' }).connect()).rejects.toBeInstanceOf(MCPConnectionError)

  const client = new MCPClient(
    { allowPrivateNetwork: true, name: 'cross-origin', transport: 'sse', url: 'http://127.0.0.1:18082/sse' },
    { fetch: asFetch(() => new Response('event: endpoint\ndata: https://example.invalid/message\n\n', { headers: { 'Content-Type': 'text/event-stream' } })) },
  )
  try {
    await expect(client.connect()).rejects.toBeInstanceOf(MCPProtocolError)
  } finally {
    await client.disconnect()
  }
})
