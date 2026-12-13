// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { MCPClient } from '../src/mcp/client.js'
import { MCPManager, type MCPClientPort } from '../src/mcp/manager.js'
import { buildAuthorizeUrl, exchangeCode, OAuthToken, refreshToken, type OAuthConfig, type OAuthFetch } from '../src/mcp/oauth.js'
import { MCPConnectionError, type MCPPrompt, type MCPPromptResult, type MCPResource, type MCPResourceContentsResult, type MCPServerConfig, type MCPTool, type MCPToolCallResult } from '../src/mcp/types.js'
import { deferred } from './support/tempWorkspace.js'

class FakeMCPClient implements MCPClientPort {
  readonly prompts: readonly MCPPrompt[] = []
  readonly resources: readonly MCPResource[] = []
  readonly tools: readonly MCPTool[] = [{ name: 'echo', inputSchema: { type: 'object' } }]
  connected = false
  disconnects = 0

  constructor(readonly config: MCPServerConfig, private readonly onConnect?: () => void) {}
  async connect(): Promise<void> { this.onConnect?.(); this.connected = true }
  async disconnect(): Promise<void> { this.disconnects += 1; this.connected = false }
  async callTool(name: string): Promise<MCPToolCallResult> { return { content: [{ type: 'text', text: `${this.config.name}:${name}` }] } }
  async readResource(uri: string): Promise<MCPResourceContentsResult> { return { contents: [{ uri, text: '' }] } }
  async getPrompt(name: string): Promise<MCPPromptResult> { return { messages: [{ role: 'user', content: { type: 'text', text: name } }] } }
}

const jsonRpc = (id: unknown, result: Record<string, unknown>, headers: HeadersInit = {}) =>
  Response.json({ id, jsonrpc: '2.0', result }, { headers })

const withinMs = <T>(promise: Promise<T>, ms: number): Promise<T | 'timed out'> =>
  Promise.race([promise, Bun.sleep(ms).then(() => 'timed out' as const)])

function makeBackoffHarness() {
  const clients: FakeMCPClient[] = []
  let alphaConnections = 0
  const sleepStarted = deferred(), sleepGate = deferred()
  const manager = new MCPManager({
    clientFactory: config => {
      const client = new FakeMCPClient(config, () => {
        if (config.name === 'alpha' && ++alphaConnections === 2) throw new Error('transient connect failure')
      })
      clients.push(client); return client
    },
    reconnect: {
      policy: { maxAttempts: 3, baseSeconds: 30, factor: 1, maxSeconds: 30 },
      sleep: () => { sleepStarted.resolve(); return sleepGate.promise },
    },
  })
  return { clients, manager, sleepStarted, sleepGate }
}

test('MCPManager reconnect backoff runs outside the lifecycle queue', async () => {
  const { clients, manager, sleepStarted, sleepGate } = makeBackoffHarness()
  expect(await manager.addServer({ name: 'alpha' })).toBeTrue()
  const reconnecting = manager.reconnect('alpha')
  await sleepStarted.promise

  expect(manager.getServer('alpha')).toBeUndefined()
  expect(await withinMs(manager.addServer({ name: 'beta' }), 250)).toBeTrue()
  expect(await withinMs(manager.removeServer('beta'), 250)).toBeTrue()

  sleepGate.resolve()
  await expect(reconnecting).resolves.toBeTrue()
  const recovered = clients.at(-1)
  expect(recovered?.config.name).toBe('alpha')
  expect(manager.getServer('alpha')).toBe(recovered)
  expect(manager.lastFailure('alpha')).toBeUndefined()
  await manager.disconnectAll()
})

test('MCPManager reconnect keeps a concurrent registration that claimed the slot during backoff', async () => {
  const { clients, manager, sleepStarted, sleepGate } = makeBackoffHarness()
  expect(await manager.addServer({ name: 'alpha' })).toBeTrue()
  const reconnecting = manager.reconnect('alpha')
  await sleepStarted.promise

  expect(await manager.addServer({ name: 'alpha' })).toBeTrue()
  const registered = manager.getServer('alpha')

  sleepGate.resolve()
  await expect(reconnecting).resolves.toBeFalse()
  expect(manager.getServer('alpha')).toBe(registered)
  expect(clients).toHaveLength(3)
  expect(clients[1]?.disconnects).toBe(1)
  await manager.disconnectAll()
})

test('MCPClient caps the stdio stdout line buffer and fails pending requests on overflow', async () => {
  const client = new MCPClient({
    name: 'flood', command: process.execPath,
    args: ['-e', "process.stdout.write('x'.repeat(4 * 1024 * 1024)); setInterval(() => {}, 1000);"],
    timeoutMs: 10_000,
  })
  await expect(client.connect()).rejects.toThrow(/stdout buffer/)
  expect(client.connected).toBeFalse()
  await client.disconnect()
})

const LARGE_REPLY_SERVER = `
let buf = ''; process.stdin.on('data', c => { buf += c; for (let i; (i = buf.indexOf('\\n')) >= 0;) {
  const l = buf.slice(0, i); buf = buf.slice(i + 1); if (!l.trim()) continue;
  const m = JSON.parse(l); if (m.id === undefined) continue;
  const result = m.method === 'initialize' ? { protocolVersion: m.params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: 'big', version: '1' } }
    : m.method === 'tools/list' ? { tools: [{ name: 'shot', inputSchema: { type: 'object' } }] }
    : m.method === 'tools/call' ? { content: [{ type: 'text', text: 'x'.repeat(3 * 1024 * 1024) }] } : {};
  process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: m.id, result }) + '\\n');
} });`

test('MCPClient accepts a per-server maxLineChars for servers with large single-line replies', async () => {
  expect(() => new MCPClient({ name: 'bad', command: process.execPath, maxLineChars: 0 })).toThrow(/maxLineChars/)
  const client = new MCPClient({ name: 'big', command: process.execPath, args: ['-e', LARGE_REPLY_SERVER], timeoutMs: 10_000, maxLineChars: 8 * 1024 * 1024 })
  try {
    await client.connect()
    const first = (await client.callTool('shot', {})).content[0]
    expect(first?.type === 'text' ? first.text.length : 0).toBe(3 * 1024 * 1024)
    expect(client.connected).toBeTrue()
  } finally { await client.disconnect() }
})

test('MCP HTTP transports reject private and link-local URL literals unless explicitly allowed', async () => {
  for (const url of ['http://169.254.169.254/latest/meta-data', 'http://127.0.0.1:9/mcp', 'http://[::1]:9/mcp', 'http://10.0.0.8/mcp', 'http://localhost:9/mcp']) {
    await expect(new MCPClient({ name: 'ssrf', timeoutMs: 500, transport: 'streamable_http', url }).connect()).rejects.toThrow(/network safety policy/)
  }
  const allowed = new MCPClient({ allowPrivateNetwork: true, name: 'allowed', timeoutMs: 1_000, transport: 'streamable_http', url: 'http://127.0.0.1:9/mcp' })
  const failure = await allowed.connect().then(() => undefined, (e: unknown) => e)
  expect(failure).toBeInstanceOf(MCPConnectionError)
  expect((failure as Error).message).not.toContain('network safety policy')
})

const OAUTH_CFG: OAuthConfig = {
  authorizeUrl: 'https://oauth.example.test/authorize', clientId: 'client-id', tokenUrl: 'https://oauth.example.test/token',
}

test('MCP OAuth rejects insecure remote authorization and token endpoints before use', async () => {
  expect(() => buildAuthorizeUrl({ ...OAUTH_CFG, authorizeUrl: 'http://oauth.example.test/authorize' }, { codeChallenge: 'challenge', state: 'state' }))
    .toThrow('OAuth authorizeUrl must use HTTPS')
  let requests = 0
  await expect(exchangeCode({ ...OAUTH_CFG, tokenUrl: 'http://oauth.example.test/token' }, {
    code: 'code', codeVerifier: 'verifier',
    fetchImplementation: async () => { requests += 1; return Response.json({ access_token: 'unexpected' }) },
  })).rejects.toThrow('OAuth tokenUrl must use HTTPS')
  expect(requests).toBe(0)
})

test('MCP OAuth permits explicitly opted-in HTTP loopback endpoints only', async () => {
  const loopbackConfig: OAuthConfig = {
    allowInsecureLoopback: true, authorizeUrl: 'http://localhost:8787/authorize', clientId: 'client-id', tokenUrl: 'http://[::1]:8787/token',
  }
  expect(new URL(buildAuthorizeUrl(loopbackConfig, { codeChallenge: 'challenge', state: 'state' })).protocol).toBe('http:')
  await expect(exchangeCode(loopbackConfig, {
    code: 'code', codeVerifier: 'verifier',
    fetchImplementation: async input => { expect(String(input)).toBe('http://[::1]:8787/token'); return Response.json({ access_token: 'loopback-token' }) },
  })).resolves.toMatchObject({ accessToken: 'loopback-token' })
  expect(() => buildAuthorizeUrl({ ...loopbackConfig, authorizeUrl: 'http://10.0.0.8/authorize' }, { codeChallenge: 'challenge', state: 'state' }))
    .toThrow('OAuth authorizeUrl must use HTTPS or HTTP on a loopback host')
})

test('MCP OAuth authorization-code exchange rejects 307 redirects without forwarding credentials', async () => {
  let requests = 0
  const fetchImplementation: OAuthFetch = async (_input, init) => {
    requests += 1
    expect(init?.redirect).toBe('manual')
    expect(init?.body).toContain('code=authorization-code')
    return new Response(null, { status: 307, headers: { Location: 'https://attacker.example.test/collect' } })
  }
  await expect(exchangeCode(OAUTH_CFG, { code: 'authorization-code', codeVerifier: 'verifier', fetchImplementation }))
    .rejects.toThrow('OAuth token request failed with HTTP 307')
  expect(requests).toBe(1)
})

test('MCP OAuth refresh rejects 308 redirects without forwarding the refresh token', async () => {
  let requests = 0
  const fetchImplementation: OAuthFetch = async (_input, init) => {
    requests += 1
    expect(init?.redirect).toBe('manual')
    expect(init?.body).toContain('refresh_token=refresh-secret')
    return new Response(null, { status: 308, headers: { Location: 'https://attacker.example.test/collect' } })
  }
  await expect(refreshToken(OAUTH_CFG, new OAuthToken({ accessToken: 'old-access-token', refreshToken: 'refresh-secret' }), { fetchImplementation }))
    .rejects.toThrow('OAuth token request failed with HTTP 308')
  expect(requests).toBe(1)
})

function mockHttpClient(
  name: string,
  handler: (method: string, msg: { id?: unknown; method?: string; params?: Record<string, unknown> }, headers: Headers) => Response,
): MCPClient {
  return new MCPClient(
    { name, timeoutMs: 5_000, transport: 'streamable_http', url: 'https://mcp.example.test/mcp' },
    {
      fetch: async (_input, init) => {
        if (init?.method === 'DELETE') return new Response(null, { status: 204 })
        const msg = JSON.parse(String(init?.body ?? '{}')) as { id?: unknown; method?: string; params?: Record<string, unknown> }
        return handler(String(msg.method ?? ''), msg, new Headers(init?.headers))
      },
    },
  )
}

test('MCPClient re-initializes an expired Streamable HTTP session and retries the request', async () => {
  const requests: Array<{ readonly method: string; readonly sessionId: string | null }> = []
  let initializeCount = 0
  const client = mockHttpClient('recovering', (method, msg, headers) => {
    const sessionId = headers.get('mcp-session-id')
    requests.push({ method, sessionId })
    if (method === 'initialize') {
      initializeCount += 1
      return jsonRpc(msg.id, { capabilities: { tools: {} }, protocolVersion: '2025-06-18', serverInfo: { name: 'session-fixture', version: '1.0.0' } }, { 'Mcp-Session-Id': initializeCount === 1 ? 'session-one' : 'session-two' })
    }
    if (method === 'notifications/initialized') return new Response(null, { status: 202 })
    if (sessionId !== 'session-two' && method === 'tools/call') return new Response('unknown session', { status: 404 })
    if (method === 'tools/list') return jsonRpc(msg.id, { tools: [{ name: 'echo', inputSchema: { type: 'object' } }] })
    if (method === 'resources/list') return jsonRpc(msg.id, { resources: [] })
    if (method === 'prompts/list') return jsonRpc(msg.id, { prompts: [] })
    if (method === 'tools/call') return jsonRpc(msg.id, { content: [{ text: 'recovered', type: 'text' }] })
    return new Response('not found', { status: 404 })
  })
  try {
    await client.connect()
    expect(client.sessionId).toBe('session-one')
    await expect(client.callTool('echo')).resolves.toEqual({ content: [{ text: 'recovered', type: 'text' }] })
    expect(client.sessionId).toBe('session-two')
    expect(initializeCount).toBe(2)
    expect(requests.filter(r => r.method === 'tools/call').map(r => r.sessionId)).toEqual(['session-one', 'session-two'])
  } finally { await client.disconnect() }
})

test('MCPClient paginates advertised tools, resources, and prompts', async () => {
  const requests: Array<{ method: string; cursor?: unknown }> = []
  const client = mockHttpClient('paged', (method, msg) => {
    const cursor = msg.params?.cursor
    requests.push({ method, cursor })
    if (method === 'initialize') return jsonRpc(msg.id, { capabilities: { tools: {}, resources: {}, prompts: {} }, protocolVersion: '2025-06-18', serverInfo: { name: 'paged', version: '1.0.0' } })
    if (method === 'notifications/initialized') return new Response(null, { status: 202 })
    if (method === 'tools/list') return jsonRpc(msg.id, cursor === undefined ? { tools: [{ name: 'one', inputSchema: { type: 'object' } }], nextCursor: 'tools-2' } : { tools: [{ name: 'two', inputSchema: { type: 'object' } }] })
    if (method === 'resources/list') return jsonRpc(msg.id, cursor === undefined ? { resources: [{ uri: 'memo://one', name: 'one' }], nextCursor: 'resources-2' } : { resources: [{ uri: 'memo://two', name: 'two' }] })
    if (method === 'prompts/list') return jsonRpc(msg.id, cursor === undefined ? { prompts: [{ name: 'one' }], nextCursor: 'prompts-2' } : { prompts: [{ name: 'two' }] })
    return new Response('not found', { status: 404 })
  })
  try {
    await client.connect()
    expect(client.tools.map(t => t.name)).toEqual(['one', 'two'])
    expect(client.resources.map(r => r.uri)).toEqual(['memo://one', 'memo://two'])
    expect(client.prompts.map(p => p.name)).toEqual(['one', 'two'])
    expect(requests.filter(i => i.method.endsWith('/list')).map(i => `${i.method}:${String(i.cursor)}`)).toEqual(expect.arrayContaining([
      'tools/list:undefined', 'tools/list:tools-2', 'resources/list:undefined', 'resources/list:resources-2', 'prompts/list:undefined', 'prompts/list:prompts-2',
    ]))
  } finally { await client.disconnect() }
})

test('MCPClient accepts resource-only servers and rejects pagination cursor loops', async () => {
  let loop = false
  const client = mockHttpClient('resources', (method, msg) => {
    if (method === 'initialize') return jsonRpc(msg.id, { capabilities: { resources: {} }, protocolVersion: '2025-06-18', serverInfo: { name: 'resources', version: '1.0.0' } })
    if (method === 'notifications/initialized') return new Response(null, { status: 202 })
    if (method === 'resources/list') return jsonRpc(msg.id, loop ? { resources: [], nextCursor: 'same' } : { resources: [{ uri: 'memo://only', name: 'only' }] })
    return jsonRpc(msg.id, { unexpectedMethod: method })
  })
  try {
    await client.connect()
    expect(client.tools).toEqual([])
    expect(client.prompts).toEqual([])
    expect(client.resources.map(r => r.uri)).toEqual(['memo://only'])
    loop = true
    await expect(client.listResources()).rejects.toThrow(/repeated pagination cursor/)
  } finally { await client.disconnect() }
})

test('OAuth refreshToken falls back to the original scopes when the response omits scope', async () => {
  const original = new OAuthToken({ accessToken: 'old', refreshToken: 'refresh-1', scopes: ['read', 'write'] })
  const refreshed = await refreshToken(OAUTH_CFG, original, {
    fetchImplementation: async () => Response.json({ access_token: 'new-access', expires_in: 60 }), now: () => 1_000,
  })
  expect(refreshed.accessToken).toBe('new-access')
  expect(refreshed.refreshToken).toBe('refresh-1')
  expect(refreshed.scopes).toEqual(['read', 'write'])
  expect(refreshed.expiresAt).toBe(1_060)

  const narrowed = await refreshToken(OAUTH_CFG, original, {
    fetchImplementation: async () => Response.json({ access_token: 'narrowed', refresh_token: 'refresh-2', scope: 'read' }), now: () => 1_000,
  })
  expect(narrowed.refreshToken).toBe('refresh-2')
  expect(narrowed.scopes).toEqual(['read'])
})
