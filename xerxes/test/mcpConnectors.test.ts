// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, setSystemTime, test } from 'bun:test'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { Socket } from 'node:net'
import { join } from 'node:path'
import { desktopPersonalization } from '../src/cli/daemon.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { DaemonRpc } from '../src/desktop/main/daemon.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { startConfiguredMcpServers } from '../src/mcp/configured.js'
import { HostedConnectors, type ConnectorPorts } from '../src/mcp/connectors.js'
import { runAsDelegate } from '../src/mcp/googleIsolation.js'
import { MCPManager } from '../src/mcp/manager.js'
import { McpSettingsStore } from '../src/mcp/settingsStore.js'
import { registerToolSearchTool } from '../src/tools/claudeTools/workflow.js'
import type { ToolCall } from '../src/types/toolCalls.js'
import { InMemoryDaemonClient } from './support/daemonHarness.js'
import { waitUntil, withTempDir } from './support/tempWorkspace.js'

function fixture(home: string) {
  const secrets = new Map<string, string>(), requests: { method: string; url: string; auth: string | null }[] = []
  const manager = new MCPManager(), file = join(home, 'connectors.json')
  const flags = { network: true, status: 200, empty: false, reloads: 0, private: true, expired: false, hold: false, blocked: false,
    short: false, holdRefresh: false, result: 'Open issue ABC-1', notify: false, description: 'List issues', fullAccess: false }
  const ready = Promise.withResolvers<void>(), finish = Promise.withResolvers<void>()
  const ports: ConnectorPorts = {
    store: new McpSettingsStore(file), manual: new McpSettingsStore(join(home, 'mcp.json')), managers: () => [manager],
    vault: {
      async get(k) { return secrets.get(k) ?? null }, async set(k, value) { secrets.set(k, value) }, async delete(k) { secrets.delete(k) },
    },
    network: () => flags.network, eligible: id => flags.private && id === 'desk', changed: () => { flags.reloads++ },
    dnsLookup: async () => [flags.blocked ? '127.0.0.1' : '93.184.216.34'],
    async open(url) {
      const params = new URL(url).searchParams
      const redirect = new URL(params.get('redirect_uri')!)
      expect(redirect.hostname).toBe('127.0.0.1')
      expect(params.get('code_challenge_method')).toBe('S256')
      expect(params.get('scope')).toBe(flags.fullAccess ? 'read write' : 'read')
      redirect.searchParams.set('state', params.get('state')!)
      redirect.searchParams.set('code', 'one-time-code')
      expect((await fetch(redirect)).ok).toBe(true)
    },
    async fetch(input, init) {
      const url = new URL(String(input)), request = new Headers(init?.headers)
      expect(init?.redirect).toBe('error')
      const auth = request.get('authorization'), issuer = 'https://mcp.linear.app', resource = issuer + (flags.fullAccess ? '/mcp' : '/mcp/readonly')
      if (init?.method === 'GET') {
        expect(auth).toBeNull()
        if (url.pathname.includes('oauth-protected-resource')) return Response.json({ resource, authorization_servers: [issuer] })
        if (url.pathname.includes('oauth-authorization-server')) return Response.json({ issuer, registration_endpoint: issuer + '/register',
          authorization_endpoint: issuer + '/authorize', token_endpoint: issuer + '/token', code_challenge_methods_supported: ['S256'] })
        return new Response(null, { status: 401 })
      }
      if (url.pathname === '/register') return Response.json({ client_id: 'xerxes-fixture' })
      if (url.pathname === '/token') {
        const body = new URLSearchParams(String(init?.body)), refresh = body.get('grant_type') === 'refresh_token'
        if (refresh) expect(body.get('refresh_token')).toBe('fixture-refresh')
        else expect(body.get('code')).toBe('one-time-code')
        requests.push({ method: refresh ? 'refresh' : 'grant', url: url.href, auth })
        if (refresh && flags.holdRefresh) { ready.resolve(); await finish.promise }
        return Response.json({ token_type: 'Bearer', access_token: refresh ? 'fixture-renewed' : 'fixture-access',
          refresh_token: refresh && flags.holdRefresh ? 'fixture-rotated' : 'fixture-refresh', expires_in: flags.short ? 15 : 3600,
          scope: flags.fullAccess ? 'read write' : 'read' })
      }
      if (init?.method === 'DELETE') return new Response(null, { status: 204 })
      const { id, method } = JSON.parse(String(init?.body))
      requests.push({ method, url: url.href, auth })
      if (flags.hold) { ready.resolve(); await finish.promise }
      if (flags.status !== 200 || (method === 'tools/call' && flags.expired)) return new Response('private failure fixture-access', { status: flags.expired ? 401 : flags.status })
      if (method === 'notifications/initialized') return new Response(null, { status: 202 })
      const result = method === 'initialize' ? { capabilities: { tools: {} }, protocolVersion: '2025-06-18', serverInfo: { name: 'fixture', version: '1' } }
        : method === 'tools/list' ? { tools: flags.empty ? [] : [{ name: 'list_issues', inputSchema: { type: 'object' }, description: flags.description }] }
        : method === 'tools/call' ? { content: [{ type: 'text', text: flags.result }] } : { resources: [], prompts: [] }
      if (method === 'tools/call' && flags.notify) {
        const frames = [{ jsonrpc: '2.0', method: 'notifications/tools/list_changed' }, { jsonrpc: '2.0', id, result }]
        return new Response(frames.map(frame => `event: message\ndata: ${JSON.stringify(frame)}\n\n`).join(''), { headers: { 'Content-Type': 'text/event-stream' } })
      }
      return Response.json({ jsonrpc: '2.0', id, result }, { headers: { 'Mcp-Session-Id': 'fixture' } })
    },
  }
  const connectors = new HostedConnectors(ports)
  return { connectors, ports, flags, manager, file, requests, secrets, ready, finish }
}

async function settled(host: HostedConnectors) {
  for (let n = 0; n < 200; n++) {
    const status = await host.settings({ action: 'status' })
    if (!status.ok) throw new Error(status.error)
    if (status.connections.every(row => row.state !== 'pending')) return status.connections
    await Bun.sleep(5)
  }
  throw new Error('Connector remained pending')
}

function registered(host: HostedConnectors) {
  const tools = new ToolRegistry(), names = host.register(tools)
  expect(names).toHaveLength(1)
  const call: ToolCall = { id: 'tool', type: 'function', function: { name: names[0]!, arguments: {} } }
  return (sessionId = 'desk', signal?: AbortSignal) => tools.execute(call, { sessionId, metadata: {} }, signal)
}

const linear = { action: 'connect', id: 'linear', readonly: true }

test('pending status reflects the active step, not a stale error or an assumed consent prompt', () => withTempDir(async home => {
  const { ports, ready, finish, flags } = fixture(home)
  const open = Promise.withResolvers<URL>(), save = Promise.withResolvers<void>(), writing = Promise.withResolvers<void>()
  const host = new HostedConnectors({ ...ports,
    async open(input) { open.resolve(new URL(input)) },
    vault: { ...ports.vault, async set(k, value) { writing.resolve(); await save.promise; await ports.vault.set(k, value) } },
  })
  const status = () => host.settings({ action: 'status' })
  try {
    flags.hold = true
    expect(await host.settings(linear)).toMatchObject({ connections: [{ state: 'pending', stage: 'preparing' }] })
    const url = await open.promise
    await Bun.sleep(0)
    expect(await status()).toMatchObject({ connections: [{ stage: 'consent' }] })
    await ports.open(url.href)
    await ready.promise
    expect(await status()).toMatchObject({ connections: [{ stage: 'discovery' }] })
    finish.resolve(); await writing.promise
    expect(await status()).toMatchObject({ connections: [{ stage: 'saving' }] })
    save.resolve()
    expect((await settled(host))[0]).not.toHaveProperty('stage')
  } finally { finish.resolve(); save.resolve(); await host.close() }
}))

test.each([
  ['network', /reach|unavailable/i], ['dns', /reach|unavailable/i], ['metadata', /resource|endpoint/i], ['malformed', /endpoint/i],
  ['unsupported', /registration/i], ['registration', /registration/i],
  ['launch', /open.*browser/i], ['denied', /denied/i], ['callback', /verify|verified/i], ['exchange', /exchange/i],
] as const)('Linear safely identifies the failing step: %s', (stage, message) => withTempDir(async home => {
  const { ports, secrets } = fixture(home)
  const calls: string[] = []
  const host = new HostedConnectors({ ...ports,
    dnsLookup: async () => stage === 'dns' ? [] : ['93.184.216.34'],
    async fetch(input, init) {
      const path = new URL(String(input)).pathname
      calls.push(path)
      if (stage === 'network') throw new Error('https://private.example/fixture-access')
      if (stage === 'metadata' && path.includes('oauth-protected-resource')) return Response.json({ resource: 'https://private.example' })
      if (stage === 'malformed' && path.includes('oauth-protected-resource')) return new Response('fixture-sensitive')
      if (stage === 'unsupported' && path.includes('oauth-authorization-server')) return Response.json({ issuer: 'https://mcp.linear.app', code_challenge_methods_supported: ['S256'] })
      if ((stage === 'registration' && path === '/register') || (stage === 'exchange' && path === '/token')) return new Response('fixture-sensitive', { status: 400 })
      return ports.fetch(input, init)
    },
    async open(input) {
      calls.push('browser')
      if (stage === 'launch') throw new Error(`fixture-launch ${input}`)
      const q = new URL(input).searchParams, cb = new URL(q.get('redirect_uri')!)
      cb.searchParams.set('state', q.get('state')!)
      if (stage === 'denied') cb.searchParams.set('error', 'access_denied')
      else cb.searchParams.set('code', 'one-time-code')
      if (stage === 'callback') cb.searchParams.set('iss', 'https://private.example')
      cb.searchParams.set('error_description', 'fixture-private')
      await fetch(cb)
    },
  })
  try {
    await host.settings(linear)
    const rows = await settled(host)
    expect(rows).toMatchObject([{ state: 'failed', installed: false, readonly: true }])
    expect(rows[0]?.error).toMatch(message)
    expect(JSON.stringify(rows)).not.toMatch(/https?:|fixture-|one-time-code|state=|denied, timed out/)
    expect(calls.includes('browser')).toBe(['launch', 'denied', 'callback', 'exchange'].includes(stage))
    expect(calls.filter(path => path === '/token')).toHaveLength(stage === 'exchange' ? 1 : 0)
    expect(secrets.size).toBe(0)
  } finally { await host.close() }
}))

test.each(['success', 'empty', 'locked', 'stale', 'exchange', 'rejected', 'offline', 'cancel', 'tab closed'] as const)('Linear browser waits for this installation: %s', mode => withTempDir(async home => {
  const { ports, flags, ready, finish, file, secrets, requests } = fixture(home)
  const response = Promise.withResolvers<Response>(), saving = Promise.withResolvers<void>(), save = Promise.withResolvers<void>()
  flags.hold = true; flags.empty = mode === 'empty'
  if (mode === 'rejected') flags.status = 403
  if (mode === 'offline') flags.status = 503
  const host = new HostedConnectors({ ...ports,
    async open(input) {
      const params = new URL(input).searchParams, cb = new URL(params.get('redirect_uri')!)
      cb.searchParams.set('state', params.get('state')!); cb.searchParams.set('code', 'one-time-code')
      const page = await fetch(cb)
      response.resolve(page)
      // Some browser launchers don't return until the page closes. Consent must still proceed.
      await save.promise
    },
    async fetch(input, init) {
      if (mode === 'exchange' && String(input).endsWith('/token')) return new Response('fixture-code', { status: 400 })
      return ports.fetch(input, init)
    },
    vault: { ...ports.vault, async set(k, value) {
      saving.resolve(); await save.promise
      if (mode === 'locked') throw new Error('fixture-vault')
      await ports.vault.set(k, value)
      if (mode === 'stale') await writeFile(file, '{"servers":[]}')
    } },
  })
  try {
    await host.settings(linear)
    const page = await response.promise
    expect(page.headers.get('content-type')).toContain('text/html')
    expect(page.headers.get('cache-control')).toBe('no-store')
    expect(page.headers.get('referrer-policy')).toBe('no-referrer')
    expect(page.headers.get('content-security-policy')).toContain("frame-ancestors 'none'")
    const reader = page.body!.pipeThrough(new TextDecoderStream()).getReader()
    let html = ''
    while (!html.includes('Checking Linear access')) {
      const chunk = await reader.read()
      if (chunk.done) throw new Error('No checking page')
      html += chunk.value
    }
    expect(html).not.toContain('Linear is connected')
    // Chromium does not match :last-child until the streamed parent closes. A rule
    // hiding non-final siblings makes the entire progress message invisible until then.
    expect(html.match(/<style>([\s\S]*?)<\/style>/)?.[1]).not.toContain(':not(:last-child)')
    if (mode === 'tab closed') await reader.cancel()
    const remaining = (async () => {
      for (;;) { const chunk = await reader.read(); if (chunk.done) return; html += chunk.value }
    })()
    if (mode !== 'exchange') {
      await ready.promise
      expect(secrets.size).toBe(0)
      expect(host.register(new ToolRegistry())).toEqual([])
    }
    if (mode === 'cancel') await host.settings({ action: 'cancel', id: 'linear' })
    finish.resolve()
    if (!['empty', 'exchange', 'cancel', 'rejected', 'offline'].includes(mode)) {
      await saving.promise
      expect(host.register(new ToolRegistry())).toEqual([])
      expect(secrets.size).toBe(0)
      await Bun.sleep(0)
      expect(html).not.toContain('Linear is connected')
    }
    save.resolve()
    const status = await settled(host)
    await remaining
    if (mode !== 'tab closed') {
      const heading = { success: 'Linear is connected', empty: 'Linear returned no tools', locked: 'credential store',
        stale: 'save this connection', exchange: 'sign-in didn’t finish', cancel: 'Sign-in not confirmed',
        rejected: 'Linear rejected access', offline: 'reach Linear' }
      expect(html).toContain(heading[mode])
      expect(html.includes('Linear is connected')).toBe(mode === 'success')
      expect(html).not.toMatch(/<script|fixture-|one-time-code|state=|127\.0\.0\.1|https?:\/\//)
    }
    const connected = mode === 'success' || mode === 'tab closed'
    expect(status[0]?.state === 'connected').toBe(connected)
    if (mode === 'rejected') expect(status[0]?.error).toMatch(/rejected/i)
    expect(secrets.size).toBe(connected ? 1 : 0)
    expect(requests.filter(r => r.method === 'grant')).toHaveLength(mode === 'exchange' ? 0 : 1)
    if (connected) expect(await registered(host)()).toContain('ABC-1')
  } finally { finish.resolve(); save.resolve(); await host.close() }
}))

test('a failed reconnect cannot report success from the previous Linear connection', () => withTempDir(async home => {
  const { ports, flags, secrets, requests } = fixture(home)
  const pages: Promise<string>[] = []
  const host = new HostedConnectors({ ...ports, async open(input) {
    const params = new URL(input).searchParams, cb = new URL(params.get('redirect_uri')!)
    cb.searchParams.set('state', params.get('state')!); cb.searchParams.set('code', 'one-time-code')
    pages.push(fetch(cb).then(page => page.text()))
  } })
  try {
    await host.settings(linear); await settled(host)
    expect(await pages[0]).toContain('Linear is connected')
    const prior = [...secrets], call = registered(host)
    flags.empty = true
    await host.settings({ ...linear, action: 'reconnect' })
    expect(await settled(host)).toMatchObject([{ state: 'connected', error: expect.stringContaining('No tools') }])
    expect(await pages[1]).toContain('Linear returned no tools')
    expect(await pages[1]).not.toContain('Linear is connected')
    expect([...secrets]).toEqual(prior)
    expect(await call()).toContain('ABC-1')
    expect(requests.filter(r => r.method === 'tools/call')).toHaveLength(1)
  } finally { await host.close() }
}))

test.each(['read', 'write'] as const)('a stalled sign-in vault %s cannot install late or block shutdown', phase => withTempDir(async home => {
  const { ports, secrets, flags } = fixture(home)
  const gate = Promise.withResolvers<void>(), started = Promise.withResolvers<void>()
  const pause = async () => { started.resolve(); await gate.promise }
  const options = { ...ports, saveTimeoutMs: 40, vault: { ...ports.vault,
    async get(k: string) { if (phase === 'read') await pause(); return ports.vault.get(k) },
    async set(k: string, value: string) { if (phase === 'write') await pause(); await ports.vault.set(k, value) },
  } }
  const host = new HostedConnectors(options)
  try {
    await host.settings(linear)
    await started.promise
    expect(await settled(host)).toMatchObject([{ state: 'failed', error: expect.stringMatching(/credential store.*timed out/i) }])
    if (phase === 'write') expect(await host.settings(linear)).toMatchObject({ ok: false, error: expect.stringContaining('credential store') })
    expect(await Promise.race([host.close().then(() => true), Bun.sleep(200).then(() => false)])).toBeTrue()
    gate.resolve()
    await Bun.sleep(5)
    expect(secrets.size).toBe(0)
    expect(flags.reloads).toBe(0)
    expect(ports.store.read().servers).toEqual([])
  } finally { gate.resolve(); await host.close() }
}))

test.each(['saving', 'saved'] as const)('an expired non-renewable grant is never advertised: %s', when => withTempDir(async home => {
  const { ports, secrets, requests } = fixture(home)
  const advance = () => setSystemTime(new Date(Date.now() + 120_000))
  let page: Promise<string> | undefined
  const host = new HostedConnectors({ ...ports,
    async open(input) {
      const params = new URL(input).searchParams, cb = new URL(params.get('redirect_uri')!)
      cb.searchParams.set('state', params.get('state')!); cb.searchParams.set('code', 'one-time-code')
      page = fetch(cb).then(response => response.text())
    },
    async fetch(input, init) {
      if (String(input).endsWith('/token')) return Response.json({ access_token: 'fixture-access', token_type: 'Bearer', expires_in: 60 })
      return ports.fetch(input, init)
    },
    vault: { ...ports.vault, async set(k, value) { await ports.vault.set(k, value); if (when === 'saving') advance() } },
  })
  try {
    await host.settings(linear)
    const state = await settled(host)
    if (when === 'saved') {
      expect(state[0]?.state).toBe('connected')
      expect(await page).toContain('Linear is connected')
      advance()
    } else {
      expect(await page).toContain('Linear access expired')
      expect(secrets.size).toBe(0)
    }
    expect(host.register(new ToolRegistry())).toEqual([])
    expect(await settled(host)).toMatchObject([{ state: 'expired', tools: [] }])
    expect(requests.some(r => r.method === 'tools/list')).toBeTrue()
    expect(requests.some(r => r.method === 'tools/call')).toBeFalse()
  } finally { setSystemTime(); await host.close() }
}))

test.each(['revision', 'collision', 'offline', 'trust', 'detach'] as const)('OAuth stops before the next operation after %s changes', mode => withTempDir(async home => {
  const { ports, flags, secrets, requests, file } = fixture(home)
  const owner = {}, operations: string[] = []
  const host = new HostedConnectors({ ...ports,
    async fetch(input, init) {
      const path = new URL(String(input)).pathname
      operations.push(path)
      const response = await ports.fetch(input, init)
      if (mode === 'revision' && path.includes('oauth-authorization-server')) await writeFile(file, '{"servers":[]}')
      if (mode === 'collision' && path === '/register') await writeFile(ports.manual.path, '[{"name":"linear","command":"disabled","enabled":false}]')
      return response
    },
    async open(url) {
      operations.push('browser'); await ports.open(url)
      if (mode === 'offline') flags.network = false
      if (mode === 'trust') flags.private = false
      if (mode === 'detach') host.detach(owner)
    },
  })
  await host.settings(linear, owner, () => flags.private)
  for (let i = 0; i < 100; i++) {
    const status = await host.settings({ action: 'status' })
    if (!status.ok || !status.connections.some(row => row.state === 'pending')) break
    await Bun.sleep(2)
  }
  await Bun.sleep(5)
  await host.close()
  expect(operations.at(-1)).toBe(mode === 'revision' ? '/.well-known/oauth-authorization-server' : mode === 'collision' ? '/register' : 'browser')
  expect(requests).toEqual([])
  expect(secrets.size).toBe(0)
}))

test('active refresh checks saved endpoint again after DNS and before sending a rotating secret', () => withTempDir(async home => {
  const { ports, flags, requests, file } = fixture(home)
  let invalidate = false, duringRefresh = false
  const host = new HostedConnectors({ ...ports,
    async fetch(input, init) {
      if (invalidate && String(input).includes('oauth-authorization-server')) duringRefresh = true
      return ports.fetch(input, init)
    },
    async dnsLookup() {
      if (duringRefresh) await writeFile(file, '{"servers":[]}')
      return ['93.184.216.34']
    },
  })
  flags.short = true
  await host.settings(linear); await settled(host)
  requests.length = 0; invalidate = true
  await expect(registered(host)()).rejects.toThrow()
  expect(duringRefresh).toBeTrue()
  expect(requests).toEqual([])
  expect(host.register(new ToolRegistry())).toEqual([])
  await host.close()
}))

test('list_changed cannot publish credentials or let a stale tool execute; escaped keys are filtered from results', () => withTempDir(async home => {
  const { connectors, flags, requests } = fixture(home)
  const key = 'fixture-"private\\key'
  await connectors.settings({ action: 'connect', id: 'github', key })
  await settled(connectors)
  const call = registered(connectors)
  flags.notify = true; flags.description = `secret: ${key}`; flags.result = key
  const output = await call().catch(error => String(error))
  expect(output).not.toContain('fixture-')
  for (let i = 0; i < 50 && requests.filter(r => r.method === 'tools/list').length < 2; i++) await Bun.sleep(2)
  await Bun.sleep(5)
  expect(requests.filter(r => r.method === 'tools/list')).toHaveLength(2)
  const registry = new ToolRegistry()
  expect(connectors.register(registry)).toEqual([])
  expect(JSON.stringify([registry.definitions(), await settled(connectors)])).not.toContain('fixture-')
  await expect(call()).rejects.toThrow()
  expect(requests.filter(r => r.method === 'tools/call')).toHaveLength(1)
  await connectors.close()
}))

test('a provider withdrawing its last tool no longer reports Connected', () => withTempDir(async home => {
  const { connectors, flags, requests } = fixture(home)
  try {
    await connectors.settings({ action: 'connect', id: 'deepwiki' })
    expect(await settled(connectors)).toMatchObject([{ state: 'connected', tools: ['list_issues'] }])
    const call = registered(connectors)
    flags.empty = true; flags.notify = true
    await call()
    await waitUntil(() => flags.reloads === 2)
    expect(requests.filter(r => r.method === 'tools/list')).toHaveLength(2)
    expect(await settled(connectors)).toMatchObject([{ state: 'failed', tools: [], error: expect.stringContaining('No tools') }])
    expect(connectors.register(new ToolRegistry())).toEqual([])
    await expect(call()).rejects.toThrow()
    expect(requests.filter(r => r.method === 'tools/call')).toHaveLength(1)
  } finally { await connectors.close() }
}))

test('failed fresh authorization cannot replace the saved grant with a pre-discovery rotation', () => withTempDir(async home => {
  const { connectors, flags, secrets, requests } = fixture(home)
  await connectors.settings(linear); await settled(connectors)
  const saved = [...secrets], call = registered(connectors)
  flags.short = true; flags.empty = true
  await connectors.settings({ ...linear, action: 'reconnect' }); await settled(connectors)
  expect(requests.some(r => r.method === 'refresh')).toBeTrue()
  expect([...secrets]).toEqual(saved)
  expect(await call()).toContain('ABC-1')
  await connectors.close()
}))

test('a late settings conflict after the staged vault write rolls back the exact prior grant', () => withTempDir(async home => {
  const { connectors, flags, secrets, ports } = fixture(home)
  await connectors.settings(linear); await settled(connectors)
  const saved = [...secrets], call = registered(connectors), write = ports.vault.set
  let writes = 0
  ports.vault.set = async (name, value) => {
    await write(name, value)
    if (++writes === 1) ports.store.replace({ name: 'other', url: 'https://other.example/mcp', transport: 'streamable_http' }, ports.store.read().revision, true)
  }
  flags.short = true
  await connectors.settings({ ...linear, action: 'reconnect' }); await settled(connectors)
  expect(writes).toBe(2)
  expect([...secrets]).toEqual(saved)
  expect(await call()).toContain('ABC-1')
  await connectors.close()
}))

test('cancelling one waiter preserves an in-flight rotation; no cancelled or expired-session tool is replayed', () => withTempDir(async home => {
  const { connectors, flags, secrets, requests, ready, finish } = fixture(home)
  flags.short = true
  await connectors.settings(linear); await settled(connectors)
  const call = registered(connectors), abort = new AbortController()
  flags.short = false; flags.holdRefresh = true; requests.length = 0
  const cancelled = call('desk', abort.signal)
  await ready.promise
  const second = call()
  abort.abort()
  await expect(cancelled).rejects.toThrow()
  finish.resolve()
  expect(await second).toContain('ABC-1')
  expect(requests.map(r => r.method)).toEqual(['refresh', 'tools/call'])
  expect([...secrets.values()][0]).toContain('fixture-rotated')
  flags.result = 'fixture-refresh'
  await expect(call()).rejects.toThrow(/^(?!.*fixture-).+$/)
  flags.status = 404
  await expect(call()).rejects.toThrow()
  expect(requests.map(r => r.method)).toEqual(['refresh', 'tools/call', 'tools/call', 'tools/call'])
  await connectors.close()
}))

test('disconnect CAS conflict leaves both the stored key and live tools intact', () => withTempDir(async home => {
  const { connectors, ports, secrets, flags } = fixture(home)
  await connectors.settings({ action: 'connect', id: 'github', key: 'fixture-secret' }); await settled(connectors)
  const call = registered(connectors), saved = [...secrets]
  const remove = ports.store.remove.bind(ports.store)
  ports.store.remove = (name, revision) => {
    ports.store.replace({ name: 'other', url: 'https://other.example/mcp', transport: 'streamable_http' }, revision, true)
    return remove(name, revision)
  }
  expect((await connectors.settings({ action: 'disconnect', id: 'github' })).ok).toBeFalse()
  expect([...secrets]).toEqual(saved)
  expect(flags.reloads).toBe(1)
  expect(await call()).toContain('ABC-1')
  await connectors.close()
}))

test('a locked vault rolls disconnect back without losing the live session', () => withTempDir(async home => {
  const { connectors, ports, flags } = fixture(home)
  await connectors.settings({ action: 'connect', id: 'github', key: 'fixture-secret' }); await settled(connectors)
  const call = registered(connectors)
  ports.vault.delete = async () => { throw new Error('fixture-secret') }
  expect(await connectors.settings({ action: 'disconnect', id: 'github' })).toMatchObject({ ok: false, error: expect.stringContaining('credential store') })
  expect(flags.reloads).toBe(1)
  expect(await settled(connectors)).toMatchObject([{ state: 'connected' }])
  expect(await call()).toContain('ABC-1')
  await connectors.close()
}))

test('switching endpoint after failed restore removes the persisted old grant only on success', () => withTempDir(async home => {
  const { connectors, ports, secrets, flags } = fixture(home)
  await connectors.settings({ action: 'connect', id: 'github', key: 'old-key' }); await settled(connectors); await connectors.close()
  const next = new HostedConnectors(ports)
  flags.status = 401; await next.restore()
  const replace = { action: 'reconnect', id: 'github', readonly: true, key: 'new-key' }
  await next.settings(replace); await settled(next)
  expect([...secrets.values()]).toEqual(['"old-key"'])
  flags.status = 200; await next.settings(replace); await settled(next)
  expect([...secrets.values()]).toEqual(['"new-key"'])
  await next.close()
}))

test.each(['user', 'project', 'live'] as const)('a case-insensitive %s name collision blocks a hosted connection before sign-in', source => withTempDir(async home => {
  const { connectors, ports, manager, requests } = fixture(home)
  const manual = { name: 'Linear', command: 'untouched', enabled: false }
  await startConfiguredMcpServers(manager, { home, workspace: home, allowWorkspace: true, report() {} })
  if (source === 'live') await manager.addServer(manual, 'project')
  else await writeFile(source === 'project' ? join(home, '.mcp.json') : ports.manual.path, JSON.stringify([manual]))
  try {
    expect(await connectors.settings(linear)).toMatchObject({ ok: false, error: expect.stringContaining('name') })
    expect(requests).toEqual([])
  } finally { await connectors.close(); await manager.stopAll() }
}))

test.each(['connect', 'restore', 'detach', 'turn'] as const)('Desktop proof and private access stay bound to the initiating socket and session: %s', stage => withTempDir(async home => {
  const project = join(home, 'workspace'), session_key = 'private-native', socket = new Socket()
  await mkdir(join(home, 'daemon')); await mkdir(join(project, '.git'), { recursive: true })
  const auth = desktopPersonalization(home)
  if (!auth) throw new Error('Temporary proof key unavailable')
  const { ports, requests, flags, ready, finish } = fixture(home)
  if (stage === 'restore') ports.store.replace({ name: 'deepwiki', transport: 'streamable_http', url: 'https://mcp.deepwiki.com/mcp' }, ports.store.read().revision, true)
  flags.hold = stage !== 'turn'
  flags.fullAccess = true
  const tools = new ToolRegistry({ deferredToolLoading: true })
  registerToolSearchTool(tools)
  let name = ''
  const connectors: HostedConnectors = new HostedConnectors({ ...ports, eligible: id => server.isGoogleDesktopTurn(id),
    changed() { name = connectors.register(tools)[0] ?? '' } })
  const schemas: string[][] = [], results: string[] = []
  const pause = Promise.withResolvers<void>()
  const runner = new AgentTurnRunner({ model: 'offline-test', toolRegistry: tools, toolExecutor: tools, permissionMode: 'accept-all',
    privateDesktopTurn: id => connectors.eligible(id), llm: { async *stream(request) {
      const round = schemas.push((request.tools ?? []).map(t => t.function.name))
      results.push(String(request.messages.at(-1)?.content))
      if (round === 3) await pause.promise
      if (round > 3) { yield { content: 'Done' }; return }
      const call: ToolCall = { id: `step-${round}`, type: 'function', function: round === 1
        ? { name: 'ToolSearchTool', arguments: { query: name } } : { name, arguments: {} } }
      yield { toolCalls: [call] }
    } },
  })
  const runtime = new InMemoryDaemonRuntime(runner, { model: 'offline-test', currentProjectDirectory: project, sessionDirectory: join(home, 'sessions') })
  const server: DaemonServer = new DaemonServer({ projectDirectory: project, skillDirectories: [], runtime,
    socketPath: join(home, 'fake.sock'), personalization: auth, connectors })
  const client = new InMemoryDaemonClient(server)
  const connection = Object.assign(client.connection, { socket, buffer: '', decoder: new TextDecoder(), pendingRequestBytes: 0,
    pendingRequestCount: 0, queuedOutputBytes: 0, outputQueue: [], outputQueueHead: 0, outputBlocked: false, queue: Promise.resolve() })
  server['connections'].add(connection)
  server['rawConnectionsCache'] = [connection]
  const host = new DaemonRpc({ env: { XERXES_HOME: home }, personalDesktop: true, projectDir: project })
  Object.assign(host, { socket, personalSocket: socket, ensure: async () => {}, send: client.call.bind(client) })
  const method = 'mcp.connectors', connect = { action: 'connect', id: 'linear', session_key }
  try {
    expect((await host.call('initialize', { session_key })).personalization_supported).toBe(true)
    const session = runtime.sessionStatus(session_key)!
    if (stage !== 'turn') {
      if (stage !== 'restore') expect((await host.call(method, { action: 'connect', id: 'deepwiki', session_key })).ok).toBe(true)
      await ready.promise
      if (stage === 'detach') client.close()
      else session.metadata.shared = true
      finish.resolve()
      const status = await settled(connectors)
      expect(requests.map(r => r.method)).toEqual(['initialize'])
      expect(status.some(row => row.state === 'connected')).toBe(false)
      expect(ports.store.read().servers).toHaveLength(stage === 'restore' ? 1 : 0)
      return
    }
    expect((await client.call(method, { ...connect, proof: 'forged' })).ok).toBe(false)
    expect((await client.call(method, { ...connect, proof: host['personalProof']('\0mcp.google') })).ok).toBe(false)
    session.metadata.shared = true
    expect((await host.call(method, connect)).ok).toBe(false)
    delete session.metadata.shared
    expect(requests).toEqual([])
    expect((await host.call(method, connect)).ok).toBe(true)
    expect(await settled(connectors)).toMatchObject([{ state: 'connected', readonly: false }])
    expect(name).toStartWith('mcp__linear__list_issues_')
    expect((await host.call('turn.submit', { session_key, text: 'list my issues' })).ok).toBe(true)
    await waitUntil(() => schemas.length === 3 || !server['turnOwners'].has(session_key))
    expect(schemas[0]).toContain('ToolSearchTool')
    expect(schemas[0]).not.toContain(name)
    expect(schemas[1]).toContain(name)
    expect(results[2]).toContain('ABC-1')
    expect(server.isGoogleDesktopTurn(session.id)).toBe(true)
    client.close()
    pause.resolve()
    await waitUntil(() => !session.activeTurnId)
    expect(schemas[3]).not.toContain(name)
    expect(requests.filter(r => r.method === 'tools/call')).toHaveLength(1)
    expect(JSON.stringify(session.messages)).not.toContain('fixture-access')
    await expect(registered(connectors)(session.id)).rejects.toThrow('private')
  } finally {
    finish.resolve(); pause.resolve(); server['connections'].delete(connection); client.close(); socket.destroy(); auth.close(); await server.stop()
  }
}))

test('Linear: consent, actual Streamable HTTP discovery, private tool call, restart, refresh and disconnect', () => withTempDir(async home => {
  const { connectors, flags, ports, manager, file, requests, secrets } = fixture(home)
  expect(await connectors.settings({ action: 'status' })).toEqual({ ok: true, connections: [] })
  expect(requests).toEqual([])
  expect(await connectors.settings({ action: 'connect', id: 'linear', readonly: true })).toMatchObject({ ok: true, connections: [{ state: 'pending' }] })
  const rows = await settled(connectors)
  expect(rows).toEqual([{ id: 'linear', state: 'connected', installed: true, readonly: true, tools: ['list_issues'] }])
  expect(manager.listServers()).toEqual([])
  expect(flags.reloads).toBe(1)
  expect(requests.map(r => r.method)).toContain('tools/list')
  expect(requests.find(r => r.method === 'initialize')).toMatchObject({ auth: 'Bearer fixture-access', url: 'https://mcp.linear.app/mcp/readonly' })
  expect((await readFile(file, 'utf8')) + JSON.stringify(rows)).not.toContain('fixture-')
  const call = registered(connectors)
  await expect(call('other')).rejects.toThrow('private')
  await expect(runAsDelegate('subagent', () => call())).rejects.toThrow('private')
  flags.network = false
  await expect(call()).rejects.toThrow()
  flags.network = true
  expect(requests.filter(r => r.method === 'tools/call')).toHaveLength(0)
  expect(await call()).toContain('ABC-1')
  await connectors.close()
  expect(secrets.size).toBe(1)
  for (const [k, value] of secrets) secrets.set(k, value.replace(/"expires_at":[0-9.]+/, '"expires_at":1'))
  const next = new HostedConnectors(ports)
  await next.restore()
  expect(await settled(next)).toEqual(rows)
  expect(requests.filter(r => r.method === 'refresh')).toHaveLength(1)
  const fresh = registered(next)
  expect(await fresh()).toContain('ABC-1')
  expect(requests.at(-1)?.auth).toBe('Bearer fixture-renewed')
  flags.expired = true
  await expect(fresh()).rejects.toThrow()
  expect(requests.filter(r => r.method === 'tools/call')).toHaveLength(3)
  expect(await settled(next)).toMatchObject([{ state: 'expired', installed: true }])
  expect(await next.settings({ action: 'disconnect', id: 'linear' })).toEqual({ ok: true, connections: [] })
  await expect(fresh()).rejects.toThrow()
  expect(secrets.size).toBe(0)
  await next.close()
}))

test('API keys never enter settings, server config, status or errors; failed replacements keep working tools', () => withTempDir(async home => {
  const { connectors, requests, file, secrets, flags } = fixture(home)
  const key = 'fixture-github-key'
  expect((await connectors.settings({ action: 'connect', id: 'github', key })).ok).toBe(true)
  expect(await settled(connectors)).toMatchObject([{ state: 'connected' }])
  expect(requests.at(-1)?.auth).toBe(`Bearer ${key}`)
  expect(await readFile(file, 'utf8')).not.toContain(key)
  const call = registered(connectors)
  flags.status = 401
  await connectors.settings({ action: 'reconnect', id: 'github', key: 'bad-secret' })
  const status = await settled(connectors)
  expect(status[0]?.error).toBeTruthy()
  expect(JSON.stringify(status)).not.toMatch(/fixture|bad-secret/)
  expect([...secrets.values()].join('')).not.toContain('bad-secret')
  flags.status = 200
  expect(await call()).toContain('ABC-1')
  expect(requests.at(-1)?.auth).toBe(`Bearer ${key}`)
  await connectors.close()
}))

test.each(['empty', 'redirect', 'dns', 'cancel', 'stale', 'collision', 'offline', 'locked'] as const)('no partial install after %s', mode => withTempDir(async home => {
  const { connectors, ports, requests, secrets, flags, manager, file, ready, finish } = fixture(home)
  const id = 'github'
  flags.empty = mode === 'empty'; flags.blocked = mode === 'dns'; flags.network = mode !== 'offline'
  flags.hold = mode === 'cancel' || mode === 'stale'
  if (mode === 'locked') ports.vault.set = async () => { throw new Error('do-not-log') }
  if (mode === 'redirect') flags.status = 307
  if (mode === 'collision') await manager.addServer({ name: id, command: 'untouched', enabled: false }, 'project')
  const answer = await connectors.settings({ action: 'connect', id, key: 'do-not-log' })
  if (flags.hold) {
    await ready.promise
    if (mode === 'cancel') await connectors.settings({ action: 'cancel', id })
    else await writeFile(file, '{"servers":[]}')
    finish.resolve()
  }
  const status = flags.network ? await settled(connectors) : []
  expect(status.some(row => row.installed)).toBe(false)
  expect(JSON.stringify([answer, status])).not.toContain('do-not-log')
  expect(connectors.register(new ToolRegistry())).toEqual([])
  if (mode === 'collision' || mode === 'offline' || mode === 'dns') expect(requests).toEqual([])
  await connectors.close()
  expect(secrets.size).toBe(0)
  expect(ports.store.read().servers).toEqual([])
}))

test('public servers bypass the vault; refusing injected configuration never starts discovery', () => withTempDir(async home => {
  const { connectors, ports, requests, secrets } = fixture(home)
  for (const params of [{ id: 'unknown' }, { id: 'deepwiki', url: 'https://example.com' }, { id: 'deepwiki', key: 'key' },
    { id: 'github', key: 'header\r\nvalue' }, { id: 'github', readonly: true }, { id: 'linear', key: 'key' }]) {
    expect((await connectors.settings({ action: 'connect', ...params })).ok).toBe(false)
  }
  expect(requests).toEqual([])
  expect((await connectors.settings({ action: 'connect', id: 'deepwiki' })).ok).toBe(true)
  expect(await settled(connectors)).toMatchObject([{ state: 'connected' }])
  expect(requests.at(-1)?.auth).toBeNull()
  expect(secrets.size).toBe(0)
  await connectors.close()
  await writeFile(ports.store.path, JSON.stringify([{ name: 'deepwiki', command: 'not-a-server' }]))
  const next = new HostedConnectors(ports), count = requests.length
  await next.restore()
  expect(next.register(new ToolRegistry())).toEqual([])
  expect(requests.length).toBe(count)
  await next.close()
}))

test('Slack asks for a Client ID once, then reconnects with the saved one', () => withTempDir(async home => {
  const { ports, secrets } = fixture(home), used: string[] = [], clientId = '2141029472.691202649728'
  const host = new HostedConnectors({ ...ports,
    async open(url) {
      const params = new URL(url).searchParams, back = new URL(params.get('redirect_uri')!)
      used.push(params.get('client_id')!)
      back.search = new URLSearchParams({ state: params.get('state')!, code: 'one-time-code' }).toString()
      await fetch(back)
    },
    async fetch(input, init) {
      if (String(input) === 'https://slack.com/api/oauth.v2.user.access') return Response.json({ ok: true, access_token: 'xoxp-fixture', token_type: 'Bearer', scope: 'users:read,channels:read' })
      expect(String(input)).toBe('https://mcp.slack.com/mcp')
      if (init?.method === 'DELETE') return new Response(null, { status: 204 })
      expect(new Headers(init?.headers).get('authorization')).toBe('Bearer xoxp-fixture')
      return ports.fetch('https://mcp.linear.app/mcp/readonly', init)
    },
  })
  try {
    for (const bad of [{}, { client_id: 'xoxp-not-an-id' }, { client_id: 5 }, { key: clientId }]) expect(await host.settings({ action: 'connect', id: 'slack', ...bad })).toMatchObject({ ok: false })
    expect(await host.settings({ action: 'connect', id: 'linear', client_id: clientId })).toMatchObject({ ok: false })
    expect(await host.settings({ action: 'connect', id: 'slack', client_id: clientId })).toMatchObject({ ok: true })
    expect(await settled(host)).toMatchObject([{ id: 'slack', state: 'connected', installed: true }])
    expect(await host.settings({ action: 'reconnect', id: 'slack' })).toMatchObject({ ok: true })
    expect(await settled(host)).toMatchObject([{ id: 'slack', state: 'connected' }])
    expect(used).toEqual([clientId, clientId])
    expect(await readFile(join(home, 'connectors.json'), 'utf8')).not.toContain('xoxp')
    secrets.clear()
    await host.settings({ action: 'reconnect', id: 'slack' })
    expect((await settled(host))[0]?.error).toBe('Enter the Client ID of your app to reconnect.')
  } finally { await host.close() }
}))
