// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ClientError, ConfigurationError } from '../src/core/errors.js'
import {
  BrowserProviderSession, BrowserbaseProvider, BrowserUseProvider, CamofoxProvider, FirecrawlProvider,
  LocalProvider, createBrowserProviderRegistry, type CamofoxSpawner, type LocalBrowserHost,
} from '../src/operators/index.js'

interface RecordedRequest { readonly body: string | null; readonly headers: Headers; readonly method: string | undefined; readonly url: string }
const rec = (url: string, init: RequestInit): RecordedRequest => ({
  url, headers: new Headers(init.headers), method: init.method, body: typeof init.body === 'string' ? init.body : null,
})
const BB_CFG = { apiKey: 'browserbase-api-key', projectId: 'project-1' } as const
const BU_CFG = { apiKey: 'browser-use-api-key' } as const

test('complete provider registry preserves all five roles but requires explicit host configuration', async () => {
  const providers = createBrowserProviderRegistry()
  const names = ['local', 'camofox', 'browserbase', 'browser_use', 'firecrawl'] as const
  expect(providers.names()).toEqual([...names])
  for (const name of names) await expect(providers.open(name)).rejects.toBeInstanceOf(ConfigurationError)
})

test('local provider delegates lifecycle to an injected host and serializes only a safe session record', async () => {
  const events: string[] = []
  const host: LocalBrowserHost = {
    async openBrowser(o) { events.push(`open:${o.headless}`); return { id: 'host-local-1', cdpUrl: 'ws://127.0.0.1/devtools?token=local-secret' } },
    async closeBrowser(s) { events.push(`close:${s.id}`) },
  }
  const provider = new LocalProvider({ host, idFactory: () => 'local-session' })
  const session = await provider.open({ headless: false })
  expect(session.toRecord()).toEqual({ provider: 'local', session_id: 'local-session', kind: 'local', metadata: { headless: false }, cdp_url_present: true })
  expect(JSON.stringify(session)).not.toContain('local-secret')
  expect(session.cdpUrlForHost()).toContain('local-secret')
  await provider.close(session)
  expect(events).toEqual(['open:false', 'close:host-local-1'])
})

test('Camofox uses the configured host spawner without a Bun or Node process bridge', async () => {
  const requests: Array<{ readonly command: readonly string[]; readonly headless: boolean }> = []
  const events: string[] = []
  const spawner: CamofoxSpawner = {
    async spawn(req) {
      requests.push(req)
      return { id: 'camofox-host-1', cdpUrl: 'ws://127.0.0.1/camofox?token=camofox-secret', async close() { events.push('close') } }
    },
  }
  const provider = new CamofoxProvider({ command: ['camofox-host', '--serve'], spawner, idFactory: () => 'camofox-session' })
  const session = await provider.open()
  expect(requests).toEqual([{ command: ['camofox-host', '--serve'], headless: true }])
  expect(JSON.stringify(session)).not.toContain('camofox-secret')
  expect(session.toRecord()).toMatchObject({ provider: 'camofox', session_id: 'camofox-session', cdp_url_present: true })
  await provider.close(session)
  expect(events).toEqual(['close'])
})

test('Browserbase and Browser Use make redacted injected HTTP requests and keep CDP credentials private', async () => {
  const bbReqs: RecordedRequest[] = [], buReqs: RecordedRequest[] = []
  const browserbase = new BrowserbaseProvider({
    config: BB_CFG, idFactory: () => 'browserbase-session',
    fetcher: async (u, i) => { bbReqs.push(rec(u, i)); return Response.json({ id: 'browserbase-host-id', connectUrl: 'wss://connect.browserbase.test?token=browserbase-secret' }) },
  })
  const browserUse = new BrowserUseProvider({
    config: BU_CFG, idFactory: () => 'browser-use-session',
    fetcher: async (u, i) => { buReqs.push(rec(u, i)); return Response.json({ id: 'browser-use-host-id', cdp_url: 'wss://browser-use.test?token=browser-use-secret' }) },
  })
  const bbSession = await browserbase.open()
  const buSession = await browserUse.open({ headless: false })
  expect(bbReqs).toEqual([{ url: 'https://api.browserbase.com/v1/sessions', headers: expect.any(Headers), method: 'POST', body: JSON.stringify({ projectId: 'project-1' }) }])
  expect(bbReqs[0]?.headers.get('x-bb-api-key')).toBe('browserbase-api-key')
  expect(buReqs).toEqual([{ url: 'https://api.browser-use.com/v1/sessions', headers: expect.any(Headers), method: 'POST', body: JSON.stringify({ headless: false }) }])
  expect(buReqs[0]?.headers.get('authorization')).toBe('Bearer browser-use-api-key')
  for (const s of ['browserbase-secret', 'browserbase-api-key']) expect(JSON.stringify(bbSession)).not.toContain(s)
  for (const s of ['browser-use-secret', 'browser-use-api-key']) expect(JSON.stringify(buSession)).not.toContain(s)
  expect(bbSession.cdpUrlForHost()).toContain('browserbase-secret')
  expect(buSession.cdpUrlForHost()).toContain('browser-use-secret')
})

test('managed remote providers close the exact provider session through their injected HTTP port', async () => {
  const bbReqs: RecordedRequest[] = [], buReqs: RecordedRequest[] = []
  const browserbase = new BrowserbaseProvider({
    config: BB_CFG, idFactory: () => 'browserbase-session',
    fetcher: async (u, i) => {
      bbReqs.push(rec(u, i))
      return u === 'https://api.browserbase.com/v1/sessions'
        ? Response.json({ id: 'bb-remote-id', connectUrl: 'wss://browserbase.test/session' }) : new Response(null, { status: 204 })
    },
  })
  const browserUse = new BrowserUseProvider({
    config: BU_CFG, idFactory: () => 'browser-use-session',
    fetcher: async (u, i) => {
      buReqs.push(rec(u, i))
      return i.method === 'POST'
        ? Response.json({ id: 'bu-remote-id', cdp_url: 'wss://browser-use.test/session' }) : new Response(null, { status: 204 })
    },
  })
  await browserbase.close(await browserbase.open())
  await browserUse.close(await browserUse.open())
  expect(bbReqs[1]).toMatchObject({ url: 'https://api.browserbase.com/v1/sessions/bb-remote-id', method: 'POST', body: JSON.stringify({ status: 'REQUEST_RELEASE' }) })
  expect(bbReqs[1]?.headers.get('x-bb-api-key')).toBe('browserbase-api-key')
  expect(buReqs[1]).toMatchObject({ url: 'https://api.browser-use.com/v1/sessions/bu-remote-id', method: 'DELETE', body: null })
  expect(buReqs[1]?.headers.get('authorization')).toBe('Bearer browser-use-api-key')
})

test('managed provider close failures are explicit and remain retryable', async () => {
  let closeCalls = 0
  const provider = new BrowserbaseProvider({
    config: BB_CFG, idFactory: () => 'browserbase-session',
    fetcher: async u => u === 'https://api.browserbase.com/v1/sessions'
      ? Response.json({ id: 'bb-remote-id', connectUrl: 'wss://browserbase.test/session' })
      : new Response(null, { status: ++closeCalls === 1 ? 503 : 204 }),
  })
  const session = await provider.open()
  await expect(provider.close(session)).rejects.toThrow('session close failed with status 503')
  await expect(provider.close(session)).resolves.toBeUndefined()
  expect(closeCalls).toBe(2)
})

test('Firecrawl is a configured request capability, not fabricated browser automation', async () => {
  const session = await new FirecrawlProvider({ config: { apiKey: 'firecrawl-api-key' }, idFactory: () => 'firecrawl-session' }).open()
  expect(session.toRecord()).toEqual({ provider: 'firecrawl', session_id: 'firecrawl-session', kind: 'request', metadata: { headless: true }, cdp_url_present: false })
  expect(JSON.stringify(session)).not.toContain('firecrawl-api-key')
})

test('provider failures redact external response and metadata credentials', async () => {
  const provider = new BrowserbaseProvider({ config: BB_CFG, fetcher: async () => { throw new Error('request carried browserbase-api-key') } })
  await expect(provider.open()).rejects.toEqual(expect.objectContaining({ name: ClientError.name, message: 'Client browserbase: session request failed' }))
  const session = new BrowserProviderSession({
    provider: 'local', sessionId: 'redacted-metadata', kind: 'local', metadata: { api_key: 'do-not-leak', token_count: 3, visible: true },
  })
  expect(session.toRecord().metadata).toEqual({ visible: true })
})
