// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { asHubHealthState, hubNoticeKind, type HubHealthDismissed, type HubHealthState } from '../src/desktop/hubHealthShared.js'
import { createHubHealth, HUB_FOCUS_RECHECK_MS, hubHealthChannels, readHealthz, registerHubHealthIpc, type HubHealthPort } from '../src/desktop/main/hubHealth.js'
import { HubHealthNoticeView, hubHealthStateOf } from '../src/desktop/renderer/HubHealthNotice.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const HUB = { target: 'xerxes@hub.example', origin: 'https://hub.example.ts.net' }
const noop = () => {}
const fakePort = (o: { hub?: { target: string | null; origin: string }; answer?: () => Promise<{ status: number; body: string }> } = {}) => {
  let clock = 1_000_000, dismissed: HubHealthDismissed = { not_configured: false, unreachable: false }
  const urls: string[] = []
  const port: HubHealthPort = {
    readHub: () => o.hub, get: async url => { urls.push(url); return o.answer ? o.answer() : { status: 200, body: '{"status":"ok","workspaces":{"total":2,"online":2,"degraded":0}}' } },
    readDismissed: () => dismissed, writeDismissed: v => { dismissed = v }, now: () => clock,
  }
  return { port, urls, advance: (ms: number) => { clock += ms }, dismissed: () => dismissed }
}
const state = (over: Partial<HubHealthState> = {}): HubHealthState => ({
  kind: 'unreachable', target: HUB.target, origin: HUB.origin, detail: 'no answer within 10 s', workspaces: null,
  checked_at: '2099-01-01T00:00:00.000Z', dismissed: { not_configured: false, unreachable: false }, ...over,
})
const view = (s: HubHealthState | undefined, hidden = false) =>
  renderToStaticMarkup(createElement(HubHealthNoticeView, { state: s, hidden, checking: false, onSettings: noop, onRecheck: noop, onLater: noop, onDismiss: noop }))

test('no saved Hub reports not_configured without any network request', async () => {
  const fake = fakePort(), s = await createHubHealth(fake.port).check()
  expect(s.kind).toBe('not_configured'); expect(fake.urls).toEqual([]); expect(hubNoticeKind(s)).toBe('not_configured')
})

test('a healthy Hub is online and probes only its public /healthz', async () => {
  const fake = fakePort({ hub: HUB }), s = await createHubHealth(fake.port).check()
  expect(s).toMatchObject({ kind: 'online', target: HUB.target, origin: HUB.origin, workspaces: { total: 2, online: 2, degraded: 0 } })
  expect(fake.urls).toEqual(['https://hub.example.ts.net/healthz']); expect(hubNoticeKind(s)).toBeNull()
})

test('a Hub that does not answer is unreachable with the reason, and concurrent checks share one request', async () => {
  const fake = fakePort({ hub: HUB, answer: () => Promise.reject(new Error('no answer within 10 s')) }), health = createHubHealth(fake.port)
  const [a, b] = await Promise.all([health.check(), health.check()])
  expect(a).toBe(b); expect(fake.urls).toHaveLength(1)
  expect(a).toMatchObject({ kind: 'unreachable', detail: 'no answer within 10 s' }); expect(hubNoticeKind(a)).toBe('unreachable')
})

test('healthz answers map to degraded, non-Hub and HTTP failures honestly', () => {
  expect(readHealthz(200, '{"status":"degraded","workspaces":{"total":9,"online":7,"degraded":2}}')).toMatchObject({ kind: 'degraded', detail: '2 of 9 workspaces offline' })
  expect(readHealthz(200, '{"status":"identity_unavailable"}')).toMatchObject({ kind: 'degraded' })
  expect(readHealthz(200, '<html>parked domain</html>')).toMatchObject({ kind: 'unreachable', detail: 'the address answered, but not as a Xerxes Hub' })
  expect(readHealthz(502, '')).toMatchObject({ kind: 'unreachable', detail: 'the Hub answered HTTP 502' })
})

test("don't remind me is per kind, persists, and remind turns it back on", async () => {
  const fake = fakePort({ hub: HUB, answer: () => Promise.reject(new Error('timeout')) }), health = createHubHealth(fake.port)
  await health.check()
  const dismissed = await health.handle('dismiss', { kind: 'unreachable' })
  expect(dismissed.ok && hubNoticeKind(dismissed.state)).toBeNull()
  expect(fake.dismissed()).toEqual({ not_configured: false, unreachable: true })
  expect(await health.handle('dismiss', { kind: 'everything' })).toMatchObject({ ok: false, code: 'invalid_request' })
  expect(await health.handle('reboot', {})).toMatchObject({ ok: false, code: 'unknown_action' })
  const reminded = await health.handle('remind', { kind: 'unreachable' })
  expect(reminded.ok && hubNoticeKind(reminded.state)).toBe('unreachable')
})

test('focus re-checks are throttled and listeners receive each new state', async () => {
  const fake = fakePort({ hub: HUB }), health = createHubHealth(fake.port), seen: string[] = []
  health.onChange(s => seen.push(s.kind))
  await health.check(); health.recheckOnFocus(); expect(fake.urls).toHaveLength(1)
  fake.advance(HUB_FOCUS_RECHECK_MS + 1); health.recheckOnFocus()
  await Promise.resolve(); await Promise.resolve()
  expect(fake.urls).toHaveLength(2); expect(seen[0]).toBe('online')
})

test('IPC registers one channel per action and turns a thrown error into a failure', async () => {
  const handlers = new Map<string, (e: unknown, ...args: unknown[]) => unknown>()
  registerHubHealthIpc({ handle: (ch, l) => { handlers.set(ch, l) } }, { ...createHubHealth(fakePort().port), handle: async () => { throw new Error('disk\nfull') } })
  expect([...handlers.keys()]).toEqual([...hubHealthChannels()])
  expect(await handlers.get('hubhealth:status')!({}, {})).toEqual({ ok: false, code: 'failed', message: 'disk full' })
})

test('the notice names an unreachable Hub with its address, reason and the actions', () => {
  expectMarkupContainsAll(view(state()), ['The Hub is not reachable.', 'https://hub.example.ts.net', 'no answer within 10 s', 'xerxes@hub.example', 'Hub settings', 'Re-check', 'Not now', 'Don&#x27;t remind me'])
})

test('the notice stays away when no Hub was ever set up, and when online, hidden or dismissed', () => {
  for (const [s, hidden] of [[state({ kind: 'not_configured', target: null, origin: null, detail: null }), false], [state({ kind: 'online', detail: null }), false], [state({ kind: 'degraded' }), false], [state(), true], [state({ dismissed: { not_configured: false, unreachable: true } }), false], [undefined, false]] as const) {
    expect(view(s, hidden)).toBe('')
  }
})

test('states that cross the bridge are validated', () => {
  expect(asHubHealthState(state())).toEqual(state())
  for (const bad of [{ ...state(), kind: 'exploded' }, { ...state(), origin: 'javascript:alert(1)' }, { ...state(), dismissed: {} }]) expect(asHubHealthState(bad)).toBeUndefined()
  expect(hubHealthStateOf({ ok: true, state: state() })).toEqual(state())
  expect(hubHealthStateOf({ ok: false, code: 'failed', message: 'x' })).toBeUndefined()
})

test('local Hub mode (target: null) checks loopback /healthz and renders notice cleanly when unreachable', async () => {
  const healthy = fakePort({ hub: { target: null, origin: 'http://127.0.0.1:8737' } }), online = await createHubHealth(healthy.port).check()
  expect(online).toMatchObject({ kind: 'online', target: null, origin: 'http://127.0.0.1:8737' })
  expect(healthy.urls).toEqual(['http://127.0.0.1:8737/healthz']); expect(asHubHealthState(online)).toEqual(online)
  const html = view(state({ target: null, origin: 'http://127.0.0.1:8737', detail: 'connect ECONNREFUSED' }))
  expectMarkupContainsAll(html, ['The Hub is not reachable.', 'http://127.0.0.1:8737'])
  expect(html).not.toContain('Hub host:')
})
