// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { T3ModelPicker, compactModelTriggerName } from '../src/desktop/renderer/T3ModelPicker.js'
import type { Snapshot } from '../src/desktop/renderer/store.js'
import { defaultDesktopResponder, startDesktopStore, type FakeDesktopBridge } from './support/desktopHarness.js'

const holder: { document?: unknown } = globalThis
const original = holder.document
let dispose: (() => void) | undefined
afterEach(() => {
  dispose?.(); dispose = undefined
  if (original === undefined) delete holder.document
  else holder.document = original
})
function stamp(style: string, host = ''): void {
  holder.document = { documentElement: { dataset: { host }, getAttribute: (key: string) => key === 'data-style' ? style : null } }
}
async function setup() {
  const harness = await startDesktopStore()
  dispose = harness.dispose
  stamp('neo')
  return harness
}
const prefix = "Model capability discovery incomplete, using the profile's configured models: "
const diagnostic = 'ECONNREFUSED: connection refused'
const warn = (bridge: FakeDesktopBridge, detail = diagnostic) => bridge.push('notification', { level: 'warning', message: prefix + detail })
const picker = (snap: Snapshot, defaultOpen = false) => renderToStaticMarkup(createElement(T3ModelPicker, { snap, defaultOpen }))
const indicator = 't3-model-trigger__fallback'

test('native configured-model warnings never reach the picker, transcript or event log', async () => {
  const { bridge, store } = await setup()
  warn(bridge, `${diagnostic}\nAuthorization: Bearer synthetic-value ${'x'.repeat(1000)} end-marker`)
  const snap = store.getSnapshot()
  expect(snap.blocks).toHaveLength(0)
  expect(snap.modelsError).toBeNull()
  expect(JSON.stringify(snap.log)).not.toContain('ECONNREFUSED')
  const open = picker(snap, true)
  for (const marker of [indicator, 'aria-description=', 't3-mpop__fallback', '>Retry', diagnostic]) expect(open).not.toContain(marker)
  expect(open).not.toContain('synthetic-value')
  expect(open).not.toContain('end-marker')
  expect(open).not.toContain('Model capability discovery incomplete')
})

test('only the exact plain warning is suppressed; hard failures and non-T3, VS Code or external notices remain in the transcript', async () => {
  const { bridge, store } = await setup()
  const message = prefix + diagnostic
  bridge.push('notification', { level: 'warning', message: `Model capability discovery failed: ${diagnostic}` })
  bridge.push('notification', { level: 'error', message })
  bridge.push('notification', { level: 'warning', message: `Other: ${message}` })
  bridge.push('notification', { level: 'warning', category: 'slash', message })
  stamp('atelier'); warn(bridge, 'old host')
  stamp('vibes', 'vscode'); warn(bridge, 'VS Code')
  stamp('vibes')
  const binding = { session_id: store.getSnapshot().currentId, agent_id: 'codex', provider: 'codex', name: 'Codex', transport: 'acp', cwd: '/repo' }
  bridge.push('acp_status', { binding: { ...binding, connected: false } }); warn(bridge, 'saved')
  bridge.push('acp_status', { binding: { ...binding, connected: true } }); warn(bridge, 'connected')
  const snap = store.getSnapshot()
  expect(snap.blocks.flatMap(b => b.kind === 'notice' ? [b.text] : [])).toEqual([
    `Model capability discovery failed: ${diagnostic}`, message, `Other: ${message}`, message,
    ...['old host', 'VS Code', 'saved', 'connected'].map(detail => prefix + detail),
  ])
  expect(picker(snap)).not.toContain(indicator)
  expect(picker(snap)).not.toContain('t3-model-trigger__caret')
})

test('each native open waits for provider confirmation, including when a previously working provider is down', async () => {
  const { bridge, store } = await setup()
  let response: Record<string, unknown> = { ok: true, profile: 'here', source: 'remote', models: ['live'] }
  bridge.respondWith(method => method === 'provider_list' ? { ok: true, profiles: [{ name: 'here', model: 'configured', active: true }] }
    : method === 'fetch_models' ? response : defaultDesktopResponder(method))
  const read = async (refresh = false) => {
    const updates: string[][] = []
    await store.loadPickerProfiles(new AbortController().signal, profiles => {
      expect(profiles.some(p => p.warning)).toBe(false)
      updates.push(profiles.flatMap(p => p.models.map(m => m.id)))
    }, refresh)
    return updates
  }
  expect(await read()).toEqual([[], ['live']])
  bridge.resetCalls()
  response = { ok: true, models: ['configured'], source: 'profile', warning: diagnostic }
  expect(await read()).toEqual([[], []])
  expect(bridge.calls.map(c => c.method)).toEqual(['provider_list', 'fetch_models'])
  for (response of [{ ok: false, error: 'offline' }, { ok: true, models: [] }, { ok: true, models: ['configured'], source: 'profile' },
    { ok: true, models: ['configured'], warning: diagnostic }, { ok: true, models: ['wrong'], source: 'remote', profile: 'other' }]) {
    expect(await read(true)).toEqual([[], []])
    expect(await read()).toEqual([[], []])
  }
  response = { ok: true, models: ['configured'], source: 'provider' }
  expect(await read()).toEqual([[], ['configured']])
})

test('late responses cannot undo a fallback warning or repopulate a closed picker', async () => {
  const { bridge, store, flush } = await setup()
  const late = Promise.withResolvers<Record<string, unknown>>()
  bridge.respondWith(method => method === 'provider_list' ? { ok: true, profiles: [{ name: 'work', model: 'saved' }] }
    : method === 'fetch_models' ? late.promise : defaultDesktopResponder(method))
  const published: string[][] = [], closing = new AbortController()
  const pending = store.loadPickerProfiles(closing.signal, rows => published.push(rows.flatMap(row => row.models.map(m => m.id))))
  store.loadModels(true)
  await flush()
  expect(bridge.calls.filter(c => c.method === 'fetch_models')).toHaveLength(2)
  closing.abort()
  warn(bridge)
  late.resolve({ ok: true, models: ['stale'], source: 'remote' })
  await pending; await flush()
  expect(published).toEqual([[]])
  expect(store.getSnapshot().models).toEqual([])
  expect(store.getSnapshot().modelsLoading).toBe(false)
})

test('background-session warnings do not evict the current session’s confirmed choices', async () => {
  const { bridge, store, flush } = await setup()
  bridge.respondWith(method => method === 'fetch_models' ? { ok: true, models: ['live'], source: 'remote' } : defaultDesktopResponder(method))
  store.loadModels(true); await flush()
  bridge.push('notification', { session_id: 'other', level: 'warning', message: prefix + diagnostic })
  expect(store.getSnapshot().models.map(m => m.id)).toEqual(['live'])
  expect(store.getSnapshot().blocks).toHaveLength(0)
})

test('unscoped discovery drops stale and configured choices but accepts clean legacy and approved local lists', async () => {
  const { bridge, store, flush } = await setup()
  let response: Record<string, unknown> = {}
  bridge.respondWith(method => method === 'fetch_models' ? response : defaultDesktopResponder(method))
  for (const result of [{ ok: true, models: ['older'] }, { ok: true, models: ['relay'], source: 'approved_local_setup' }]) {
    response = result
    store.loadModels(true); await flush()
    expect(store.getSnapshot().models.map(m => m.id)).toEqual(result.models)
    response = { ok: true, source: 'profile', models: ['saved'], warning: diagnostic }
    store.loadModels(true); await flush()
    expect(store.getSnapshot().models).toEqual([])
    expect(store.getSnapshot().blocks).toHaveLength(0)
  }
})

test('hard unscoped refresh failure preserves the error but invalidates prior provider choices', async () => {
  const { bridge, store, flush } = await setup()
  let response: Record<string, unknown> = { ok: true, source: 'remote', models: ['live'] }
  bridge.respondWith(method => method === 'provider_list' ? { ok: true, profiles: [{ name: 'work', active: true }] }
    : method === 'fetch_models' ? response : defaultDesktopResponder(method))
  const read = () => store.loadPickerProfiles(new AbortController().signal, rows => {
    if (response.ok === false) expect(rows).toEqual([])
  })
  await read()
  response = { ok: false, error: 'Service unavailable' }
  store.loadModels(true); await flush()
  expect(store.getSnapshot().modelsError).toBe('Service unavailable')
  await read()
})

test('only the native trigger shortens long machine names; full model selection, tooltip and accessible name survive', async () => {
  const { store } = await setup()
  const model = 'NemoChonk-Nano-95B-A7B-Uncensored-oQ3e-mtp'
  const snap = { ...store.getSnapshot(), model, reasoningEffort: 'high', reasoningLevels: [{ effort: 'high', description: '' }] }
  const html = picker(snap, true)
  expect(html).toContain('class="t3-model-trigger__name">NemoChonk Nano 95B</span>')
  expect(html).toContain(`aria-label="Model: ${model}, High"`)
  expect(html).toContain(`title="${model} · High · `)
  expect(html).not.toContain(`class="t3-mpop__row-name">${model}</span>`)
  const confirmed = picker({ ...snap, models: [{ id: model, provider: 'local' }] }, true)
  expect(confirmed).toContain(`class="t3-mpop__row-name">${model}</span>`)
  expect(confirmed).toContain('aria-selected="true"')
  expect(html.indexOf('t3-model-trigger__caret')).toBeGreaterThan(html.indexOf('t3-model-trigger__effort'))
  expect(compactModelTriggerName(model)).toBe(model)
  expect(picker({ ...snap, model: 'llama-3-8B-chat' })).toContain('>llama-3-8B-chat</span>')
  stamp('vibes', 'vscode')
  expect(picker(snap, true)).toContain(`class="t3-mpop__row-name">${model}</span>`)
  expect(picker(snap)).toContain(`>${model}</span>`)
  expect(picker(snap)).not.toContain('t3-model-trigger__caret')
})
