// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { T3ModelPicker } from '../src/desktop/renderer/T3ModelPicker.js'
import { Store, type Snapshot } from '../src/desktop/renderer/store.js'
import { DEFAULT_DESKTOP_INIT_RESULT as init, defaultDesktopResponder, startDesktopStore } from './support/desktopHarness.js'

const picker = (snap: Snapshot) => renderToStaticMarkup(createElement(T3ModelPicker, { defaultOpen: true, snap }))
const native = { ...init, harness_mode: 'full', permission_mode: 'accept-all' }
const respond = (method: string) => method === 'initialize' ? native : defaultDesktopResponder(method)

test('native footer keeps Full access independent and offers both modes after Import chat', () => {
  const snap: Snapshot = { ...new Store().getSnapshot(), currentId: init.session_id, connection: 'online', harnessMode: 'lean', permissionMode: 'accept-all' }
  const html = picker(snap)
  expect(html).toMatch(/Full access<\/span>.*Import chat<\/span>.*Harness mode: Lean/)
  expect(html).toContain('aria-label="Harness mode"')
  expect(html).toContain('title="Compact instructions and tool descriptions"')
  expect(html).toContain('title="Complete instructions and full tool descriptions"')
  expect(html).toMatch(/role="radio" aria-checked="true"[^>]*>Lean<\/button>/)
  expect(html).toMatch(/role="radio" aria-checked="false"[^>]*>Full<\/button>/)
  expect(picker({ ...snap, harnessMode: 'full' })).toContain('Harness mode: Full')
  expect(picker({ ...snap, harnessMode: null })).not.toContain('Harness mode:')
})

test('effective choice before first submit is pinnable even when unchanged; status tracks only this chat', async () => {
  const { bridge, store, dispose } = await startDesktopStore(respond)
  try {
    const { sessionKey, permissionMode } = store.getSnapshot()
    expect(store.getSnapshot().harnessMode).toBe('full')
    bridge.respondWith((method, params) => method === 'set_harness_mode' ? { ok: true, harness_mode: params.harness_mode } : respond(method))
    await store.setHarnessMode('full')
    expect(bridge.calls).toContainEqual({ method: 'set_harness_mode', params: { session_key: sessionKey, harness_mode: 'full' } })
    await store.setHarnessMode('lean')
    expect(store.getSnapshot()).toMatchObject({ harnessMode: 'lean', permissionMode, harnessModePending: false })
    bridge.push('status_update', { session_id: 'another', harness_mode: 'full' })
    bridge.push('status_update', { turn_count: 2 })
    expect(store.getSnapshot().harnessMode).toBe('lean')
    bridge.push('status_update', { session_id: init.session_id, harness_mode: 'full' })
    expect(store.getSnapshot().harnessMode).toBe('full')
  } finally { dispose() }
})

test('pending change is single-flight, rejection keeps effective value and is visible in picker', async () => {
  const { bridge, store, dispose } = await startDesktopStore(respond)
  try {
    const request = Promise.withResolvers<Record<string, unknown>>()
    bridge.respondWith(method => method === 'set_harness_mode' ? request.promise : respond(method))
    const saving = store.setHarnessMode('lean')
    await store.setHarnessMode('full')
    expect(bridge.calls.filter(c => c.method === 'set_harness_mode')).toHaveLength(1)
    expect(store.getSnapshot()).toMatchObject({ harnessMode: 'full', harnessModePending: true })
    expect(picker(store.getSnapshot())).toContain('aria-disabled="true"')
    request.resolve({ ok: false, error: 'Could not save this mode' }); await saving
    expect(store.getSnapshot()).toMatchObject({ harnessMode: 'full', harnessModePending: false })
    expect(picker(store.getSnapshot())).toContain('Could not save this mode')
  } finally { dispose() }
})

test('resumed snapshot wins over stale reply; fresh unsupported daemon does not inherit or guess mode', async () => {
  const { bridge, store, flush, dispose } = await startDesktopStore(respond)
  try {
    const request = Promise.withResolvers<Record<string, unknown>>()
    bridge.respondWith((method, p) => {
      if (method === 'set_harness_mode') return request.promise
      if (method === 'initialize' && p.resume_session_id) return { ...init, session_id: 'other', session: { ...init.session, id: 'other', harness_mode: 'full' } }
      return defaultDesktopResponder(method)
    })
    const saving = store.setHarnessMode('lean')
    await store.openSession('other')
    request.resolve({ ok: true, harness_mode: 'lean' }); await saving
    expect(store.getSnapshot()).toMatchObject({ currentId: 'other', harnessMode: 'full', harnessModePending: false })
    store.newChat(); await flush()
    expect(store.getSnapshot().harnessMode).toBeNull()
    await store.setHarnessMode('full')
    expect(bridge.calls.filter(c => c.method === 'set_harness_mode')).toHaveLength(1)
  } finally { dispose() }
})

for (const field of ['acp_binding', 'saved_acp_binding']) test(`no harness control or writes for ${field}`, async () => {
  const binding = { session_id: init.session_id, agent_id: 'codex', name: 'Codex', provider: 'codex', transport: 'acp', cwd: '/repo', connected: true }
  const { bridge, store, dispose } = await startDesktopStore(m => {
    if (m === 'initialize') return { ...native, [field]: binding }
    if (m === 'acp.agents' && field === 'acp_binding') return { ok: true, active: binding }
    return respond(m)
  })
  try {
    expect(store.getSnapshot().acpBinding ?? store.getSnapshot().savedAcpBinding).toBeTruthy()
    expect(picker(store.getSnapshot())).not.toContain('Harness mode:')
    await store.setHarnessMode('lean')
    expect(bridge.calls.some(c => c.method === 'set_harness_mode')).toBe(false)
  } finally { dispose() }
})
