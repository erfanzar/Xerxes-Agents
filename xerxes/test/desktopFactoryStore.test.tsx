// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'
import type { FactoryRun } from '../src/client/factory.js'
import { pickEvictableBackgroundViews } from '../src/desktop/main/perfHygiene.js'
import { SurfaceSession } from '../src/desktop/main/surfaceSession.js'
import { Shell, Sidebar } from '../src/desktop/renderer/App.js'
import { draftKey, readDraft, readDraftImages, updateDraftImages, writeDraft } from '../src/desktop/renderer/drafts.js'
import { factoryBriefEdit, rememberFactoryBrief } from '../src/desktop/renderer/factoryView.js'
import { factoryPeerJobs, isBlankTask, Store } from '../src/desktop/renderer/store.js'
import { DEFAULT_DESKTOP_INIT_RESULT as init, defaultDesktopResponder, FakeDesktopBridge, startDesktopStore, withDesktopWindow } from './support/desktopHarness.js'

const session = { ...init.session, key: 'factory-test' }
const supported = { ...init, session, personalization_supported: true, factory_supported: true }
const target = { session_key: session.key, session_id: session.id }
const run: FactoryRun = {
  id: 'build-1', sessionId: session.id, revision: 1, request: 'Build a game', model: init.model,
  stage: 'build', status: 'running', message: 'Building', updatedAt: 123, repairs: 0,
  activity: [], evidence: [], conversation: [],
}
const fixture = (extra: Record<string, unknown> = {}) => startDesktopStore(method =>
  method === 'initialize' ? { ...supported, ...extra } : defaultDesktopResponder(method))

function renderDesktop(store: Store, style: 'vibes' | 'neo' = 'vibes'): string {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'document')
  const documentElement = { dataset: {}, getAttribute: (name: string) => name === 'data-style' ? style : null }
  Object.defineProperty(globalThis, 'document', { configurable: true, value: { documentElement } })
  try { return renderToStaticMarkup(<Shell snap={store.getSnapshot()} />) }
  finally {
    if (previous) Object.defineProperty(globalThis, 'document', previous)
    else Reflect.deleteProperty(globalThis, 'document')
  }
}

test('Factory requires both grants and a private native main thread', async () => {
  for (const extra of [
    { personalization_supported: false }, { factory_supported: 'true' },
    { session: { ...session, metadata: { session_kind: 'subagent' } } },
    { session: { ...session, metadata: { shared: true } } },
    { saved_acp_binding: { session_id: session.id, agent_id: 'codex', name: 'Codex', provider: 'codex', transport: 'acp', cwd: init.cwd, connected: false } },
  ]) {
    const { store, bridge, dispose } = await fixture({ factory_run: run, ...extra })
    try {
      const snap = store.getSnapshot()
      expect(snap.factory).toBeNull()
      store.showFactoryBoard(snap, true)
      expect(await store.refreshFactoryBoard(store.getSnapshot())).toBe(false)
      expect(store.getSnapshot().factoryBoard).toBeFalsy()
      expect(await store.requestFactory(snap, { action: 'status' })).toBe(false)
      expect(bridge.calls.some(c => c.method === 'factory.run')).toBe(false)
    } finally { dispose() }
  }
})

test('Factory cannot draft over Plan mode and the owner can still switch back to Harness', async () => {
  const { store, bridge, dispose } = await fixture({ plan_mode: true })
  try {
    const snap = store.getSnapshot, html = () => renderToStaticMarkup(<Shell snap={snap()} />)
    expect(html()).not.toContain('factory-mode-trigger')
    store.selectFactory(snap(), true)
    expect(snap().factory?.selected).toBe(false)
    await store.setPlanMode(false)
    store.selectFactory(snap(), true)
    expect(html()).toContain('Draft build brief')
    await store.setPlanMode(true)
    expect(await store.requestFactory(snap(), { action: 'draft', text: 'Add a button' })).toBe(false)
    expect(bridge.calls.some(c => c.method === 'factory.run')).toBe(false)
    expect(html()).toContain('aria-label="Composer mode: Darius Immortals"')
    store.selectFactory(snap(), false)
    expect(snap().factory?.selected).toBe(false)
    expect(snap().planMode).toBe(true)
  } finally { dispose() }
})

test('a Darius build always runs until done, with nothing to choose and no warning', async () => {
  const { store, bridge, dispose } = await fixture()
  try {
    const snap = store.getSnapshot
    store.selectFactory(snap(), true)
    expect(renderDesktop(store)).not.toMatch(/Run until done|Provider charges|factory-draft-options/)
    bridge.resetCalls()
    bridge.respondWith(m => m === 'factory.run' ? { ok: true, run } : defaultDesktopResponder(m))
    const images = [{ id: 'i', name: 'shot', mediaType: 'image/png', data: 'YWJj' }]
    expect(await store.requestFactory(snap(), { action: 'draft', text: ' Add a button ', images })).toBe(true)
    expect(bridge.calls.filter(c => c.method === 'factory.run')).toEqual([{ method: 'factory.run', params: {
      ...target, action: 'draft', text: 'Add a button', images: [{ media_type: 'image/png', data: 'YWJj' }], window: 'open',
    } }])
  } finally { dispose() }
})

test('a new session cannot accept the delayed send of an earlier draft', async () => {
  const { store, bridge, dispose } = await fixture()
  try {
    store.selectFactory(store.getSnapshot(), true)
    const previous = store.getSnapshot()
    bridge.respondWith(m => m === 'initialize' ? { ...supported, session_id: 'other', session: { ...session, id: 'other', key: 'other-key' } } : defaultDesktopResponder(m))
    await store.openSession('other')
    expect(store.getSnapshot().currentId).toBe('other')
    store.selectFactory(store.getSnapshot(), true)
    expect(await store.requestFactory(previous, { action: 'draft', text: 'Old request' })).toBe(false)
    expect(bridge.calls.some(c => c.method === 'factory.run')).toBe(false)
  } finally { dispose() }
})

test('Harness is default; a failed brief stays selected, and retry sends only plain text and images', async () => {
  const { store, bridge, dispose } = await fixture()
  try {
    const snap = store.getSnapshot
    expect(snap().factory?.selected).toBe(false)
    store.selectFactory(snap(), true)
    store.selectFactory(snap(), false)
    expect(snap().factory?.selected).toBe(false)
    store.selectFactory(snap(), true)
    const draft = { action: 'draft' as const, text: '/goal build', images: [{ id: 'i', name: 'shot', mediaType: 'image/png', data: 'YWJj' }] }
    bridge.resetCalls()
    bridge.respondWith(() => ({ ok: false, error: 'Choose a different model' }))
    expect(await store.requestFactory(snap(), draft)).toBe(false)
    expect(snap().factory).toMatchObject({ selected: true, run: null, busy: false, error: 'Choose a different model' })
    expect(renderDesktop(store)).toContain('Choose a different model')
    expect(await store.submit(draft.text)).toBe(false)
    bridge.respondWith(m => m === 'factory.run' ? { ok: true, run } : defaultDesktopResponder(m))
    expect(await store.requestFactory(snap(), draft)).toBe(true)
    expect(snap().factory?.run).toEqual(run)
    expect(isBlankTask(snap())).toBe(false)
    expect(await store.submit('not a follow-up')).toBe(false)
    expect(await store.steer('do not steer')).toBe(false)
    expect(await store.steerNow('do not interrupt')).toBe(false)
    const call = { method: 'factory.run', params: { ...target, action: 'draft', text: draft.text, images: [{ media_type: 'image/png', data: 'YWJj' }], window: 'open' } }
    expect(bridge.calls.filter(c => !c.method.startsWith('session.'))).toEqual([call, call])
    expect(bridge.calls.some(c => c.method === 'session.goal')).toBe(false)
  } finally { dispose() }
})

test('a status read never duplicates, blocks pause, or overwrites the next revision; discuss is read-only', async () => {
  const { store, bridge, dispose } = await fixture({ factory_run: run })
  try {
    const snap = store.getSnapshot, initial = snap()
    expect(initial.factory?.run).toEqual(run)
    const pending = Promise.withResolvers<Record<string, unknown>>()
    const paused = { ...run, status: 'paused', revision: 2 }
    const conversation = [{ question: 'What changed?', answer: 'The layout.' }]
    bridge.resetCalls()
    bridge.respondWith((m, p) => m !== 'factory.run' ? defaultDesktopResponder(m) : p.action === 'status' ? pending.promise
      : { ok: true, run: p.action === 'pause' ? paused : { ...paused, revision: 3, conversation } })
    const poll = store.requestFactory(initial, { action: 'status' })
    expect(await store.requestFactory(snap(), { action: 'status' })).toBe(false)
    expect(await store.requestFactory(snap(), { action: 'discuss', text: 'Not now' })).toBe(false)
    expect(await store.requestFactory(snap(), { action: 'pause' })).toBe(true)
    pending.resolve({ ok: true, run }); expect(await poll).toBe(false)
    expect(snap().factory?.run).toEqual(paused)
    expect(await store.requestFactory(initial, { action: 'stop' })).toBe(false)
    expect(await store.requestFactory(snap(), { action: 'discuss', text: 'What changed?' })).toBe(true)
    expect(snap().factory?.run?.conversation).toEqual(conversation)
    expect(bridge.calls.filter(c => c.method === 'factory.run').map(c => c.params)).toEqual([
      { ...target, action: 'status' }, { ...target, action: 'pause', id: run.id, revision: 1 },
      { ...target, action: 'discuss', id: run.id, revision: 2, text: 'What changed?' },
    ])
  } finally { dispose() }
})

test('a queued owner keeps polling, rejects discussion and can pause or stop before a slot opens', async () => {
  for (const action of ['pause', 'stop'] as const) {
    const queued = { ...run, status: 'queued', message: 'Waiting for a slot' }
    const { store, bridge, dispose } = await fixture({ factory_run: queued })
    try {
      const snap = store.getSnapshot
      const next = { ...queued, revision: 2, status: action === 'pause' ? 'paused' : 'stopped' }
      bridge.resetCalls()
      bridge.respondWith((m, p) => m !== 'factory.run' ? defaultDesktopResponder(m) : { ok: true, run: p.action === 'status' ? queued : next })
      expect(await store.requestFactory(snap(), { action: 'status' })).toBe(true)
      expect(await store.requestFactory(snap(), { action: 'discuss', text: 'Not now' })).toBe(false)
      expect(await store.requestFactory(snap(), { action })).toBe(true)
      expect(snap().factory?.run).toEqual(next)
      expect(bridge.calls.filter(c => c.method === 'factory.run').map(c => c.params)).toEqual([
        { ...target, action: 'status' }, { ...target, action, id: run.id, revision: 1 },
      ])
    } finally { dispose() }
  }
})

test('polls preserve a rejected Pause through progress but clear it when paused, and recover from read errors', async () => {
  const { store, bridge, dispose } = await fixture({ factory_run: run })
  try {
    const send = (action: 'pause' | 'status') => store.requestFactory(store.getSnapshot(), { action })
    const error = () => store.getSnapshot().factory?.error
    bridge.respondWith(() => ({ ok: false, error: 'Pause was refused' }))
    expect(await send('pause')).toBe(false)
    for (const next of [run, { ...run, revision: 2, message: 'Writing files' }]) {
      bridge.respondWith(() => ({ ok: true, run: next }))
      expect(await send('status')).toBe(true)
      expect(error()).toBe('Pause was refused')
    }
    const paused = { ...run, revision: 3, status: 'paused' }
    bridge.respondWith(() => ({ ok: true, run: paused }))
    expect(await send('status')).toBe(true)
    expect(error()).toBe('')
    bridge.respondWith(() => ({ ok: false, error: 'Status unavailable' }))
    expect(await send('status')).toBe(false)
    expect(error()).toBe('Status unavailable')
    bridge.respondWith(() => ({ ok: true, run: paused }))
    expect(await send('status')).toBe(true)
    expect(error()).toBe('')
  } finally { dispose() }
})

test('opening another thread while Factory is active keeps the private owner attached', async () => {
  const { store, bridge, flush, dispose } = await fixture({ factory_run: run })
  try {
    const windows: unknown[][] = []
    Object.assign(bridge, { openWorkspaceWindow: async (...args: unknown[]) => { windows.push(args) } })
    bridge.resetCalls()
    await store.openSession('other')
    store.newChat(); await flush()
    expect(windows).toEqual([[init.cwd, 'other'], [init.cwd, undefined, { fresh: true }]])
    expect(bridge.calls.some(c => c.method === 'initialize')).toBe(false)
    expect(store.getSnapshot().factory?.run).toEqual(run)
    const sidebar = renderToStaticMarkup(<Sidebar snap={store.getSnapshot()} page={null} />)
    expect(sidebar).toContain('Darius Immortals')
    expect(sidebar).toContain('data-status="working"')
    expect(sidebar).not.toContain(run.request)
    Object.assign(bridge, { openWorkspaceWindow: async () => { throw new Error('Still running a turn under another connection') } })
    await store.openSession('busy')
    expect(bridge.calls).toEqual([])
    expect(store.getSnapshot().factory?.run).toEqual(run)
    expect(store.getSnapshot().workspaceError).toContain('Still running')
  } finally { dispose() }
})

test('a background Factory owner survives view eviction and reports only activity to a private sibling view', () => {
  const owner = new SurfaceSession(null), sibling = new SurfaceSession(null)
  const rows = [{ id: session.id, cwd: init.cwd, status: 'idle' }, { id: 'other', cwd: init.cwd, status: 'idle' }]
  const status = () => sibling.withLocalActivity(rows, [owner])
  const evict = () => pickEvictableBackgroundViews([{ id: 1, isBasePage: false, isActive: false, hasActiveTurn: false, isBusy: owner.factoryStatus === 'working', lastActiveAt: 0 }], 1_000_000)
  owner.observe('initialize', supported)
  const release = owner.beginFactoryMutation('draft')
  expect(evict()).toEqual([])
  release?.()
  expect(evict()).toEqual([1])
  expect(owner.beginFactoryMutation('status')).toBeUndefined()
  owner.observe('factory.run', { ok: true, run })
  expect(owner.factoryStatus).toBe('working')
  expect(evict()).toEqual([])
  expect(status()).toEqual(rows)
  sibling.observe('initialize', { ...supported, session_id: 'other', session: { ...session, id: 'other' } })
  expect(sibling.canReturnToFactory(owner, session.id, init.cwd)).toBe(true)
  expect(sibling.canReturnToFactory(owner, session.id, '/elsewhere')).toBe(false)
  expect(sibling.canReturnToFactory(owner, 'different', init.cwd)).toBe(false)
  expect(status()).toEqual([{ ...rows[0], status: 'working' }, rows[1]])
  expect(sibling.withLocalActivity([{ id: session.id, cwd: '/elsewhere', status: 'idle' }], [owner])).toEqual([{ id: session.id, cwd: '/elsewhere', status: 'idle' }])
  owner.observe('factory.run', { ok: true, run: { ...run, status: 'paused', revision: 3 } })
  owner.observe('factory.run', { ok: true, run })
  owner.observe('factory.run', { ok: true, run: { ...run, sessionId: 'other', revision: 4 } })
  expect(status()).toEqual([{ ...rows[0], status: 'waiting' }, rows[1]])
  sibling.observe('initialize', { session: { id: 'other', cwd: init.cwd } })
  expect(status()).toEqual(rows)
  expect(sibling.canReturnToFactory(owner, session.id, init.cwd)).toBe(false)
  owner.observe('factory.run', { ok: true, run: { ...run, status: 'stopped', revision: 5 } })
  expect(owner.factoryStatus).toBe('idle')
  expect(evict()).toEqual([1])
  owner.observe('initialize', { ...supported, factory_run: run })
  expect(owner.factoryStatus).toBe('working')
  owner.bind('different')
  expect(owner.factoryStatus).toBe('idle')
})

test('a private sibling sees Needs input for outstanding Factory decisions without unpinning the owner or receiving a prompt', () => {
  const owner = new SurfaceSession(null), sibling = new SurfaceSession(null)
  const row = { id: session.id, cwd: init.cwd, status: 'idle', pending_interaction_count: 0 }
  const status = (value: string) => expect(sibling.withLocalActivity([row], [owner])).toEqual([{ ...row, status: value }])
  const approval = { session_id: session.id, request_id: 'write-1', description: 'Private edit' }
  const question = { session_id: session.id, id: 'question-2', message: 'Private question' }
  sibling.observe('initialize', { ...supported, session_id: 'other', session: { ...session, id: 'other' } })
  owner.observe('initialize', supported)
  owner.observeInteraction('approval_request', approval) // ordinary Harness request
  const release = owner.beginFactoryMutation('draft')
  owner.observeInteraction('approval_request', { ...approval, session_id: 'other' })
  status('working')
  owner.observeInteraction('approval_request', approval) // before the first RPC reply
  owner.observeInteraction('approval_request', approval)
  status('waiting')
  owner.observe('factory.run', { ok: true, run })
  release?.()
  owner.observeInteraction('question_request', question)
  owner.observeInteraction('approval_response', approval)
  owner.observeInteraction('question_response', { ...question, session_id: 'other' })
  owner.observe('factory.run', { ok: true, run: { ...run, revision: 2 } })
  expect(owner.factoryStatus).toBe('working')
  expect(sibling.canReturnToFactory(owner, session.id, init.cwd)).toBe(true)
  status('waiting')
  owner.observeInteraction('question_response', question)
  status('working')
  owner.observeInteraction('approval_request', approval)
  owner.observe('factory.run', { ok: true, run: { ...run, revision: 3, status: 'paused' } })
  owner.observe('factory.run', { ok: true, run: { ...run, revision: 4 } })
  status('working')
  owner.observeInteraction('approval_request', approval)
  owner.observe('initialize', { ...supported, factory_run: run })
  status('working')
  owner.bind(null)
  status('idle')
})

test('selecting an active thread returns to its existing Factory owner before initializing a second copy', async () => {
  const { store, bridge, dispose } = await fixture()
  try {
    const calls: unknown[][] = []
    Object.assign(bridge, { openWorkspaceWindow: async (...args: unknown[]) => { calls.push(args); return init.cwd } })
    bridge.resetCalls()
    await store.openSession('building')
    expect(calls).toEqual([[init.cwd, 'building', { existingOnly: true }]])
    expect(bridge.calls.some(c => c.method === 'initialize')).toBe(false)
    expect(store.getSnapshot().currentId).toBe(session.id)
    Object.assign(bridge, { openWorkspaceWindow: async () => { throw new Error('Owner view is closing') } })
    await store.openSession('building')
    expect(store.getSnapshot().connection).toBe('online')
    expect(store.getSnapshot().workspaceError).toContain('Owner view is closing')
    expect(bridge.calls.some(c => c.method === 'initialize')).toBe(false)
  } finally { dispose() }
})

test('a single-view preload without openWorkspaceWindow can still reopen the saved Factory brief', async () => {
  const bridge = new FakeDesktopBridge((m, p) => m !== 'initialize' ? defaultDesktopResponder(m) : p.resume_session_id === session.id
    ? { ...supported, factory_run: { ...run, status: 'paused' } }
    : { ...supported, session_id: 'other', session: { ...session, key: 'other-key', id: 'other' } })
  const restore = withDesktopWindow(bridge), store = new Store()
  try {
    Object.assign(window.xerxes, { call: bridge.call.bind(bridge) })
    store.start(); await Bun.sleep(0)
    expect(store.getSnapshot().currentId).toBe('other')
    expect(store.getSnapshot().factory?.selected).toBe(false)
    await store.openSession(session.id)
    expect(store.getSnapshot().currentId).toBe(session.id)
    expect(store.getSnapshot().factory?.run?.status).toBe('paused')
    expect(store.getSnapshot().connection).toBe('online')
  } finally {
    // The real preload adapter must not poll after the temporary window is gone.
    if (store['heartbeat']) clearInterval(store['heartbeat'])
    store['unsubEvents']?.()
    restore()
  }
})

test('a planner title replaces the placeholder in the header and sidebar; an owner rename always wins', async () => {
  const { store, bridge, dispose } = await fixture({ session: { ...session, title: 'Darius Immortals' }, factory_run: run })
  const named = { ...run, revision: 2, title: 'Keyboard controls for the cart' }
  try {
    const snap = store.getSnapshot, html = () => renderDesktop(store)
    const sidebar = () => renderToStaticMarkup(<Sidebar snap={snap()} page={null} />)
    bridge.resetCalls()
    bridge.respondWith(m => m === 'factory.run' ? { ok: true, run: named } : defaultDesktopResponder(m))
    expect(await store.requestFactory(snap(), { action: 'status' })).toBe(true)
    expect(html()).toContain(`class="t3-breadcrumb__thread-text">${named.title}</span>`)
    expect(html()).toContain(`class="sess__t t3-thread__title">${named.title}</span>`)
    expect(renderDesktop(store, 'neo')).toContain(`class="sess__t t3-thread__title">${named.title}</span>`)
    expect(sidebar()).toContain(named.title)
    expect(bridge.calls.some(c => c.method === 'session.title')).toBe(false)
    bridge.push('session_title', { session_id: session.id, title: 'My own title' })
    expect(await store.requestFactory(snap(), { action: 'status' })).toBe(true)
    expect(sidebar()).toContain('My own title')
    expect(sidebar()).not.toContain(named.title)
    expect(html()).toContain('class="t3-breadcrumb__thread-text">My own title</span>')
  } finally { dispose() }
})

test('reopened private builds replace legacy timestamps, not custom names', async () => {
  for (const title of ['Factory · Dec 27 at 2:47 AM', 'Darius Immortals', 'Factory · monthly reports']) {
    const { store, dispose } = await fixture({ session: { ...session, title }, factory_run: { ...run, title: 'Improve keyboard support' } })
    try {
      const html = renderToStaticMarkup(<Sidebar snap={store.getSnapshot()} page={null} />)
      expect(html).toContain(title.includes('monthly') ? title : 'Improve keyboard support')
      expect(html).not.toContain('Dec 27 at')
    } finally { dispose() }
  }
})

test('a pending build stays named and needs input across thread switches, but a stopped build settles', async () => {
  const paused = { ...run, title: 'Keyboard Save control', status: 'paused' }
  const { store, bridge, flush, dispose } = await fixture({ factory_run: paused })
  try {
    const sidebar = () => renderToStaticMarkup(<Sidebar snap={store.getSnapshot()} page={null} />)
    const other = { ...supported, session_id: 'other', session: { ...session, key: 'other-key', id: 'other' } }
    bridge.respondWith((m, p) => m === 'initialize' ? p.resume_session_id === session.id ? { ...supported, factory_run: paused } : other
      : m === 'session.list' ? { sessions: [{ ...session, title: 'Darius Immortals', turn_count: 1, status: 'idle' }] }
      : m === 'factory.run' ? { ok: true, run: { ...paused, revision: 2, status: 'stopped' } } : defaultDesktopResponder(m))
    expect(sidebar()).toContain('Needs input')
    await store.openSession('other'); await flush()
    expect(store.getSnapshot().currentId).toBe('other')
    expect(sidebar()).toContain(paused.title)
    expect(store.getSnapshot().sessions[0]?.title).toBe('Darius Immortals')
    expect(renderDesktop(store)).toContain(`class="sess__t t3-thread__title">${paused.title}</span>`)
    expect(sidebar()).toContain('Needs input')
    await store.openSession(session.id)
    expect(await store.requestFactory(store.getSnapshot(), { action: 'stop' })).toBe(true)
    await store.openSession('other'); await flush()
    expect(sidebar()).not.toContain('Needs input')
    expect(sidebar()).toContain(paused.title)
    bridge.respondWith(m => m === 'initialize' ? { ...other, factory_supported: false }
      : m === 'session.list' ? { sessions: [{ ...session, title: 'Darius Immortals', turn_count: 1 }] } : defaultDesktopResponder(m))
    await store.retryConnection(); await flush()
    expect(sidebar()).not.toContain(paused.title)
  } finally { dispose() }
})

test('jobs that were never opened in this window still show their own names', async () => {
  const { store, bridge, flush, dispose } = await fixture()
  try {
    const job = { ...session, id: 'job', key: 'job-key', title: 'Darius Immortals', turn_count: 1 }
    bridge.respondWith(m => m === 'initialize' ? supported : m === 'session.list' ? { sessions: [job] }
      : m === 'factory.names' ? { ok: true, names: { job: 'Fix the cart', broken: 7 } } : defaultDesktopResponder(m))
    await store.retryConnection(); await flush(); await flush()
    expect(renderToStaticMarkup(<Sidebar snap={store.getSnapshot()} page={null} />)).toContain('Fix the cart')
    // Only the private map has the name. The shared row keeps the generic title.
    expect(store.getSnapshot().sessions[0]?.title).toBe('Darius Immortals')
    expect(bridge.calls.filter(c => c.method === 'factory.names')).toHaveLength(1)
    bridge.respondWith(m => m === 'initialize' ? supported : m === 'session.list' ? { sessions: [{ ...job, title: 'My name' }] } : defaultDesktopResponder(m))
    await store.retryConnection(); await flush()
    expect(renderToStaticMarkup(<Sidebar snap={store.getSnapshot()} page={null} />)).toContain('My name')
  } finally { dispose() }
})

test('opening another thread invalidates a delayed status read and its callbacks', async () => {
  const { store, bridge, dispose } = await fixture({ factory_run: { ...run, status: 'paused' } })
  try {
    const snap = store.getSnapshot, initial = snap(), pending = Promise.withResolvers<Record<string, unknown>>()
    bridge.respondWith(m => m === 'factory.run' ? pending.promise : m === 'initialize'
      ? { ...supported, session_id: 'other', session: { ...session, id: 'other', key: 'other-key' } } : defaultDesktopResponder(m))
    const action = store.requestFactory(initial, { action: 'status' })
    await store.openSession('other')
    expect(snap().currentId).toBe('other')
    pending.resolve({ ok: true, run: { ...run, status: 'stopped', revision: 2 } })
    expect(await action).toBe(false)
    expect(snap().factory).toMatchObject({ selected: false, run: null, busy: false, error: '' })
    expect(await store.requestFactory(initial, { action: 'pause' })).toBe(false)
    expect(await store.requestFactory(snap(), { action: 'status' })).toBe(false)
  } finally { dispose() }
})

test('an older runtime that refuses an open-ended build gets its longest window instead', async () => {
  const { store, bridge, dispose } = await fixture({ factory_run: { ...run, status: 'paused' } })
  try {
    let refusal = 'Choose a build duration.'
    const windows = () => bridge.calls.filter(c => c.method === 'factory.run').map(c => c.params?.window)
    bridge.respondWith((m, p) => m !== 'factory.run' ? defaultDesktopResponder(m)
      : p.window === 'open' ? { ok: false, error: refusal } : { ok: true, run: { ...run, window: 'extended', revision: run.revision + 1 } })
    bridge.resetCalls()
    expect(await store.requestFactory(store.getSnapshot(), { action: 'continue', window: 'open' })).toBe(true)
    expect(windows()).toEqual(['open', 'extended'])
    expect(store.getSnapshot().factory).toMatchObject({ busy: false, error: '', run: { window: 'extended' } })
    // Any other refusal is shown, not retried.
    refusal = 'This build changed.'; bridge.resetCalls()
    expect(await store.requestFactory(store.getSnapshot(), { action: 'continue', window: 'open' })).toBe(false)
    expect(windows()).toEqual(['open'])
    expect(store.getSnapshot().factory?.error).toContain('This build changed.')
  } finally { dispose() }
})

test('a job interrupted by closing the window resumes by itself; one the owner paused does not', async () => {
  for (const interrupted of [true, false]) {
    const { store, bridge, dispose } = await fixture({ factory_run: { ...run, status: 'paused', ...(interrupted ? { interrupted } : {}) } })
    try {
      bridge.resetCalls()
      bridge.respondWith(m => m === 'factory.run' ? { ok: true, run: { ...run, revision: run.revision + 1 } } : defaultDesktopResponder(m))
      expect(await store.resumeInterruptedFactory()).toBe(interrupted)
      expect(bridge.calls.filter(c => c.method === 'factory.run').map(c => c.params?.action)).toEqual(interrupted ? ['resume'] : [])
      expect(store.getSnapshot().factory?.run?.status).toBe(interrupted ? 'running' : 'paused')
      // The running job is not resumed twice.
      expect(await store.resumeInterruptedFactory()).toBe(false)
    } finally { dispose() }
  }
})

test('a pending mutation pins a paused build, but a reconnect still invalidates its reply', async () => {
  const { store, bridge, dispose } = await fixture({ factory_run: { ...run, status: 'paused' } })
  try {
    const snap = store.getSnapshot, initial = snap(), pending = Promise.withResolvers<Record<string, unknown>>()
    const resumed = { ...run, revision: 3, status: 'stopped' }
    bridge.resetCalls()
    bridge.respondWith(m => m === 'factory.run' ? pending.promise : m === 'initialize'
      ? { ...supported, factory_run: resumed } : defaultDesktopResponder(m))
    const action = store.requestFactory(initial, { action: 'stop' })
    await store.openSession('other')
    expect(bridge.calls.some(c => c.method === 'initialize')).toBe(false)
    expect(snap().connection).toBe('online')
    expect(snap().factory?.busy).toBe(true)
    await store.retryConnection()
    pending.resolve({ ok: true, run: { ...run, status: 'paused', revision: 2 } })
    expect(await action).toBe(false)
    expect(snap().factory?.run).toEqual(resumed)
    expect(await store.requestFactory(initial, { action: 'pause' })).toBe(false)
  } finally { dispose() }
})

test('refresh restores the same session and pending decisions without accepting late, foreign, or older runs', async () => {
  const { store, bridge, dispose } = await fixture({ factory_run: run })
  try {
    const snap = store.getSnapshot, initial = snap(), pending = Promise.withResolvers<Record<string, unknown>>()
    const restored = { ...run, revision: 3, status: 'paused' }
    bridge.respondWith(method => method === 'factory.run' ? pending.promise : method === 'initialize' ? {
      ...supported, factory_run: restored, reconnect_events: [],
      pending_interactions: [{ type: 'question_request', payload: { session_id: session.id, id: 'worker', question: 'Where?' } }],
    } : defaultDesktopResponder(method))
    const before = store.requestFactory(initial, { action: 'status' })
    await store.retryConnection()
    pending.resolve({ ok: true, run }); expect(await before).toBe(false)
    expect(snap().question?.requestId).toBe('worker')
    expect(snap().factory?.run).toEqual(restored)
    for (const invalid of [run, { ...restored, sessionId: 'other' }, { ...restored, id: 'wrong' }, {}]) {
      bridge.respondWith(() => ({ ok: true, run: invalid }))
      expect(await store.requestFactory(snap(), { action: 'status' })).toBe(false)
      expect(snap().factory?.run).toEqual(restored)
    }
    bridge.push('turn_end', { session_id: session.id })
    expect(snap().question?.requestId).toBe('worker')
    store.answerQuestion('worker', { answer: 'Here' }); await Promise.resolve()
    expect(snap().question).toBeNull()
    expect(bridge.calls.some(c => c.method === 'question_response')).toBe(true)
  } finally { dispose() }
})

test('discussion, Stop/Reopen and rejected planner retries keep proposal edits until an accepted retry', async () => {
  const proposal = { outcome: 'Fix totals', scope: 'cart.ts', constraints: '', checks: [{ description: 'Cart', command: '' }] }
  const cases = [{ kind: 'success', description: 'Sum items' }, { kind: 'negative', description: 'Reject invalid discounts' }] as const
  const ready: FactoryRun = { ...run, id: 'planner', stage: 'brief', status: 'ready', proposal, cases }
  const draft = { ...proposal, checks: [{ description: 'Cart', command: 'bun test cart.test.ts' }] }
  const { store, bridge, dispose } = await fixture({ factory_run: ready })
  try {
    rememberFactoryBrief(ready, draft)
    const discussed = { ...ready, revision: 2, conversation: [{ question: 'Which files?', answer: 'cart.ts' }] }
    const reopened = { ...discussed, revision: 4 }
    const retry = { ...run, id: ready.id, stage: 'brief', revision: 5, cases }
    const replies = [
      { ok: true, run: discussed }, { ok: true, run: { ...discussed, status: 'stopped', revision: 3 } }, { ok: true, run: reopened },
      { ok: false, error: 'Busy' }, { ok: true, run: reopened }, { ok: true, run: retry },
    ]
    bridge.respondWith(m => m === 'factory.run' ? replies.shift() ?? {} : defaultDesktopResponder(m))
    expect(await store.requestFactory(store.getSnapshot(), { action: 'discuss', text: 'Which files?' })).toBe(true)
    expect(factoryBriefEdit(ready)?.draft).toEqual(draft)
    expect(await store.requestFactory(store.getSnapshot(), { action: 'stop' })).toBe(true)
    expect(await store.requestFactory(store.getSnapshot(), { action: 'editChecks' })).toBe(true)
    expect(factoryBriefEdit(ready)?.draft).toEqual(draft)
    expect(await store.requestFactory(store.getSnapshot(), { action: 'continue' })).toBe(false)
    expect(factoryBriefEdit(ready)?.draft).toEqual(draft)
    expect(await store.requestFactory(store.getSnapshot(), { action: 'continue' })).toBe(true)
    expect(factoryBriefEdit(ready)?.draft).toEqual(draft)
    expect(await store.requestFactory(store.getSnapshot(), { action: 'continue' })).toBe(true)
    expect(factoryBriefEdit(ready)).toBeUndefined()
  } finally { rememberFactoryBrief(ready, null); dispose() }
})

test('Stop and Reopen brief keep unsent edits until the owner starts the build', async () => {
  const brief = { outcome: 'Fix totals', scope: 'cart.ts', constraints: '', checks: [{ description: 'Check the cart', command: 'bun test cart.test.ts' }] }
  const ready: FactoryRun = { ...run, id: 'stoppable', stage: 'brief', status: 'ready', brief,
    cases: [{ kind: 'success', description: 'Sum items' }, { kind: 'negative', description: 'Reject invalid discounts' }] }
  const draft = { ...brief, outcome: 'Preserve discounts', checks: [{ description: 'New case', command: 'bun test discounts.test.ts' }] }
  const { store, bridge, dispose } = await fixture({ factory_run: ready })
  try {
    rememberFactoryBrief(ready, draft)
    bridge.resetCalls()
    const replies = [{ ...ready, status: 'stopped', revision: 2 }, { ...ready, revision: 3 }, { ...ready, stage: 'build', status: 'queued', brief: draft, revision: 4 }]
    bridge.respondWith(m => m === 'factory.run' ? { ok: true, run: replies.shift() } : defaultDesktopResponder(m))
    expect(await store.requestFactory(store.getSnapshot(), { action: 'stop' })).toBe(true)
    expect(renderDesktop(store)).toContain('Reopen brief')
    expect(await store.requestFactory(store.getSnapshot(), { action: 'editChecks' })).toBe(true)
    expect(store.getSnapshot().factory?.run?.brief).toEqual(brief)
    expect(factoryBriefEdit(ready)?.draft).toEqual(draft)
    expect(renderDesktop(store)).toContain('Preserve discounts')
    expect(JSON.stringify(bridge.calls)).not.toContain('discounts.test.ts')
    expect(await store.requestFactory(store.getSnapshot(), { action: 'start', brief: draft })).toBe(true)
    expect(factoryBriefEdit(ready)).toBeUndefined()
  } finally { rememberFactoryBrief(ready, null); dispose() }
})

test('Edit checks opens the editor directly on the returned brief and never starts work', async () => {
  const brief = { outcome: 'Fix totals', scope: 'cart.ts', constraints: '', checks: [{ description: 'Check the cart', command: 'bun test cart.test.ts' }] }
  const { store, bridge, dispose } = await fixture({ factory_run: { ...run, brief, stage: 'verify', status: 'blocked' } })
  try {
    bridge.resetCalls()
    bridge.respondWith(m => m === 'factory.run' ? { ok: true, run: { ...run, brief, stage: 'brief', status: 'ready', revision: 2 } } : defaultDesktopResponder(m))
    expect(await store.requestFactory(store.getSnapshot(), { action: 'editChecks' })).toBe(true)
    expect(bridge.calls.filter(c => c.method === 'factory.run')).toEqual([{ method: 'factory.run', params: { ...target, action: 'editChecks', id: run.id, revision: run.revision } }])
    expect(renderDesktop(store)).toContain('aria-label="Check 1 command"')
  } finally { dispose() }
})

test('Edit checks opens the command that failed, not the first successful check', async () => {
  const checks = [{ description: 'Cart', command: 'bun test cart.test.ts' }, { description: 'Refunds', command: 'bun test refund.test.ts' }]
  const brief = { outcome: 'Fix totals', scope: 'cart.ts', constraints: '', checks }
  const blocked = { ...run, brief, stage: 'verify', status: 'blocked', evidence: checks.map((check, i) => ({ ...check, exitCode: i, output: 'receipt' })) }
  const { store, bridge, dispose } = await fixture({ factory_run: blocked })
  try {
    bridge.respondWith(m => m === 'factory.run' ? { ok: true, run: { ...run, brief, stage: 'brief', status: 'ready', revision: 2 } } : defaultDesktopResponder(m))
    expect(await store.requestFactory(store.getSnapshot(), { action: 'editChecks' })).toBe(true)
    const html = renderDesktop(store)
    expect(html).toContain('data-pane="checks"')
    expect(html).toContain('aria-label="Check 2 command"')
    expect(html).not.toContain('aria-label="Check 1 command"')
  } finally { dispose() }
})

test('new thread mode menu sits beside attach in both styles and disables during a draft', async () => {
  const { store, bridge, dispose } = await fixture()
  try {
    for (const selected of [false, true]) {
      store.selectFactory(store.getSnapshot(), selected)
      for (const style of ['vibes', 'neo'] as const) {
        const html = renderDesktop(store, style)
        expect(html.match(/class="factory-mode-trigger"/g)).toHaveLength(1)
        expect(html).not.toContain('factory-modes')
        expect(html).not.toContain('Review the brief before work begins')
        const toolbar = html.slice(html.indexOf('class="composer__toolbar'), html.indexOf('aria-label="Where this task runs"'))
        const attach = toolbar.indexOf(selected ? 'aria-label="Attach images"' : 'aria-label="Add context"')
        expect(attach).toBeGreaterThan(0)
        expect(toolbar.indexOf('factory-mode-trigger')).toBeGreaterThan(attach)
        expect(toolbar).toContain(`aria-label="Composer mode: ${selected ? 'Darius Immortals' : 'Harness'}"`)
        if (style === 'vibes' || selected) expect(toolbar.indexOf('factory-mode-trigger')).toBeLessThan(toolbar.indexOf('data-t3-model-trigger'))
        if (selected) expect(toolbar).toMatch(/<button[^>]+disabled=""[^>]*>Draft build brief<\/button>/)
      }
    }
    const pending = Promise.withResolvers<Record<string, unknown>>()
    bridge.respondWith(m => m === 'factory.run' ? pending.promise : defaultDesktopResponder(m))
    const request = store.requestFactory(store.getSnapshot(), { action: 'draft', text: 'Add a button' })
    const busy = renderDesktop(store)
    pending.resolve({ ok: true, run }); await request
    expect(busy).toMatch(/<button[^>]*class="factory-mode-trigger"[^>]*disabled=""/)
    expect(busy).toMatch(/<textarea[^>]+readOnly=""/i)
    expect(busy).toMatch(/<button[^>]+disabled=""[^>]*>Draft build brief<\/button>/)
  } finally { dispose() }
})

test('changing mode preserves the draft and images; worker approvals and questions do not need a parent turn', async () => {
  const { store, bridge, dispose } = await fixture()
  const key = draftKey(init.cwd, session.id)
  try {
    const snap = store.getSnapshot, html = () => renderToStaticMarkup(<Shell snap={snap()} />)
    writeDraft(key, '/goal build')
    updateDraftImages(key, () => [{ id: 'i', name: 'shot', mediaType: 'image/png', data: 'YWJj' }])
    expect(html()).toContain('aria-label="Composer mode: Harness"')
    store.selectFactory(snap(), true)
    expect(html()).toContain('placeholder="What do you want to build or fix?"')
    expect(html()).toMatch(/<button type="button" class="btn btn--solid">Draft build brief<\/button>/)
    expect(html()).toContain('/goal build')
    expect(html()).toContain('data:image/png;base64,YWJj')
    expect(html()).not.toContain('aria-label="Send message"')
    bridge.respondWith(m => m === 'factory.run' ? { ok: true, run } : defaultDesktopResponder(m))
    await store.requestFactory(snap(), { action: 'draft', text: 'Build a game' })
    bridge.push('approval_request', { session_id: session.id, id: 'approve', tool_name: 'FileEditTool', description: 'Edit isolated copy' })
    bridge.push('question_request', { session_id: session.id, id: 'clarify', question: 'Which layout?' })
    expect(snap().turnActive).toBe(false)
    expect(html()).toContain('Review request')
    expect(html()).toContain('class="approval')
    expect(html()).not.toContain('aria-label="Message"')
    store.approve('approve', 'allow_once'); await Promise.resolve()
    expect(html()).toContain('Which layout?')
  } finally { writeDraft(key, ''); updateDraftImages(key, () => []); dispose() }
})

const job = { id: 'build-2', sessionId: 'other', title: 'Fix search', revision: 4, stage: 'build', status: 'running',
  message: 'Building', updatedAt: 1000, repairs: 0, passed: 0, total: 1, reviewsDone: 0, reviewsTotal: 0 } as const
const jobs = { ok: true, board: [job], truncated: false }

test('Jobs offers peer prerequisites after Back but not the current owner, remote or failed reads', async () => {
  const { store, bridge, dispose } = await fixture({ factory_run: run })
  const snap = store.getSnapshot
  try {
    expect(factoryPeerJobs(snap())).toBeUndefined()
    store.showFactoryBoard(snap(), true)
    bridge.respondWith(() => ({ ...jobs, board: [job, { ...job, id: run.id, sessionId: run.sessionId }] }))
    expect(await store.refreshFactoryBoard(snap())).toBe(true)
    store.showFactoryBoard(snap(), false)
    expect(factoryPeerJobs(snap())).toEqual([job])
    expect(factoryPeerJobs({ ...snap(), storageScope: 'ssh:remote' })).toBeUndefined()
    store.showFactoryBoard(snap(), true)
    bridge.respondWith(() => ({ ok: false, error: 'Jobs unavailable' }))
    expect(await store.refreshFactoryBoard(snap())).toBe(false)
    store.showFactoryBoard(snap(), false)
    expect(factoryPeerJobs(snap())).toBeUndefined()
  } finally { dispose() }
})

test('an open Darius job always has a way back to Jobs, even before opening the list', async () => {
  const { store, dispose } = await fixture({ factory_run: run })
  try {
    const html = renderDesktop(store)
    expect(html).toMatch(/class="factory-jobs-trigger factory-quiet"[^>]*aria-label="Back to Jobs"[^>]*>← Jobs<\/button>/)
    expect(html.match(/aria-label="Job stages"/g)).toHaveLength(1)
    expect(html).not.toMatch(/factory-board__job|factory-sidebar|factory-logo/)
  } finally { dispose() }
})

test('Jobs is opt-in from Darius, single-flight and read-only; leaving invalidates responses without losing the composer', async () => {
  const { store, bridge, dispose } = await fixture()
  const key = draftKey(init.cwd, session.id), snap = store.getSnapshot
  try {
    writeDraft(key, 'Unsent idea')
    expect(renderDesktop(store)).not.toContain('factory-jobs-trigger')
    store.showFactoryBoard(snap(), true)
    expect(snap().factoryBoard).toBeFalsy()
    store.selectFactory(snap(), true)
    expect(renderDesktop(store)).toContain('factory-jobs-trigger')
    store.showFactoryBoard(snap(), true)
    expect(renderDesktop(store)).toContain('Loading jobs')
    const pending = Promise.withResolvers<Record<string, unknown>>()
    bridge.resetCalls(); bridge.respondWith(() => pending.promise)
    const poll = store.refreshFactoryBoard(snap())
    expect(await store.refreshFactoryBoard(snap())).toBe(false)
    expect(bridge.calls).toEqual([{ method: 'factory.run', params: { ...target, action: 'board' } }])
    store.showFactoryBoard(snap(), false)
    pending.resolve(jobs); expect(await poll).toBe(false)
    expect(snap().factoryBoard?.rows).toBeNull()
    expect(renderDesktop(store)).toContain('Unsent idea')
    store.selectFactory(snap(), false)
    expect(snap().factoryBoard).toBeFalsy()
  } finally { writeDraft(key, ''); dispose() }
})

test('Jobs rejects stale or malformed reads and foreign owners, keeps the last good rows separate from the live run', async () => {
  const { store, bridge, dispose } = await fixture({ factory_run: run })
  const snap = store.getSnapshot
  try {
    const owner = snap().factory
    expect(renderDesktop(store, 'neo')).toContain('factory-jobs-trigger')
    store.showFactoryBoard(snap(), true)
    bridge.respondWith(() => jobs)
    expect(await store.refreshFactoryBoard(snap())).toBe(true)
    const rows = snap().factoryBoard?.rows
    for (const result of [{ ...jobs, truncated: 0 }, { ...jobs, board: [{}] }, { ok: false, error: 'Jobs unavailable' },
      { ...jobs, board: [job, { ...job, sessionId: 'duplicate-owner' }] },
      ...[{ revision: 3 }, { sessionId: session.id }, { sessionId: 'foreign' }].map(change => ({ ...jobs, board: [{ ...job, ...change }] }))]) {
      bridge.respondWith(() => result)
      expect(await store.refreshFactoryBoard(snap())).toBe(false)
      expect(snap().factoryBoard?.error).toBeTruthy()
      expect(snap().factoryBoard?.rows).toBe(rows)
      expect(snap().factory).toBe(owner)
    }
    bridge.respondWith(() => jobs)
    expect(await store.refreshFactoryBoard(snap())).toBe(true)
    expect(snap().factoryBoard?.error).toBe('')
    expect(renderDesktop(store)).toContain(job.title)
  } finally { dispose() }
})

test('Jobs opens a sibling or a fresh unsent Darius draft without rebinding the owner; reconnect drops stale rows and actions', async () => {
  const { store, bridge, dispose } = await fixture({ factory_run: run })
  const snap = store.getSnapshot, calls: unknown[][] = []
  try {
    Object.assign(bridge, { openWorkspaceWindow: async (...args: unknown[]) => { calls.push(args); return init.cwd } })
    bridge.resetCalls(); bridge.respondWith(() => jobs)
    store.showFactoryBoard(snap(), true)
    await store.refreshFactoryBoard(snap())
    const old = snap(), row = old.factoryBoard!.rows![0]!
    await store.openFactoryJob(old, { ...row, sessionId: 'forged' })
    await store.openFactoryJob(old, row)
    await store.newFactoryJob(snap(), 'Fix hover')
    await store.newFactoryJob(snap())
    expect(calls).toEqual([[init.cwd, job.sessionId],
      [init.cwd, undefined, { fresh: true, draft: { kind: 'factory', text: 'Fix hover' } }],
      [init.cwd, undefined, { fresh: true, draft: { kind: 'factory', text: '' } }]])
    expect(bridge.calls.map(c => c.method)).toEqual(['factory.run'])
    expect(snap().factory?.run).toEqual(run)
    const pending = Promise.withResolvers<Record<string, unknown>>()
    bridge.respondWith(m => m === 'factory.run' ? pending.promise : m === 'initialize' ? { ...supported, cwd: '/elsewhere', factory_run: run } : defaultDesktopResponder(m))
    const poll = store.refreshFactoryBoard(old)
    await store.retryConnection()
    pending.reject(new Error('Old workspace')); expect(await poll).toBe(false)
    await store.openFactoryJob(old, row); await store.newFactoryJob(old, 'Stale draft')
    expect(calls).toHaveLength(3)
    expect(snap().factoryBoard).toBeFalsy()
    expect(renderDesktop(store)).not.toContain(job.title)
  } finally { dispose() }
})

async function receiveJob(text: string, extra: Record<string, unknown> = {}, scope = 'local', resume = '') {
  const bridge = Object.assign(new FakeDesktopBridge(m => m === 'initialize' ? { ...supported, ...extra } : defaultDesktopResponder(m)), {
    startsFresh: async () => true, freshDraft: async () => ({ kind: 'factory' as const, text }),
    getContextScope: async () => scope, getResumeSession: async () => resume || null,
  })
  const restore = withDesktopWindow(bridge), store = new Store()
  const key = draftKey((scope === 'local' ? '' : `${scope}:`) + init.cwd, session.id)
  const online: [boolean | undefined, string][] = []
  store.subscribe(() => {
    const snap = store.getSnapshot()
    if (snap.connection === 'online') online.push([snap.factory?.selected, readDraft(key)])
  })
  try {
    store.start(bridge); await Bun.sleep(0)
    expect(bridge.calls.some(c => c.method === 'factory.run' || c.method === 'turn.submit' || c.method === 'slash')).toBe(false)
    if (text) expect(JSON.stringify(bridge.calls)).not.toContain(text)
    return { snap: store.getSnapshot(), online, text: readDraft(key), images: readDraftImages(key) }
  } finally { writeDraft(key, ''); updateDraftImages(key, () => []); restore() }
}

test('Jobs selects Darius before the first online render without submitting even a slash request', async () => {
  for (const text of ['/goal Fix the hover state', '']) {
    const received = await receiveJob(text)
    expect(received.online[0]).toEqual([true, text])
    expect(received.snap.factory).toMatchObject({ selected: true, run: null, busy: false, error: '' })
    expect(received.text).toBe(text)
  }
})

test('Jobs never inserts request text into an ineligible or resumed thread or replaces an earlier draft', async () => {
  const text = 'Private build request'
  for (const extra of [
    { personalization_supported: false }, { factory_supported: false }, { plan_mode: true },
    { session: { ...session, metadata: { shared: true } } }, { session: { ...session, kind: 'subagent' } },
    { session: { ...session, active_turn_id: 'running' } },
    { session: { ...session, messages: [{ role: 'user', content: 'Existing thread' }] } },
    { acp_binding: { agent_id: 'codex', transport: 'acp', connected: true } },
    { saved_acp_binding: { session_id: session.id, agent_id: 'codex', name: 'Codex', provider: 'codex', transport: 'acp', cwd: init.cwd, connected: false } },
    { factory_run: run }, { factory_run: {} },
  ]) {
    const received = await receiveJob(text, extra)
    expect(received.text).toBe('')
    expect(received.snap.workspaceError).toContain('Darius Immortals')
    if (!('factory_run' in extra)) expect(received.snap.factory?.selected).toBeFalsy()
  }
  expect((await receiveJob(text, {}, 'local', session.id)).text).toBe('')
  const key = draftKey(init.cwd, session.id), image = { id: 'old', name: 'shot', mediaType: 'image/png', data: 'YWJj' }
  writeDraft(key, 'Earlier idea'); updateDraftImages(key, () => [image])
  const received = await receiveJob(text)
  expect(received.text).toBe('Earlier idea')
  expect(received.images).toEqual([image])
  expect(received.snap.factory?.selected).toBe(false)
})

test('Jobs handoff cannot select Darius or prefill a composer on SSH or VS Code', async () => {
  const text = 'Private build request'
  const remote = await receiveJob(text, {}, 'ssh:remote')
  expect(remote.snap.factory).toBeNull()
  expect(remote.text).toBe('')
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'document')
  Object.defineProperty(globalThis, 'document', { configurable: true, value: {
    documentElement: { dataset: { host: 'vscode' } }, addEventListener: () => {},
  } })
  try {
    const vscode = await receiveJob(text)
    expect(vscode.snap.factory).toBeNull()
    expect(vscode.text).toBe('')
  } finally {
    if (previous) Object.defineProperty(globalThis, 'document', previous)
    else Reflect.deleteProperty(globalThis, 'document')
  }
})

test('Jobs ignores stale errors when the owner advances and opens its own card without RPC or navigation', async () => {
  const { store, bridge, dispose } = await fixture({ factory_run: run })
  const snap = store.getSnapshot
  try {
    store.showFactoryBoard(snap(), true)
    const pending = Promise.withResolvers<Record<string, unknown>>()
    const newer = { ...run, revision: 4, status: 'paused' }
    bridge.respondWith((m, p) => m !== 'factory.run' ? defaultDesktopResponder(m) : p.action === 'board' ? pending.promise : { ok: true, run: newer })
    const poll = store.refreshFactoryBoard(snap())
    expect(await store.requestFactory(snap(), { action: 'status' })).toBe(true)
    pending.reject(new Error('Outdated read'))
    expect(await poll).toBe(false)
    expect(snap().factoryBoard?.error).toBe('')
    const own = { ...job, id: run.id, sessionId: run.sessionId, status: 'paused' }
    bridge.respondWith(() => ({ ...jobs, board: [own] }))
    expect(await store.refreshFactoryBoard(snap())).toBe(true)
    const loaded = snap().factoryBoard!
    expect(await store.refreshFactoryBoard(snap())).toBe(true)
    expect(snap().factoryBoard).toBe(loaded)
    bridge.resetCalls()
    await store.openFactoryJob(snap(), loaded.rows![0]!)
    expect(bridge.calls).toEqual([])
    expect(snap().factoryBoard?.open).toBe(false)
    expect(snap().factory?.run).toEqual(newer)
  } finally { dispose() }
})
