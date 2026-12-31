// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createBridge } from '../src/desktop/bridgeApi.js'
import { parseFreshDraft } from '../src/desktop/freshTask.js'
import { freshWorkspaceTarget } from '../src/desktop/main/workspaceNavigation.js'
import { draftKey, queueDraft, readDraft, readDraftImages, updateDraftImages } from '../src/desktop/renderer/drafts.js'
import { Store, type XerxesLike } from '../src/desktop/renderer/store.js'
import { DEFAULT_DESKTOP_INIT_RESULT as INIT, FakeDesktopBridge, withDesktopWindow } from './support/desktopHarness.js'

const tick = async () => { for (let i = 0; i < 32; i++) await Promise.resolve() }
const old = 'launch-assets', source = '/EasyDeL', target = '/Xerxes-Agents'
const image = { id: 'clip', name: 'clip.png', data: 'YWJj', mediaType: 'image/png' }
const template = { kind: 'template', objective: 'Work here', agentPreset: 'creator', planFirst: false, model: 'kimi-for-coding' } as const

test('fresh destinations discard parked and saved session IDs and respect local vs SSH folder ownership', async () => {
  const remote = { target: 'builder', alias: 'ci', workspacePath: source }
  const ports = {
    local: { has: (id: number) => id === -1000000, selection: () => ({ directory: target, sessionId: old }) },
    hosts: { selection: () => ({ machine: remote, sessionId: old }) },
    live: (id: number) => id === 1 ? { workspace: target, sessionId: old } : id === 2 ? { workspace: null, remote, sessionId: old } : undefined,
    pick: async () => target,
  }
  for (const id of [-1000000, 1, undefined]) {
    expect(await freshWorkspaceTarget(undefined, id, remote, ports)).toEqual({ directory: target, remote: null })
  }
  for (const id of [-1, 2]) {
    expect(await freshWorkspaceTarget(undefined, id, null, ports)).toEqual({ directory: source, remote })
  }
  expect(await freshWorkspaceTarget(target, undefined, remote, ports)).toEqual({ directory: target, remote: { ...remote, workspacePath: target } })
  expect(await freshWorkspaceTarget(undefined, undefined, remote, { ...ports, pick: async () => null })).toBeNull()
  await expect(freshWorkspaceTarget(undefined, 404, remote, ports)).rejects.toThrow('unavailable')
  await expect(freshWorkspaceTarget(target, 1, remote, ports)).rejects.toThrow('Invalid')
})

test('draft handoff accepts only editable form fields and valid image data', () => {
  expect(parseFreshDraft({ ...template, sessionId: old, submit: true })).toEqual(template)
  expect(parseFreshDraft({ kind: 'composer', text: 'idea', images: [image] })).toEqual({ kind: 'composer', text: 'idea', images: [image] })
  expect(() => parseFreshDraft({ ...template, agentPreset: '../bad' })).toThrow()
  expect(() => parseFreshDraft({ kind: 'composer', text: '', images: [{ ...image, mediaType: 'text/html' }] })).toThrow()
})

test('Jobs handoff accepts only bounded editable request text, including a blank draft', () => {
  for (const text of ['', 'Fix hover', 'x'.repeat(16_000)]) {
    expect(parseFreshDraft({ kind: 'factory', text, submit: true, images: [image], sessionId: old })).toEqual({ kind: 'factory', text })
  }
  for (const text of [null, 1, 'x'.repeat(16_001)]) expect(() => parseFreshDraft({ kind: 'factory', text })).toThrow()
})

async function inWorkspace(run: (store: Store, bridge: FakeDesktopBridge) => Promise<void>, ports: Partial<XerxesLike> = {}) {
  let n = 0
  const bridge = new FakeDesktopBridge((method, params) => {
    if (method !== 'initialize') return { ok: true, sessions: [] }
    const id = params.resume_session_id || 'blank-' + ++n
    return { ...INIT, cwd: source, session_id: id, session: { id, key: params.session_key, cwd: source } }
  })
  Object.assign(bridge, { getWorkspace: async () => source }, ports)
  const restore = withDesktopWindow(bridge)
  try {
    const store = new Store()
    store.start(bridge); await tick()
    await run(store, bridge)
  } finally { restore() }
}

test('New thread → pick a recent project forces a fresh view and ordinary navigation still resumes', async () => {
  const calls: unknown[][] = []
  await inWorkspace(async (store, bridge) => {
    store.newChat(); await tick()
    expect(store.getSnapshot().currentId).toBe('blank-2')
    store.openWorkspaceMenu('new-thread')
    await store.selectWorkspace({ cwd: target })
    expect(calls).toEqual([['open', target, undefined, { fresh: true }]])
    expect(store.getSnapshot().wsMenuOpen).toBe(false)
    store.openWorkspaceMenu()
    await store.selectWorkspace({ cwd: target })
    expect(calls[1]).toEqual(['switch', target])
    expect(bridge.calls.some(c => c.method === 'turn.submit')).toBe(false)
  }, { openWorkspaceWindow: async (...args) => { calls.push(['open', ...args]) }, useWorkspace: async (...args) => { calls.push(['switch', ...args]) } })
})

test('cross-host picker keeps the selected host, even for identical paths, and never resumes the saved task', async () => {
  const calls: unknown[][] = []
  await inWorkspace(async store => {
    for (const contextId of [17, -2, -1000000]) {
      store.openWorkspaceMenu('new-thread')
      await store.selectWorkspace({ cwd: source, contextId })
      expect(calls.pop()).toEqual(['open', undefined, undefined, { fresh: true, contextId }])
      store.toggleWorkspaceMenu()
      await store.selectWorkspace({ cwd: source, contextId })
      expect(calls.pop()).toEqual(['activate', contextId, undefined])
    }
    await store.activateContext(17, old)
    expect(calls.pop()).toEqual(['activate', 17, old])
  }, { openWorkspaceWindow: async (...args) => { calls.push(['open', ...args]) }, activateContext: async (...args) => { calls.push(['activate', ...args]) } })
})

test('folder chooser cancellation and missing host support never redirect a new task to old history', async () => {
  const calls: unknown[][] = []
  await inWorkspace(async (store, bridge) => {
    store.openWorkspaceMenu('new-thread')
    await store.selectWorkspace()
    expect(calls).toEqual([[undefined, undefined, { fresh: true }]])
    expect(store.getSnapshot().currentId).toBe('blank-1')
    expect(store.getSnapshot().workspaceBusy).toBe(false)
    delete (bridge as XerxesLike).openWorkspaceWindow
    store.newChatIn(target); await tick()
    expect(store.getSnapshot().workspaceError).toBeTruthy()
    expect(calls).toHaveLength(1)
  }, { openWorkspaceWindow: async (...args) => { calls.push(args); return null }, useWorkspace: async () => { calls.push(['unexpected']) } })
})

test('only an explicit new-thread project choice carries the draft and attachments, without submitting', async () => {
  const calls: unknown[][] = []
  const key = draftKey(source, 'blank-1')
  const draft = { kind: 'composer', text: 'Review my patch', images: [image] } as const
  try {
    await inWorkspace(async store => {
      queueDraft(key, draft.text)
      updateDraftImages(key, () => [image])
      store.openWorkspaceMenu('new-thread')
      await store.selectWorkspace({ cwd: target })
      expect(calls.pop()).toEqual([target, undefined, { fresh: true, draft }])
      store.newChatIn(target); await tick()
      expect(calls.pop()).toEqual([target, undefined, { fresh: true }])
      store.newChat(); await tick()
      expect(readDraftImages(draftKey(source, store.getSnapshot().currentId))).toEqual([])
      expect(readDraftImages(key)).toEqual([image])
    }, { openWorkspaceWindow: async (...args) => { calls.push(args) } })
    await inWorkspace(async (store, bridge) => {
      const received = draftKey('ssh:build:' + source, store.getSnapshot().currentId)
      expect(readDraft(received)).toBe(draft.text)
      expect(readDraftImages(received)).toEqual([image])
      expect(JSON.stringify(bridge.calls)).not.toContain(draft.text)
      expect(bridge.calls.some(c => c.method === 'turn.submit')).toBe(false)
      updateDraftImages(received, () => [])
      queueDraft(received, '')
    }, { getContextScope: async () => 'ssh:build', startsFresh: async () => true, freshDraft: async () => ({ ...draft, images: [image] }) })
  } finally { updateDraftImages(key, () => []); queueDraft(key, '') }
})

test('the task wizard keeps its settings on folder change and remains editable if cancelled or failed', async () => {
  const calls: unknown[][] = []
  let picked: string | null = null
  await inWorkspace(async store => {
    store.openTaskModal()
    await store.chooseTaskFolder(template)
    expect(store.getSnapshot().taskModalOpen).toBe(true)
    picked = 'fail'
    await store.chooseTaskFolder(template)
    expect(store.getSnapshot().taskModalOpen).toBe(true)
    expect(store.getSnapshot().workspaceError).toContain('Unavailable')
    picked = target
    await store.chooseTaskFolder(template)
    expect(calls.at(-1)).toEqual([undefined, undefined, { fresh: true, draft: template }])
    expect(store.getSnapshot().taskModalOpen).toBe(false)
  }, { openWorkspaceWindow: async (...args) => { calls.push(args); if (picked === 'fail') throw new Error('Unavailable'); return picked } })
  await inWorkspace(async (store, bridge) => {
    expect(store.getSnapshot()).toMatchObject({ taskModalOpen: true, taskTemplate: template })
    expect(bridge.calls.some(c => c.method === 'turn.submit')).toBe(false)
    store.closeTaskModal(); store.openTaskModal()
    expect(store.getSnapshot().taskTemplate).toBeNull()
  }, { startsFresh: async () => true, freshDraft: async () => template })
})

test('fresh launches ignore the remembered thread, explicit session navigation never adopts a draft', async () => {
  const original = Object.getOwnPropertyDescriptor(globalThis, 'localStorage')
  Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: {
    getItem: (key: string) => key === 'xerxes.desktop.session.v1:' + source ? old : null, setItem: () => {},
  } })
  try {
    await inWorkspace(async store => { expect(store.getSnapshot().currentId).toBe(old) })
    await inWorkspace(async (store, bridge) => {
      expect(store.getSnapshot().currentId).toBe('blank-1')
      expect(bridge.calls.find(c => c.method === 'initialize')?.params.resume_session_id).toBeUndefined()
    }, { startsFresh: async () => true })
    await inWorkspace(async store => {
      expect(store.getSnapshot().currentId).toBe('explicit')
      expect(store.getSnapshot().taskModalOpen).toBe(false)
    }, { getResumeSession: async () => 'explicit', freshDraft: async () => template })
  } finally {
    if (original) Object.defineProperty(globalThis, 'localStorage', original)
    else Reflect.deleteProperty(globalThis, 'localStorage')
  }
})

test('preload rejects ambiguous destinations and preserves the fresh context and draft across IPC', async () => {
  const calls: unknown[][] = []
  const api = createBridge({ invoke: async (...args) => { calls.push(args); return args[0] === 'desktop:fresh-draft' ? template : null }, on: () => () => {}, setZoomFactor: () => {} })
  await expect(api.openWorkspaceWindow(target, old, { fresh: true })).rejects.toThrow()
  await expect(api.openWorkspaceWindow(target, undefined, { fresh: true, contextId: 7 })).rejects.toThrow()
  await expect(api.openWorkspaceWindow(undefined, undefined, { fresh: true, contextId: 1.5 })).rejects.toThrow()
  await expect(api.openWorkspaceWindow(undefined, undefined, { draft: template })).rejects.toThrow()
  expect(calls).toEqual([])
  await api.openWorkspaceWindow(undefined, undefined, { fresh: true, contextId: -7, draft: template })
  expect(calls[0]).toEqual(['desktop:new-window', undefined, undefined, true, undefined, undefined, -7, template])
  expect(await api.freshDraft()).toEqual(template)
})

test('a late task setup response cannot send an objective into a different thread', async () => {
  await inWorkspace(async (store, bridge) => {
    const model = Promise.withResolvers<Record<string, unknown>>()
    let count = 0
    bridge.respondWith((method, params) => {
      if (method === 'slash') return model.promise
      if (method !== 'initialize') return { ok: true, sessions: [] }
      const id = 'task-' + ++count
      return { ...INIT, session_id: id, session: { id, key: params.session_key } }
    })
    const pending = store.startTask('Only for the first thread', true, 'default', 'm')
    await tick()
    expect(bridge.calls.some(c => c.method === 'slash')).toBe(true)
    store.newChat(); await tick()
    expect(store.getSnapshot().currentId).toBe('task-2')
    model.resolve({ ok: true, model: 'm' }); await pending
    expect(bridge.calls.some(c => c.method === 'turn.submit' || c.method === 'set_plan_mode')).toBe(false)
    expect(store.getSnapshot().model).not.toBe('m')
  })
})

test('a stale picker cannot transfer an active conversation and duplicate clicks open only one view', async () => {
  const calls: unknown[][] = []
  await inWorkspace(async (store, bridge) => {
    store.openWorkspaceMenu('new-thread')
    await Promise.all([store.selectWorkspace({ cwd: target }), store.selectWorkspace({ cwd: target })])
    expect(calls).toHaveLength(1)
    store.openWorkspaceMenu('new-thread')
    bridge.push('turn_begin', { text: 'Active conversation' })
    await store.selectWorkspace({ cwd: target })
    expect(calls).toHaveLength(1)
  }, { openWorkspaceWindow: async (...args) => { calls.push(args) } })
})
