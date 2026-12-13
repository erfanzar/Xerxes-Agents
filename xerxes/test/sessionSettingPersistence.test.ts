// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, spyOn, test } from 'bun:test'
import { join } from 'node:path'

import { InMemoryDaemonRuntime, type DaemonSession, type TurnRunner } from '../src/daemon/runtime.js'
import { DaemonTranscriptStore } from '../src/session/daemonTranscript.js'
import { withTempDir } from './support/tempWorkspace.js'

type Setting = 'model' | 'mode'
const state = (s: DaemonSession) => ({ model: s.model, modelPinned: s.modelPinned, mode: s.interactionMode, planMode: s.planMode, lastActive: s.lastActive, metadata: structuredClone(s.metadata) })

const withFixture = <T>(body: (f: {
  runtime: InMemoryDaemonRuntime; session: DaemonSession; store: DaemonTranscriptStore; changes: string[]
  select: (field: Setting, second?: boolean) => Promise<unknown>; resumed: () => Promise<ReturnType<typeof state>>
}) => Promise<T>, runner?: TurnRunner) => withTempDir(async dir => {
  const sessionDirectory = join(dir, 'sessions'), store = new DaemonTranscriptStore({ directory: sessionDirectory, currentProjectDirectory: dir }), changes: string[] = []
  const runtime = new InMemoryDaemonRuntime(runner, { model: 'initial-model', currentProjectDirectory: dir, transcriptStore: store, onSessionModeChange: (_id, mode) => void changes.push(mode) })
  const session = await runtime.openSession('task')
  session.messages.push({ role: 'user', content: 'Existing task' }, { role: 'assistant', content: 'Existing reply' })
  session.metadata.provider_profile = 'initial-profile'
  await runtime.flushSessions()
  const select = (field: Setting, second = false) => field === 'model'
    ? runtime.setSessionModel('task', second ? 'retry-model' : 'rejected-model', second ? 'retry-profile' : 'rejected-profile')
    : runtime.setSessionMode('task', second ? 'researcher' : 'plan')
  const resumed = async () => {
    const restarted = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: dir, sessionDirectory })
    try { return state(await restarted.openSession(session.id, undefined, { resume: true })) } finally { await restarted.shutdown() }
  }
  try { return await body({ runtime, session, store, changes, select, resumed }) } finally { await runtime.shutdown() }
}, 'xr-setting-persistence-')

for (const field of ['model', 'mode'] as const) {
  test(`failed ${field} save preserves the live choice, pins and deltas; retry survives restart`, () => withFixture(async f => {
    const before = state(f.session)
    const save = spyOn(f.store, 'save').mockRejectedValueOnce(new Error('private storage sentinel'))
    try { await expect(f.select(field)).rejects.toThrow('unchanged') } finally { save.mockRestore() }
    expect(state(f.session)).toEqual(before)
    expect(f.changes).toEqual([])
    await f.runtime.flushSessions()
    expect(await f.resumed()).toMatchObject({ model: before.model, mode: before.mode, planMode: before.planMode, metadata: { provider_profile: 'initial-profile' } })
    await f.select(field, true)
    expect(await f.resumed()).toMatchObject({ model: field === 'model' ? 'retry-model' : 'initial-model', mode: field === 'mode' ? 'researcher' : 'code', planMode: false, metadata: { provider_profile: field === 'model' ? 'retry-profile' : 'initial-profile' } })
    expect(f.changes).toEqual(field === 'mode' ? ['researcher'] : [])
  }))

  test(`pending failed ${field} cannot escape through another setting or a concurrent flush`, () => withFixture(async f => {
    const started = Promise.withResolvers<void>(), finish = Promise.withResolvers<void>(), before = state(f.session)
    let save: ReturnType<typeof spyOn> | undefined
    try {
      save = spyOn(f.store, 'save').mockImplementationOnce(async () => { started.resolve(); await finish.promise; throw new Error('private pending storage sentinel') })
      const first = f.select(field).catch(e => String(e))
      await started.promise
      const second = f.select(field, true), effort = f.runtime.setSessionReasoning('task', 'low'), flush = f.runtime.flushSessions()
      const pending = state(f.session)
      finish.resolve()
      const err = await first
      await Promise.all([second, effort, flush])
      expect(err).toContain('unchanged')
      expect(err).not.toContain('private pending storage sentinel')
      save.mockRestore(); save = undefined
      expect(pending).toEqual(before)
      expect(JSON.stringify(f.session.metadata.context_deltas)).not.toContain(field === 'model' ? 'rejected-model' : 'plan')
      expect(await f.resumed()).toMatchObject({ model: field === 'model' ? 'retry-model' : 'initial-model', mode: field === 'mode' ? 'researcher' : 'code', metadata: { reasoning_effort: 'low' } })
      expect(f.changes).toEqual(field === 'mode' ? ['researcher'] : [])
    } finally { finish.resolve(); save?.mockRestore() }
  }))

  test(`cancellation while ${field} storage is pending retains the working choice and transcript`, async () => {
    const running = Promise.withResolvers<void>(), saving = Promise.withResolvers<void>(), release = Promise.withResolvers<void>()
    let cancelled = false
    await withFixture(async f => {
      let save: ReturnType<typeof spyOn> | undefined
      try {
        const turn = f.runtime.submitTurn('task', 'Wait for cancellation.', () => {})
        await running.promise
        save = spyOn(f.store, 'save').mockImplementationOnce(async () => { saving.resolve(); await release.promise; throw new Error('isolated cancellation storage failure') })
        const selection = f.select(field).catch(e => String(e))
        await saving.promise
        expect(f.session.model).toBe('initial-model')
        expect(f.session.interactionMode).toBe('code')
        expect(f.runtime.cancelTurn('task')).toBe(true)
        release.resolve()
        const err = await selection
        await turn
        save.mockRestore(); save = undefined
        expect(cancelled).toBe(true)
        expect(err).toContain('unchanged')
        expect(f.session.activeTurnId).toBe('')
        expect(await f.resumed()).toMatchObject({ model: 'initial-model', mode: 'code' })
        expect(f.session.messages.some(m => m.content === 'Existing reply')).toBe(true)
        expect(f.changes).toEqual([])
      } finally { release.resolve(); save?.mockRestore(); f.runtime.cancelTurn('task') }
    }, { async *run(_s, _t, sig) { running.resolve(); await new Promise<void>(r => sig.addEventListener('abort', () => { cancelled = true; r() }, { once: true })); yield { type: 'text_part', payload: { text: 'Partial work retained.' } } } })
  })
}

test('a local provider switch publishes its routing choice only after durable storage succeeds', () => withFixture(async f => {
  f.session.metadata.local_provider_profile = 'first'
  await f.runtime.flushSessions()
  const before = state(f.session)
  const save = spyOn(f.store, 'save').mockRejectedValueOnce(new Error('private storage sentinel'))
  try { await expect(f.runtime.setSessionModel('task', 'retry-model', undefined, 'second')).rejects.toThrow('unchanged') } finally { save.mockRestore() }
  expect(state(f.session)).toEqual(before)
  expect((await f.resumed()).metadata.local_provider_profile).toBe('first')
  await f.runtime.setSessionModel('task', 'retry-model', undefined, 'second')
  expect(await f.resumed()).toMatchObject({ model: 'retry-model', metadata: { local_provider_profile: 'second', provider_profile: 'initial-profile' } })
}))
