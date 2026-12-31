// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'
import { InMemoryDaemonRuntime, type DaemonSession } from '../src/daemon/runtime.js'
import { SurfaceSession } from '../src/desktop/main/surfaceSession.js'
import { DaemonTranscriptStore } from '../src/session/daemonTranscript.js'
import { withTempDir } from './support/tempWorkspace.js'

function checkpoint(session: DaemonSession, updatedAt: number, applied = false) {
  const check = { description: 'private check', command: 'bun test' }
  session.turnCount = 1
  session.metadata.title = 'Darius Immortals'
  const point = {
    route: JSON.stringify([session.cwd, session.agentId, session.model, null, 'code']),
    scenario: '', revisionNote: '', remainingMs: 100, remainingCalls: 3, repairsLeft: 1,
    run: {
      id: `run-${updatedAt}`, sessionId: session.id, revision: 2, title: 'Private job', request: 'private prompt', model: session.model,
      stage: 'handoff', status: applied ? 'applied' : 'blocked', message: 'private error', updatedAt, repairs: 1,
      brief: { outcome: 'private goal', scope: 'private scope', checks: [check] },
      workspaceId: 'private handle', reviewId: 'a'.repeat(64), destinationState: 'b'.repeat(64), diff: 'private patch'.repeat(20_000),
      review: 'private review', evidence: [{ ...check, exitCode: 0, output: 'private output' }], activity: [], conversation: [],
      ...(!applied ? {
        startedAt: 1, issues: ['check'], stats: { elapsedMs: 1000, waitMs: 0, calls: 4, inputTokens: 10, outputTokens: 9, complete: true, interventions: 2, checks: 1, workers: 2 },
        workflow: { version: 'v1', window: 'standard', model: session.model, binding: 'a'.repeat(64), fullReview: false, earlyPreflight: false, render: false, required: ['code'] },
        rounds: [{ number: 1, reviewId: 'a'.repeat(64), parts: 1, required: ['code'], checks: [{ ...check, exitCode: 0, excerpt: 'private excerpt' }],
          verdicts: [{ specialist: 'code', decision: 'changes', summary: 'private verdict', parts: 1 }], decision: 'repair', workflowVersion: 'v1', gate: 'c'.repeat(64) }],
      } : {}),
    },
  }
  session.extra.factory_v1 = point
  return point
}

test('Board and insights are reads; preference and replay pin the Desktop surface while pending', () => {
  const surface = new SurfaceSession(null)
  surface.observe('initialize', { session: { id: 'a' }, session_id: 'a', cwd: '/a', personalization_supported: true, factory_supported: true })
  expect(surface.beginFactoryMutation('board')).toBeUndefined()
  expect(surface.beginFactoryMutation('insights')).toBeUndefined()
  expect(surface.factoryStatus).toBe('idle')
  for (const action of ['preference', 'start', 'replay']) {
    const release = surface.beginFactoryMutation(action)
    expect(release).toBeFunction()
    expect(surface.factoryStatus).toBe('working')
    release?.()
    expect(surface.factoryStatus).toBe('idle')
  }
})

test('Browser board projection validates bounds, applies local copy and ignores extraneous payloads', async () => {
  const { parseFactoryBoard } = await import('../src/client/factoryBoard.js')
  const row = { id: 'run-1', sessionId: '00112233', title: 'Private job', stage: 'brief', status: 'running', revision: 1,
    updatedAt: 1, repairs: 0, passed: 0, total: 0, reviewsDone: 0, reviewsTotal: 0, message: 'private error', diff: 'private patch' }
  expect(parseFactoryBoard([row])).toMatchObject([{ title: row.title, status: 'running' }])
  expect(JSON.stringify(parseFactoryBoard([row]))).not.toContain('private')
  const stats = { elapsedMs: 1000, waitMs: 0, calls: 4, inputTokens: 10, outputTokens: 9, complete: true, interventions: 2, checks: 1, workers: 2, estimatedUsd: 0.125 }
  const queued = { ...row, status: 'queued', stage: 'build', waitingFor: 'prior', stats: { ...stats, prompt: 'private prompt' }, issues: ['runner', 'check'], workflowVersion: 'v1' }
  const jobs = parseFactoryBoard([queued])
  expect(jobs?.[0]).toMatchObject({ status: 'queued', waitingFor: 'prior', issues: queued.issues, workflowVersion: 'v1' })
  expect(jobs?.[0]?.stats).toEqual(stats)
  expect(parseFactoryBoard([{ ...queued, issues: ['private prompt'] }])).toBeUndefined()
  expect(parseFactoryBoard([{ ...queued, stats: { ...stats, estimatedUsd: -1 } }])).toBeUndefined()
  expect(parseFactoryBoard([])).toEqual([])
  for (const bad of [null, { board: [] }, [row, row], Array.from({ length: 101 }, (_, i) => ({ ...row, sessionId: `a${10000000 + i}` }))]) {
    expect(parseFactoryBoard(bad)).toBeUndefined()
  }
  for (const bad of [{ stage: 'unknown' }, { status: 'unsafe' }, { revision: 0 }, { passed: 1 }, { reviewsDone: 1 }, { repairs: -1 },
    { sessionId: '../x' }, { waitingFor: 'x\ny' }, { title: 'a\nb' }, { message: {} }, { updatedAt: NaN }, { stats: {} }, { issues: [{}] }]) {
    expect(parseFactoryBoard([{ ...row, ...bad }])).toBeUndefined()
  }
})

for (const compressSnapshots of [false, true]) test(`Private board merges durable and live checkpoints without reopening sessions (zstd: ${compressSnapshots})`, () => withTempDir(async dir => {
  const { factoryWorkspaceRows, factoryPrerequisite, projectFactoryRow } = await import('../src/daemon/factoryBoard.js')
  const options = { directory: join(dir, 'sessions'), currentProjectDirectory: dir, compressSnapshots }
  const store = new DaemonTranscriptStore(options)
  const create = (transcriptStore: DaemonTranscriptStore) => new InMemoryDaemonRuntime(undefined, { transcriptStore, currentProjectDirectory: dir, model: 'offline' })
  const runtime = create(store)
  const older = await runtime.openSession('older'), newer = await runtime.openSession('newer')
  checkpoint(older, 1, true); checkpoint(newer, 2)
  older.metadata.title = 'Manual name'
  let n = 2
  for (const metadata of [{ channel: 'chat' }, { shared: true }, { local_provider_binding: {} }, { session_kind: 'subagent' },
    { xerxes_collaboration: { version: 1, steers: [], participants: ['user:other'], shared: false } }, { xerxes_collaboration: {} },
    { project_root: join(dir, 'other') }, { acp_binding: { transport: 'stdio', agent_id: 'external' } }]) {
    const s = await runtime.openSession(`hidden-${++n}`)
    checkpoint(s, n, true); Object.assign(s.metadata, metadata)
  }
  for (const key of ['channel:private', 'hub:private', 'superagent:private', 'swarm:private']) checkpoint(await runtime.openSession(key), ++n, true)
  checkpoint(await runtime.openSession('unrelated', undefined, { cwd: join(dir, 'other') }), ++n, true)
  await runtime.flushSessions()
  const expected = [{ id: 'run-2', title: 'Private job', passed: 1, total: 1 }, { id: 'run-1', title: 'Manual name', status: 'applied' }]
  const rows = await factoryWorkspaceRows(runtime, dir)
  expect(rows).toHaveLength(2)
  expect(rows).toMatchObject(expected)
  expect(rows[0]).toMatchObject({ startedAt: 1, stats: { calls: 4 }, issues: ['check'], workflowVersion: 'v1', reviewsDone: 1, reviewsTotal: 1 })
  expect(JSON.stringify(rows)).not.toContain('private')
  expect(JSON.stringify(await runtime.listSavedSessions())).not.toContain('Private job')
  expect(JSON.stringify(await store.readHeader(newer.id))).not.toMatch(/Private job|private patch|private prompt|private handle/)
  const freshStore = new DaemonTranscriptStore(options), cold = create(freshStore)
  expect(await factoryWorkspaceRows(cold, dir)).toEqual(rows)
  let rereads = 0
  const cached = await freshStore.listFactoryRows(dir, new Set(), (...args) => { rereads++; return projectFactoryRow(...args) })
  expect(cached).toHaveLength(2)
  expect(rereads).toBe(0)
  expect(await factoryPrerequisite(cold, dir, 'run-1')).toBe('applied')
  expect(await factoryPrerequisite(cold, dir, 'run-2')).toBe('waiting')
  expect(await factoryPrerequisite(cold, dir, 'run-3')).toBe('missing')
  expect(await factoryPrerequisite(cold, dir, `run-${n}`)).toBe('missing')
  expect(cold.listSessions()).toEqual([])
  const restored = await cold.openSession('resumed', undefined, { resumeSessionId: older.id })
  restored.metadata.title = 'Unsaved rename'
  expect(await factoryWorkspaceRows(cold, dir)).toMatchObject([expected[0], { title: 'Unsaved rename' }])
  restored.metadata.shared = true
  expect(await factoryPrerequisite(cold, dir, 'run-1')).toBe('missing')
  await cold.flushSessions()
  cold.evictSession('resumed')
  expect(await factoryWorkspaceRows(cold, dir)).toEqual(rows.slice(0, 1))
  await store.remove(newer.id)
  expect(await factoryWorkspaceRows(cold, dir)).toEqual([])
}))

test('The board never credits a prior round’s reviews to a new brief or replacement patch', () => withTempDir(async dir => {
  const { factoryWorkspaceRows } = await import('../src/daemon/factoryBoard.js')
  const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: dir, model: 'offline' })
  try {
    const session = await runtime.openSession('job')
    const point = checkpoint(session, 1)
    expect(await factoryWorkspaceRows(runtime, dir)).toMatchObject([{ reviewsDone: 1, reviewsTotal: 1 }])
    for (const stage of ['brief', 'build']) {
      point.run.stage = stage
      point.run.evidence = []
      expect(await factoryWorkspaceRows(runtime, dir)).toMatchObject([{ reviewsDone: 0, reviewsTotal: 0, repairs: 1 }])
    }
  } finally { await runtime.shutdown() }
}))

test('Interrupted checkpoints project as inert on disk and after resume without rewriting the checkpoint', () => withTempDir(async dir => {
  const { factoryWorkspaceRows } = await import('../src/daemon/factoryBoard.js')
  const create = () => new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: dir, sessionDirectory: join(dir, 'sessions'), model: 'offline' })
  const runtime = create()
  for (const [i, status] of ['running', 'queued', 'applying'].entries()) {
    const session = await runtime.openSession(status)
    const point = checkpoint(session, i + 1, status === 'applying')
    point.run.status = status
    if (status !== 'applying') point.run.stage = 'build'
    if (point.run.stats) Object.assign(point.run.stats, { estimatedUsd: 2 })
  }
  const before = JSON.stringify(runtime.listSessions().map(s => s.extra.factory_v1))
  const rows = await factoryWorkspaceRows(runtime, dir)
  expect(rows).toMatchObject([{ status: 'blocked', updatedAt: 3 }, { status: 'paused', updatedAt: 2, stats: { complete: false } },
    { status: 'blocked', updatedAt: 1, stats: { complete: false } }])
  expect(rows[1]?.stats?.estimatedUsd).toBeUndefined()
  expect(JSON.stringify(runtime.listSessions().map(s => s.extra.factory_v1))).toEqual(before)
  await runtime.flushSessions()
  const cold = create()
  expect(await factoryWorkspaceRows(cold, dir)).toEqual(rows)
  expect(cold.listSessions()).toEqual([])
}))

test('Evicting a now-shared live job while a board read is in flight never revives an older private row', () => withTempDir(async dir => {
  const { factoryWorkspaceRows } = await import('../src/daemon/factoryBoard.js')
  const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: dir, sessionDirectory: join(dir, 'sessions'), model: 'offline' })
  const session = await runtime.openSession('job')
  checkpoint(session, 10, true)
  const saved = await factoryWorkspaceRows(runtime, dir)
  expect(saved).toHaveLength(1)
  session.metadata.shared = true
  runtime.listSavedFactoryRows = async () => { runtime.evictSession('job'); return saved }
  expect(await factoryWorkspaceRows(runtime, dir)).toEqual([])
}))
