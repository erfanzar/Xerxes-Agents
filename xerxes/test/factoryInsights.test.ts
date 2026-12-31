// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { chmod, mkdir, mkdtemp, readFile, readdir, rm, stat, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import type { FactoryBoardRow } from '../src/client/factoryBoard.js'
import { factoryMetrics, isFactoryInsights, type FactoryInsightResult } from '../src/client/factoryInsights.js'
import { factoryInsightAction, factoryPreferences } from '../src/daemon/factoryInsights.js'

const stats = { elapsedMs: 1000, waitMs: 0, calls: 4, inputTokens: 10, outputTokens: 9, complete: true, interventions: 2, checks: 1, workers: 2 }
const job = (id: string, extra: Partial<FactoryBoardRow> = {}): FactoryBoardRow => ({
  id, sessionId: `session-${id}`, title: 'Model title', message: 'Untrusted advice', revision: 2, updatedAt: 4000,
  stage: 'handoff', status: 'ready', repairs: 0, passed: 1, total: 1, reviewsDone: 1, reviewsTotal: 1, ...extra,
})
const rows = [job('a', { issues: ['runner', 'runner', 'check'] }), job('b', { issues: ['runner', 'security', 'escalated'] })]

test('latest distinct jobs; denominator is handoffs, clock stops at handoff, incomplete usage is not unpriced or free', () => {
  const sample = [job('a', { revision: 1, updatedAt: 99, repairs: 5 }),
    job('a', { status: 'applied', startedAt: 500, handoffAt: 2500, stats: { ...stats, estimatedUsd: 0.125 } }),
    job('b', { repairs: 1, stats }), job('c', { stage: 'build', status: 'running', stats: { ...stats, complete: false, estimatedUsd: 123 } }),
    job('d', { stage: 'verify', status: 'blocked', repairs: 2 })]
  expect(factoryMetrics(sample)).toMatchObject({ jobs: 4, handoffs: 2, firstPass: 1, timed: 1, meanHandoffMs: 2000,
    calls: 12, repairs: 3, interventions: 6, missingStats: 1, incompleteUsage: 1, unpriced: 1, estimatedUsd: 0.125 })
  expect(factoryMetrics([job('legacy')])).toMatchObject({ calls: null, interventions: null, estimatedUsd: null, meanHandoffMs: null })
  expect(factoryMetrics([job('free', { stats: { ...stats, estimatedUsd: 0 } })]).estimatedUsd).toBe(0)
  expect(factoryMetrics([])).toMatchObject({ jobs: 0, firstPass: 0, handoffs: 0 })
  expect(factoryMetrics(Array.from({ length: 55 }, (_, i) => job(String(i), { updatedAt: i + 1 })))).toMatchObject({ jobs: 50, oldest: 6, newest: 55 })
})

async function fixture(run: (s: { home: string; cwd: string; read: () => Promise<FactoryInsightResult>; send: (input: Record<string, unknown>, sample?: readonly FactoryBoardRow[], eligible?: () => boolean) => Promise<FactoryInsightResult> }) => Promise<void>) {
  const dir = await mkdtemp(join(tmpdir(), 'factory-insights-'))
  const home = join(dir, 'home'), cwd = join(dir, 'project')
  try {
    await mkdir(cwd); await mkdir(home, { mode: 0o700 })
    const send = (input: Record<string, unknown>, sample: readonly FactoryBoardRow[] = rows, eligible = () => true) => factoryInsightAction(cwd, sample, input, eligible, home)
    await run({ home, cwd, read: () => send({ action: 'insights' }), send })
  } finally { await rm(dir, { recursive: true, force: true }) }
}

test('only distinct recurring categories produce v1 proposals; no project writes or automatic changes', () => fixture(async ({ home, cwd, read, send }) => {
  const one = rows[0]!
  expect((await send({ action: 'insights' }, [one, one, job('other', { issues: ['incomplete'] })])).proposals).toEqual([])
  const result = await read()
  expect(isFactoryInsights(result)).toBe(true)
  expect(result.preferences).toMatchObject({ earlyPreflight: false, fullReview: false, concurrency: 2 })
  expect(result.proposals.map(p => [p.recipe, p.version, p.count])).toEqual([['earlyPreflight', 1, 2], ['fullReview', 1, 2]])
  expect(result.proposals[0]?.examples.map(e => e.id).sort()).toEqual(['a', 'b'])
  expect(JSON.stringify(result)).not.toContain('Untrusted')
  expect(await readdir(cwd)).toEqual([])
  expect(await readdir(home)).toEqual([])
  for (const bad of [{ ...result.preferences, concurrency: 3 }, { ...result.preferences, fullReview: 'yes' }]) expect(isFactoryInsights({ ...result, preferences: bad })).toBe(false)
  const p = result.proposals[0]!
  for (const bad of [{ ...p, recipe: '__proto__' }, { ...p, version: 2 }, { ...p, examples: [p.examples[0], p.examples[0]] }]) expect(isFactoryInsights({ ...result, proposals: [bad] })).toBe(false)
}))

test('private revision-checked adopt, dismiss and rollback survive restart and missing evidence; no advice on disk', () => fixture(async ({ cwd, home, read, send }) => {
  const { preferences, proposals } = await read(), runner = proposals[0]!, review = proposals[1]!
  const adopt = { action: 'preference', revision: preferences.revision, change: { kind: 'adopt', recipe: runner.recipe, proposalId: runner.id } }
  await expect(send(adopt, [rows[0]!])).rejects.toThrow(/refresh/i)
  await expect(send(adopt, [rows[0]!, { ...rows[1]!, revision: 3 }])).rejects.toThrow(/refresh/i)
  const adopted = await send(adopt)
  expect(adopted.preferences.earlyPreflight).toBe(true)
  expect(await factoryPreferences(cwd, home)).toEqual(adopted.preferences)
  await expect(send(adopt)).rejects.toThrow(/refresh/i)
  const dismissed = await send({ action: 'preference', revision: adopted.preferences.revision, change: { kind: 'dismiss', recipe: review.recipe, proposalId: review.id } })
  expect((await read()).proposals).toEqual([])
  expect(dismissed.preferences.fullReview).toBe(false)
  const rolledBack = await send({ action: 'preference', revision: dismissed.preferences.revision, change: { kind: 'rollback', recipe: runner.recipe } }, [])
  expect(rolledBack.preferences.earlyPreflight).toBe(false)
  expect((await read()).proposals.map(p => p.recipe)).toEqual(['earlyPreflight'])
  const other = join(cwd, 'other'); await mkdir(other)
  expect((await factoryPreferences(other, home)).revision).not.toBe(preferences.revision)
  const dir = join(home, 'factory-preferences'), names = await readdir(dir)
  expect(names).toHaveLength(1)
  const path = join(dir, names[0]!)
  if (process.platform !== 'win32') {
    expect((await stat(dir)).mode & 0o777).toBe(0o700)
    expect((await stat(path)).mode & 0o777).toBe(0o600)
  }
  const saved = await readFile(path, 'utf8')
  for (const raw of [cwd, 'Model title', 'Untrusted', 'session-a']) expect(saved).not.toContain(raw)
  await writeFile(path, '{broken')
  await expect(read()).rejects.toThrow()
  await expect(send(adopt)).rejects.toThrow()
  expect(await readFile(path, 'utf8')).toBe('{broken')
}))

test('dismissal sticks across checkpoint updates; a new impacted job allows a fresh proposal, not stale adoption', () => fixture(async ({ home, cwd, read, send }) => {
  const { preferences, proposals } = await read(), p = proposals[1]!
  const dismissed = await send({ action: 'preference', revision: preferences.revision, change: { kind: 'dismiss', recipe: p.recipe, proposalId: p.id } })
  const newer = [{ ...rows[1]!, revision: 4, updatedAt: 4500 }, rows[0]!]
  expect((await send({ action: 'insights' }, newer)).proposals.map(x => x.recipe)).toEqual(['earlyPreflight'])
  const more = [...newer, job('c', { issues: ['ui'] })]
  const next = (await send({ action: 'insights' }, more)).proposals[1]!
  expect(next.count).toBe(3)
  const adopt = (proposalId: string) => send({ action: 'preference', revision: dismissed.preferences.revision, change: { kind: 'adopt', recipe: p.recipe, proposalId } }, more)
  await expect(adopt(p.id)).rejects.toThrow(/refresh/i)
  expect((await adopt(next.id)).preferences.fullReview).toBe(true)
  const other = join(cwd, 'other'); await mkdir(other)
  expect((await factoryPreferences(other, home)).fullReview).toBe(false)
  expect((await factoryPreferences(cwd, home)).fullReview).toBe(true)
}))

test('reject invalid changes and lost eligibility, serialize compare-and-swap across simultaneous writers', () => fixture(async ({ read, send }) => {
  const initial = await read(), base = { action: 'preference', revision: initial.preferences.revision }
  const valid = { ...base, change: { kind: 'concurrency', value: 1 } }
  for (const change of [{ kind: 'concurrency', value: 3 }, { kind: 'concurrency', value: '1' }, { kind: 'concurrency', value: 1, policy: 'text' },
    { kind: 'adopt', recipe: 'fullReview', proposalId: initial.proposals[0]?.id }, { kind: 'rollback', recipe: 'fullReview' }, { kind: 'adopt', recipe: '__proto__' }]) {
    await expect(send({ ...base, change })).rejects.toThrow()
  }
  await expect(send({ action: 'insights' }, rows, () => false)).rejects.toThrow()
  let checks = 0
  await expect(send(valid, rows, () => ++checks === 1)).rejects.toThrow()
  expect(await read()).toEqual(initial)
  const writers = await Promise.allSettled([send(valid), send(valid)])
  expect(writers.filter(r => r.status === 'fulfilled')).toHaveLength(1)
  expect((await read()).preferences.concurrency).toBe(1)
}))

test('reject workspace-owned preference directories, symlinks, and exposed records', async () => {
  if (process.platform === 'win32') return
  await fixture(async ({ home, cwd, read }) => {
    await expect(factoryPreferences(cwd, join(cwd, '.xerxes'))).rejects.toThrow()
    await expect(factoryPreferences(join(home, 'factory-preferences'), home)).rejects.toThrow()
    await symlink(cwd, join(home, 'factory-preferences'))
    await expect(read()).rejects.toThrow()
    expect(await readdir(cwd)).toEqual([])
  })
  await fixture(async ({ home, cwd, read, send }) => {
    const { preferences } = await read()
    await send({ action: 'preference', revision: preferences.revision, change: { kind: 'concurrency', value: 1 } })
    const dir = join(home, 'factory-preferences'), path = join(dir, (await readdir(dir))[0]!)
    await chmod(path, 0o644)
    await expect(read()).rejects.toThrow()
    await rm(path); await symlink(join(cwd, 'missing'), path)
    await expect(read()).rejects.toThrow()
  })
})
