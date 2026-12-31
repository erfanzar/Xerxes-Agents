// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdtemp, realpath, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { deflateSync } from 'node:zlib'
import type { FactoryRun } from '../src/client/factory.js'
import { runGit } from '../src/core/git.js'
import { nativeSubagentWorktrees } from '../src/runtime/subagentWorktrees.js'
import { runFactoryReplay, runOfflineFactoryPair } from '../src/daemon/factoryReplay.js'
import { parseFactoryComparison } from '../src/client/factoryReplay.js'

async function fixture(manifest = '{"scripts":{"check":"never execute me"}}') {
  const cwd = await realpath(await mkdtemp(join(tmpdir(), 'darius-replay-')))
  const git = async (...args: string[]) => (await runGit(args, { cwd })).stdout.trim()
  await git('init', '--object-format=sha1')
  // Seed an empty, fixed fixture history without staging or committing any files.
  const object = async (kind: string, text: string) => {
    const bytes = new TextEncoder().encode(`${kind} ${text.length}\0${text}`)
    const id = new Bun.CryptoHasher('sha1').update(bytes).digest('hex')
    await Bun.write(join(cwd, '.git/objects', id.slice(0, 2), id.slice(2)), deflateSync(bytes))
    return id
  }
  const author = 'Fixture <fixture@example.invalid> 1700000000 +0000'
  const base = await object('commit', `tree ${await object('tree', '')}\nauthor ${author}\ncommitter ${author}\n\nfixture\n`)
  await git('update-ref', 'HEAD', base)
  await Bun.write(join(cwd, 'start'), 'frozen')
  await Bun.write(join(cwd, 'package.json'), manifest)
  const workspaces = nativeSubagentWorktrees(cwd, { setupPolicy: 'disabled' })
  const tree = await workspaces.create({ taskId: 'factory:session:job', taskName: 'fixture', config: { _nativeSubagentWorktreeSource: 'working-tree' } })
  const workspaceId = basename(tree.path), { snapshotTree } = await workspaces.inspect(workspaceId)
  await Bun.write(join(tree.path, 'start'), 'final patch')
  await Bun.write(join(cwd, 'start'), 'today')
  await Bun.write(join(cwd, 'package.json'), '{"scripts":{"verify":"not frozen"}}')
  const abort = new AbortController()
  const run = {
    id: 'job', sessionId: 'session', revision: 1, request: 'original request', model: 'private', stage: 'review', status: 'blocked',
    message: 'private', activity: ['private log'], diff: 'final patch', updatedAt: Date.now(), repairs: 0, conversation: [], evidence: [],
    brief: { outcome: 'outcome', scope: 'scope', constraints: '', checks: [
      { description: 'present', command: 'bun run check' }, { description: 'absent', command: 'bun run verify' },
    ] }, cases: [{ kind: 'success', description: 'independent case' }, { kind: 'negative', description: 'invalid entry' }],
    workflow: {
      version: 'v1', window: 'standard', model: 'private', binding: 'a'.repeat(64),
      fullReview: false, earlyPreflight: false, render: false, required: ['code'],
    }, workspaceId, base, snapshotTree: snapshotTree!,
  } as const satisfies FactoryRun
  return { cwd, git, tree, workspaces, abort, options: { cwd, run, signal: abort.signal, eligible: () => true, authorizedAt: Date.now() } }
}

test('offline replay counts only detections before brief approval and round-trips a bounded receipt', async () => {
  const { cwd, options, git } = await fixture()
  try {
    const before = await git('worktree', 'list', '--porcelain')
    const result = await runFactoryReplay(options)
    await expect(runFactoryReplay(options)).rejects.toThrow('authorization')
    expect(result).toMatchObject({ version: 'v1', variable: 'runner-preflight', metric: 'unavailable-checks-before-approval',
      checkCount: 2, caseCount: 2, baseline: { status: 'complete', detected: [], tokens: null, costUsd: null },
      candidate: { status: 'complete', detected: [1], tokens: null, costUsd: null }, regressions: [] })
    expect(parseFactoryComparison(result)).toEqual(result)
    expect(parseFactoryComparison({ ...result, metric: 'unavailable-checks-before-writing' })).toBeUndefined()
    expect(parseFactoryComparison({ ...result, regressions: [1] })).toBeUndefined()
    for (const patch of [{ detected: [2] }, { detected: [0, 0] }, { tokens: 0 }, { costUsd: 0 }, { elapsedMs: -1 }, { raw: 'log' }]) {
      expect(parseFactoryComparison({ ...result, baseline: { ...result.baseline, ...patch } })).toBeUndefined()
    }
    expect(await git('worktree', 'list', '--porcelain')).toBe(before)
  } finally { await rm(cwd, { recursive: true, force: true }) }
})

test('both variants preflight before writing: an unreadable manifest prevents either measurement', async () => {
  const { cwd, options } = await fixture('{invalid JSON')
  try {
    const result = await runFactoryReplay(options)
    for (const variant of [result.baseline, result.candidate]) {
      expect(variant).toMatchObject({ status: 'incomplete', reason: 'error', detected: [] })
    }
  } finally { await rm(cwd, { recursive: true, force: true }) }
})

test('missing or changed snapshot, foreign task, stale consent, invalid inputs and lost eligibility fail closed', async () => {
  const { cwd, options, git } = await fixture()
  try {
    const { snapshotTree, ...missing } = options.run
    const before = await git('worktree', 'list', '--porcelain')
    for (const run of [missing, { ...options.run, sessionId: 'foreign' }, { ...options.run, base: snapshotTree },
      { ...options.run, snapshotTree: options.run.base }, { ...options.run, cases: [] }, { ...options.run, request: ' ' },
      { ...options.run, brief: { ...options.run.brief, checks: [{ description: 'bad', command: 'bun run check; other' }] } },
    ]) await expect(runFactoryReplay({ ...options, run, authorizedAt: Date.now() })).rejects.toThrow()
    for (const authorizedAt of [NaN, Date.now() + 60_000, Date.now() - 600_000]) {
      await expect(runFactoryReplay({ ...options, authorizedAt })).rejects.toThrow()
    }
    await expect(runFactoryReplay({ ...options, eligible: () => false })).rejects.toThrow()
    expect(await git('worktree', 'list', '--porcelain')).toBe(before)
  } finally { await rm(cwd, { recursive: true, force: true }) }
})

test('revocation and cancellation halt the pair, discard late output and clean up; errors disclose no logs', async () => {
  const { cwd, options, git, abort } = await fixture()
  try {
    const before = await git('worktree', 'list', '--porcelain')
    for (const reason of ['error', 'policy', 'cancelled']) {
      let eligible = true, calls = 0
      const result = await runOfflineFactoryPair({ ...options, authorizedAt: Date.now(), eligible: () => eligible }, async () => {
        calls++
        if (reason === 'error') throw new Error('secret log')
        if (reason === 'cancelled') abort.abort()
        eligible = false
        return [0]
      })
      expect(calls).toBe(reason === 'error' ? 2 : 1)
      expect(result.baseline).toMatchObject({ reason, detected: [] }); expect(result.candidate).toMatchObject({ reason, detected: [] })
      expect(result.regressions).toEqual([]); expect(JSON.stringify(result)).not.toContain('secret log')
      expect(parseFactoryComparison(result)).toEqual(result)
      expect(await git('worktree', 'list', '--porcelain')).toBe(before)
    }
  } finally { await rm(cwd, { recursive: true, force: true }) }
})

test('the pair shares one wall budget, even for a stalled script, and never scores a partial pair', async () => {
  const { cwd, options } = await fixture()
  try {
    let calls = 0
    const result = await runOfflineFactoryPair({ ...options, authorizedAt: Date.now() - 29_000 }, async () => {
      calls++
      return new Promise<never>(() => {})
    })
    expect(calls).toBeLessThanOrEqual(1)
    expect(result.baseline).toMatchObject({ reason: 'budget', status: 'incomplete' })
    expect(result.candidate).toMatchObject({ reason: 'budget', status: 'incomplete' })
    expect(result.regressions).toEqual([])
    expect(parseFactoryComparison(result)).toEqual(result)
  } finally { await rm(cwd, { recursive: true, force: true }) }
})

test('scripted variants receive disjoint disposable starts, not the final patch, logs or an Apply handle; report losses', async () => {
  const { cwd, options, tree, workspaces } = await fixture()
  try {
    const paths: string[] = [], inputs: string[] = [], starts: string[] = [], heads: string[] = [], snapshots: string[] = []
    const result = await runOfflineFactoryPair(options, async input => {
      const { root, variant, ...task } = input
      paths.push(root); inputs.push(JSON.stringify(task)); starts.push(await Bun.file(join(root, 'start')).text())
      heads.push((await runGit(['rev-parse', 'HEAD'], { cwd: root })).stdout.trim())
      snapshots.push((await runGit(['write-tree'], { cwd: root })).stdout.trim())
      await Bun.write(join(root, 'start'), 'discard')
      return variant === 'baseline' ? [0] : [1]
    })
    expect(result.regressions).toEqual([0]); expect(parseFactoryComparison(result)).toEqual(result)
    expect(new Set(paths).size).toBe(2); expect(starts).toEqual(['frozen', 'frozen']); expect(inputs[0]).toBe(inputs[1])
    expect(heads).toEqual([options.run.base, options.run.base]); expect(snapshots).toEqual([options.run.snapshotTree, options.run.snapshotTree])
    expect(inputs[0]).toContain('original request'); expect(inputs[0]).toContain('independent case')
    expect(inputs[0]).not.toMatch(/private|final patch|apply/)
    for (const path of paths) expect(await Bun.file(join(path, 'start')).exists()).toBe(false)
    expect((await workspaces.list()).records.map(r => r.id)).toEqual([options.run.workspaceId])
    expect(await Bun.file(join(tree.path, 'start')).text()).toBe('final patch'); expect(await Bun.file(join(cwd, 'start')).text()).toBe('today')
  } finally { await rm(cwd, { recursive: true, force: true }) }
})
