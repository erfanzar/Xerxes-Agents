// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'

import { gradePrivateTask, writeTaskFiles } from '../bench/swe/grader.js'
import { loadTaskManifest, renderTaskPrompt, type PrivateTask } from '../bench/swe/manifest.js'
import { TIER1_EASY_MANIFEST, buildTier1EasyTasks } from '../bench/swe/tier1EasyTasks.js'
import { bunCommandRunner } from '../bench/swe/types.js'

async function withTemp<T>(fn: (dir: string) => Promise<T>): Promise<T> {
  const dir = await mkdtemp(join(tmpdir(), 'bench-swe-easy-'))
  try { return await fn(dir) } finally { await rm(dir, { recursive: true, force: true }) }
}

const byPath = (files: readonly { path: string }[] | undefined) => files === undefined ? undefined : [...files].sort((a, b) => a.path.localeCompare(b.path))
const norm = (t: unknown) => {
  const p = t as PrivateTask
  return { ...p, repoFiles: byPath(p.repoFiles), canonicalTests: byPath(p.canonicalTests), hiddenTests: byPath(p.hiddenTests), ...(p.referenceFiles === undefined ? {} : { referenceFiles: byPath(p.referenceFiles) }) }
}
const env = { PATH: `${dirname(process.execPath)}:${process.env.PATH ?? '/usr/bin:/bin'}`, CI: '1', NO_COLOR: '1' }
const RUNS = 3

test('tier1-easy manifest: 6 private tasks, stored fixtures match the generator, hidden tests withheld', async () => {
  const manifest = await loadTaskManifest(TIER1_EASY_MANIFEST)
  expect(manifest.name).toBe('tier1-easy')
  expect(manifest.tasks.length).toBe(6)
  // Regenerate with `bun xerxes/bench/swe/tier1EasyTasks.ts`.
  expect(manifest.tasks.map(norm)).toEqual(buildTier1EasyTasks().map(norm))
  expect(new Set(manifest.tasks.map(t => t.difficulty)).size).toBe(6)
  for (const task of manifest.tasks) {
    if (task.kind !== 'private') throw new Error('tier1-easy tasks are private')
    const visible = new Set(task.repoFiles.map(f => f.path))
    for (const hidden of task.hiddenTests) expect(visible.has(hidden.path)).toBeFalse()
    for (const canonical of task.canonicalTests) expect(visible.has(canonical.path)).toBeTrue()
    expect(task.referenceFiles?.length ?? 0).toBeGreaterThan(0)
    expect(task.repoFiles.length).toBeGreaterThanOrEqual(2)
    expect(task.repoFiles.length).toBeLessThanOrEqual(6)
    // Hidden tests and gold code never leak into the prompt.
    const prompt = renderTaskPrompt(task)
    for (const hidden of task.hiddenTests) expect(prompt).not.toContain(hidden.path)
    expect(prompt).not.toContain('__holdout__')
  }
})

test('tier1-easy: per task, the buggy repo fails and gold resolves canonical + hidden tests, deterministically over 3 runs', async () => {
  const manifest = await loadTaskManifest(TIER1_EASY_MANIFEST)
  for (const task of manifest.tasks) {
    if (task.kind !== 'private') throw new Error('tier1-easy tasks are private')
    for (let run = 0; run < RUNS; run += 1) {
      await withTemp(async ws => {
        await writeTaskFiles(ws, task.repoFiles)
        const buggy = await gradePrivateTask({ task, workspaceDir: ws, runCommand: bunCommandRunner, env })
        expect([task.id, run, buggy.resolved]).toEqual([task.id, run, false])
        await writeTaskFiles(ws, task.referenceFiles ?? [])
        const gold = await gradePrivateTask({ task, workspaceDir: ws, runCommand: bunCommandRunner, env })
        expect([task.id, run, gold.resolved, gold.failures]).toEqual([task.id, run, true, []])
      })
    }
  }
}, 240_000)

test('tier1-easy: the hidden tests alone also fail on the buggy repo (they check the behaviour, not just the visible case)', async () => {
  const manifest = await loadTaskManifest(TIER1_EASY_MANIFEST)
  for (const task of manifest.tasks) {
    if (task.kind !== 'private') throw new Error('tier1-easy tasks are private')
    const hiddenOnly: PrivateTask = { ...task, canonicalTests: [] }
    await withTemp(async ws => {
      await writeTaskFiles(ws, task.repoFiles.filter(f => !task.canonicalTests.some(c => c.path === f.path)))
      const buggy = await gradePrivateTask({ task: hiddenOnly, workspaceDir: ws, runCommand: bunCommandRunner, env })
      expect([task.id, buggy.resolved]).toEqual([task.id, false])
      await writeTaskFiles(ws, task.referenceFiles ?? [])
      const gold = await gradePrivateTask({ task: hiddenOnly, workspaceDir: ws, runCommand: bunCommandRunner, env })
      expect([task.id, gold.resolved]).toEqual([task.id, true])
    })
  }
}, 120_000)
