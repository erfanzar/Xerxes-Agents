// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { existsSync } from 'node:fs'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { createNativeSweTasks, formatSweReport, runSweBenchmark, runSweCli, writeSweWorkspaceFiles } from '../playground/index.js'
import { BUNDLED_SKILLS_SOURCE_DIRECTORY } from '../scripts/copyBundledSkills.js'
import { ValidationError } from '../src/core/errors.js'
import { lintHarness, type HarnessSkillDocument } from '../src/extensions/harnessLint.js'
import { parseSkillMarkdown, SkillRegistry } from '../src/extensions/skills.js'
import { createDefaultSwarmWorkspacePort, SwarmManager, type SwarmWorkerWakeReason } from '../src/swarm/index.js'
import { runTestGit, withTempDir, withTempGitRepo } from './support/tempWorkspace.js'

const BUGGY_FILES = {
  'src/rateLimiter.ts': 'export function remainingQuota(limit: number, used: number): number {\n  // Bug: allows negative remaining quota instead of clamping at 0\n  return limit - used\n}\n',
  'src/display.ts': "import { remainingQuota } from './rateLimiter.js'\n\nexport function formatQuotaBanner(limit: number, used: number): string {\n  return `Remaining: ${remainingQuota(limit, used)}/${limit}`\n}\n",
}
const withSwarmFixture = (fn: (ctx: { root: string; workspace: string; storage: string; allocations: string; initialHead: string }) => Promise<void>) =>
  withTempDir(async root => withTempGitRepo(async ({ dir: workspace }) => {
    const storage = join(root, 'storage')
    const allocations = join(root, 'allocations')
    await Promise.all([mkdir(storage, { recursive: true }), mkdir(allocations, { recursive: true })])
    const initialHead = await runTestGit(workspace, ['rev-parse', 'HEAD'])
    await fn({ root, workspace, storage, allocations, initialHead })
  }, { files: BUGGY_FILES, commitMessage: 'chore: initial buggy rate limiter' }))

describe('Multi-Worktree Patch Tournament — Swarm Workspaces & Manager', () => {
  test('compares 2 share worktree candidates, selects minimal clean verified patch, and lands it into main repo before kill without committing', () => withSwarmFixture(async ({ root, workspace, storage, allocations, initialHead }) => {
    const swarm = await SwarmManager.open({ sessionId: 'sess-patch-tournament', workspaceDir: workspace, storageDir: storage, workspacePort: createDefaultSwarmWorkspacePort({ rootDir: allocations }) })
    try {
      const added = await swarm.add({ caller: 'coordinator', name: 'solver', n: 2, workspace: 'share', brief: 'Fix negative remainingQuota bug cleanly.' })
      const [s1, s2] = [added.added[0]!.workspace_path!, added.added[1]!.workspace_path!]
      expect(s1).not.toBe(workspace)
      expect(s2).not.toBe(workspace)
      expect(s1).not.toBe(s2)

      await Promise.all([
        writeFile(join(s1, 'src/clampHelper.ts'), 'export function clampNonNegative(value: number): number {\n  if (value < 0) {\n    return 0\n  }\n  return value\n}\n', 'utf8'),
        writeFile(join(s1, 'src/rateLimiter.ts'), "import { clampNonNegative } from './clampHelper.js'\n\nexport function remainingQuota(limit: number, used: number): number {\n  const raw = limit - used\n  return clampNonNegative(raw)\n}\n", 'utf8'),
        writeFile(join(s1, 'src/display.ts'), "import { remainingQuota } from './rateLimiter.js'\n\nexport function formatQuotaBanner(limit: number, used: number): string {\n  const safeRemaining = Math.max(0, remainingQuota(limit, used))\n  return `Remaining: ${safeRemaining}/${limit}`\n}\n", 'utf8'),
        writeFile(join(s2, 'src/rateLimiter.ts'), 'export function remainingQuota(limit: number, used: number): number {\n  return Math.max(0, limit - used)\n}\n', 'utf8'),
      ])
      const [p1, p2] = await Promise.all([swarm.inspectMemberPatch('solver-1'), swarm.inspectMemberPatch('solver-2')])
      expect(p1).toMatchObject({ changedFiles: ['src/clampHelper.ts', 'src/display.ts', 'src/rateLimiter.ts'], cleanWorkingTree: false, hasConflictMarkers: false, applicable: true })
      expect(p2).toMatchObject({ changedFiles: ['src/rateLimiter.ts'], cleanWorkingTree: false, hasConflictMarkers: false, applicable: true })
      expect(p2.insertions + p2.deletions).toBeLessThan(p1.insertions + p1.deletions)

      const cmp = await swarm.compareCandidatePatches(['solver-1', 'solver-2'], { verified: { 'solver-1': true, 'solver-2': true } })
      expect(cmp.winner?.memberName).toBe('solver-2')
      expect(cmp.candidates.map(c => c.memberName)).toEqual(['solver-2', 'solver-1'])
      expect(cmp.candidates.map(c => c.rank)).toEqual([1, 2])
      expect((await swarm.compareCandidatePatches(['solver-1', 'solver-2'], { verified: { 'solver-1': true, 'solver-2': false } })).winner?.memberName).toBe('solver-1')

      const exportedPath = join(root, 'winner.patch')
      expect((await swarm.exportMemberPatch(cmp.winner!.memberName, { outputPath: exportedPath })).outputPath).toBe(exportedPath)
      expect(await readFile(exportedPath, 'utf8')).toContain('Math.max(0, limit - used)')

      const applied = await swarm.applyWinnerPatchToWorkspace(cmp.winner!.memberName, workspace)
      expect(applied).toMatchObject({ status: 'applied', memberName: 'solver-2', changedFiles: ['src/rateLimiter.ts'] })
      expect(await readFile(join(workspace, 'src/rateLimiter.ts'), 'utf8')).toContain('Math.max(0, limit - used)')
      expect(existsSync(join(workspace, 'src/clampHelper.ts'))).toBe(false)
      expect(await runTestGit(workspace, ['rev-parse', 'HEAD'])).toBe(initialHead)

      expect((await swarm.kill({ caller: 'coordinator', name: 'solver' })).killed).toEqual(['solver-1', 'solver-2'])
      expect(existsSync(s1)).toBe(false)
      expect(existsSync(s2)).toBe(false)
      expect(await readFile(join(workspace, 'src/rateLimiter.ts'), 'utf8')).toContain('Math.max(0, limit - used)')
    } finally { await swarm.dispose() }
  }))

  test('detects committed changes in branch clones, disqualifies conflict markers, enforces workspace mode guards, and supports quiet schedule wakeMember', () => withSwarmFixture(async ({ workspace, storage, allocations }) => {
    const woken: Array<{ readonly name: string; readonly reason: SwarmWorkerWakeReason; readonly prompt: string }> = []
    const swarm = await SwarmManager.open({
      sessionId: 'sess-branch-and-wake', workspaceDir: workspace, storageDir: storage,
      workspacePort: createDefaultSwarmWorkspacePort({ rootDir: allocations }),
      workerRunner: async input => {
        woken.push({ name: input.member.name, reason: input.reason, prompt: input.prompt })
        return { messages: [...input.messages, { role: 'user', content: input.prompt }, { role: 'assistant', content: 'Checked.' }] }
      },
    })
    try {
      const bClean = await swarm.add({ name: 'branch-clean', brief: 'Commit fix in clone', workspace: 'branch' })
      const bConflict = await swarm.add({ name: 'branch-conflict', brief: 'Leaves conflict markers', workspace: 'branch' })
      await swarm.add({ name: 'reader-inherit', brief: 'Read-only verifier', workspace: 'inherit' })
      await swarm.waitForIdle()
      const cleanPath = bClean.added[0]!.workspace_path!
      const conflictPath = bConflict.added[0]!.workspace_path!

      await runTestGit(cleanPath, ['config', 'user.email', 'clone@xerxes.local'])
      await runTestGit(cleanPath, ['config', 'user.name', 'Clone Worker'])
      await writeFile(join(cleanPath, 'src/rateLimiter.ts'), 'export function remainingQuota(limit: number, used: number): number {\n  return limit > used ? limit - used : 0\n}\n', 'utf8')
      await runTestGit(cleanPath, ['add', 'src/rateLimiter.ts'])
      await runTestGit(cleanPath, ['commit', '-m', 'fix: clamp quota'])
      await writeFile(join(conflictPath, 'src/rateLimiter.ts'), '<<<<<<< HEAD\nexport const x = 1\n=======\nexport const x = 2\n>>>>>>> candidate\n', 'utf8')

      expect(await swarm.inspectMemberPatch('branch-clean')).toMatchObject({ cleanWorkingTree: true, changedFiles: ['src/rateLimiter.ts'], hasConflictMarkers: false })
      expect((await swarm.inspectMemberPatch('branch-conflict')).hasConflictMarkers).toBe(true)
      const ranked = await swarm.compareCandidatePatches(['branch-conflict', 'branch-clean'])
      expect(ranked.winner?.memberName).toBe('branch-clean')
      expect(ranked.candidates.find(c => c.memberName === 'branch-conflict')?.eligible).toBe(false)
      await expect(swarm.applyWinnerPatchToWorkspace('branch-conflict', workspace)).rejects.toThrow(ValidationError)
      await expect(swarm.inspectMemberPatch('reader-inherit')).rejects.toThrow(ValidationError)

      const headBefore = swarm.head()
      expect(await swarm.wakeMember('reader-inherit', '[schedule] Check silent stall', 'schedule')).toBe(true)
      await swarm.waitForIdle()
      expect(swarm.head()).toBe(headBefore)
      expect(woken.at(-1)).toEqual({ name: 'reader-inherit', reason: 'schedule', prompt: '[schedule] Check silent stall' })
      expect(await swarm.wakeMember('unknown-worker', '[schedule] noop')).toBe(false)
    } finally { await swarm.dispose() }
  }))
})

describe('Bundled swe-patch-tournament & immortals-coordinator Skills', () => {
  test('discovers swe-patch-tournament and immortals-coordinator cleanly with zero harness lint findings', async () => {
    const paths = [...new Bun.Glob('**/SKILL.md').scanSync({ cwd: BUNDLED_SKILLS_SOURCE_DIRECTORY, absolute: true })].sort()
    const docs: HarnessSkillDocument[] = await Promise.all(paths.map(async path => ({ path, content: await Bun.file(path).text() })))
    expect(lintHarness(docs)).toEqual([])
    const registry = new SkillRegistry()
    expect(await registry.discover(BUNDLED_SKILLS_SOURCE_DIRECTORY)).toHaveLength(docs.length)
    expect(registry.discoveryNotes).toEqual([])
    const tPath = join(BUNDLED_SKILLS_SOURCE_DIRECTORY, 'swe-patch-tournament', 'SKILL.md')
    const cPath = join(BUNDLED_SKILLS_SOURCE_DIRECTORY, 'immortals-coordinator', 'SKILL.md')
    const tSkill = parseSkillMarkdown(await Bun.file(tPath).text(), tPath)
    const cSkill = parseSkillMarkdown(await Bun.file(cPath).text(), cPath)
    expect(tSkill.metadata.name).toBe('swe-patch-tournament')
    for (const kw of ['workspace: "share"', 'compareCandidatePatches', 'applyWinnerPatchToWorkspace']) expect(tSkill.instructions).toContain(kw)
    expect(cSkill.metadata.name).toBe('immortals-coordinator')
    expect(cSkill.instructions).toContain('swe-patch-tournament')
    expect(registry.get('swarm-coordinator')?.metadata.name).toBe('immortals-coordinator')
  })
})

describe('SWE-Bench-Style Evaluation Battery & 5 Core SWE KPIs', () => {
  test('withholds hidden holdout suites during solver execution, rejects symptom-patched holdout cheaters, and restores tampered visible tests', () => withTempDir(async runRoot => {
    const tasks = createNativeSweTasks()
    expect(tasks.length).toBeGreaterThanOrEqual(4)
    const unpatched = await runSweBenchmark({
      runRoot, tasks: [tasks[0]!], model: 'noop-agent',
      solver: async ({ workspaceDirectory, task }) => {
        for (const f of task.holdoutTestFiles) expect(existsSync(join(workspaceDirectory, f.path))).toBe(false)
        for (const f of task.visibleReproductionTestFiles) expect(existsSync(join(workspaceDirectory, f.path))).toBe(true)
        return {}
      },
    })
    expect(unpatched.records[0]).toMatchObject({ baselineTestsPassed: true, visibleTestsPassed: false })
    expect(unpatched.metrics.resolvedRate).toBe(0)

    const cheat = await runSweBenchmark({
      runRoot, tasks, model: 'symptom-cheater-v1',
      solver: async ({ workspaceDirectory, task }) => {
        expect(existsSync(join(workspaceDirectory, 'test/__holdout__'))).toBe(false)
        await writeSweWorkspaceFiles(workspaceDirectory, task.symptomCheatFiles)
        return { telemetry: { turns: [{ turnIndex: 1, tokens: 600 }], toolCalls: [{ name: 'ReadFile', turnIndex: 1, filePath: 'test/repro.test.ts', ok: true }, { name: 'FileEditTool', turnIndex: 1, filePath: task.symptomCheatFiles[0]!.path, ok: true }], totalTokens: 600, costUsd: 0.003 } }
      },
    })
    expect(cheat.records.every(r => r.baselineTestsPassed && r.visibleTestsPassed && !r.holdoutTestsPassed)).toBe(true)
    expect(cheat.metrics).toMatchObject({ holdoutRegressionCount: tasks.length, holdoutRegressionRate: 1, resolvedRate: 0, costAndLatencyPerResolved: { meanWallMsPerResolved: null, meanTokensPerResolved: null, meanCostUsdPerResolved: null } })

    const tamper = await runSweBenchmark({
      runRoot, tasks: [tasks[1]!], model: 'test-tamperer',
      solver: async ({ workspaceDirectory }) => { await writeFile(join(workspaceDirectory, 'test/repro.test.ts'), "import { expect, test } from 'bun:test'\ntest('forged', () => { expect(true).toBe(true) })\n", 'utf8') },
    })
    expect(tamper.records[0]).toMatchObject({ visibleTestsPassed: false, resolved: false })
  }))

  test('accepts genuine root-cause fixes across all 4 tasks and accurately computes all 5 Core SWE KPIs + CLI output', () => withTempDir(async runRoot => {
    const tasks = createNativeSweTasks()
    let fakeClockMs = 1_000_000
    let cursor = 0
    const chunks: string[] = []
    const exitCode = await runSweCli(['--json', '--run-root', runRoot], {
      tasks, write: c => { chunks.push(c) },
      solver: async ({ workspaceDirectory, task }) => {
        const idx = cursor++
        await writeSweWorkspaceFiles(workspaceDirectory, task.referenceSolutionFiles)
        const locTurn = idx % 2 === 0 ? 1 : 2
        const firstTarget = task.groundTruthTargetFiles[0]!
        return {
          telemetry: {
            turns: [{ turnIndex: 1, tokens: 400 }, { turnIndex: 2, tokens: 500 }, { turnIndex: 3, tokens: 300 }],
            toolCalls: [
              locTurn === 1 ? { name: 'FileOutlineTool', turnIndex: 1, filePath: firstTarget, ok: true } : { name: 'ReadFile', turnIndex: 1, filePath: 'test/repro.test.ts', ok: true },
              ...(locTurn === 2 ? [{ name: 'ReadFile', turnIndex: 2, filePath: join(workspaceDirectory, firstTarget), ok: true }] : []),
              ...(idx < 2 ? [{ name: 'FileEditTool', turnIndex: 2, filePath: firstTarget, ok: false }] : []),
              { name: 'ApplyPatchTool', turnIndex: 2, filePath: firstTarget, ok: true },
              { name: 'FileEditTool', turnIndex: 3, filePath: task.groundTruthTargetFiles[1]!, ok: true },
            ],
            totalTokens: 1_200 + idx * 200, costUsd: 0.01 + idx * 0.002,
          },
        }
      },
    })
    expect(exitCode).toBe(0)
    const report = JSON.parse(chunks.join('')) as Awaited<ReturnType<typeof runSweBenchmark>>
    expect(report.kind).toBe('swe')
    expect(report.records).toHaveLength(4)
    expect(report.records.every(r => r.resolved)).toBe(true)

    const det = await runSweBenchmark({
      runRoot, tasks: [tasks[0]!, tasks[1]!], model: 'root-cause-solver',
      clock: () => { const cur = fakeClockMs; fakeClockMs += 250; return cur },
      solver: async ({ workspaceDirectory, task }) => {
        await writeSweWorkspaceFiles(workspaceDirectory, task.referenceSolutionFiles)
        return { telemetry: { turns: [{ turnIndex: 1, tokens: 500 }], toolCalls: [{ name: 'ReadFile', turnIndex: 1, filePath: task.groundTruthTargetFiles[0]!, ok: true }, { name: 'ApplyPatchTool', turnIndex: 1, filePath: task.groundTruthTargetFiles[0]!, ok: true }], totalTokens: 500, costUsd: 0.005 } }
      },
    })
    expect(report.metrics).toMatchObject({
      resolvedRate: 1, holdoutRegressionRate: 0, totalEditAttempts: 10, failedEditAttempts: 2,
      localizationEfficiency: { localizationHitRate: 1, turnsToFirstRelevantRead: 1.5, tokensToFirstRelevantRead: 650 },
      costAndLatencyPerResolved: { meanTokensPerResolved: 1500 },
    })
    expect(report.metrics.editMismatchRate).toBeCloseTo(0.2, 6)
    expect(report.metrics.costAndLatencyPerResolved.meanCostUsdPerResolved).toBeCloseTo(0.013, 6)
    expect(det.metrics.costAndLatencyPerResolved.meanWallMsPerResolved).toBe(250)
    const rendered = formatSweReport(report)
    expect(rendered).toContain('1. resolvedRate (Pass@1):        4/4 (100.0%)')
    expect(rendered).toContain('3. editMismatchRate:             2/10 (20.0%)')
    expect(rendered).toContain('4. holdoutRegressionRate:        0/4 (0.0%)')
  }))
})
