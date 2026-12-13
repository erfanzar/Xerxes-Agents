// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, readFile, rm, symlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import type { NativeHardTask } from '../playground/hard.js'
import { formatImprovementPlan, formatImprovementReport, planImprovement, runImprovement, type CandidateWorkspacePort, type HarnessCandidate, type HarnessEdit, type ImproveBudget } from '../playground/improve.js'
import { runImproveCli } from '../playground/improveCli.js'
import type { EvaluationAgent, EvaluationSessionPortFactory, EvaluationTurnResult } from '../playground/types.js'
import { withTempDir } from './support/tempWorkspace.js'

const edit = (id: string, scope: HarnessEdit['scope'] = 'INV'): HarnessEdit => ({ id, scope, target: 'prompt_addendum', description: `Improve ${id}`, apply: { path: `${id}.md`, content: id } })
const tinyTask = (name: string): NativeHardTask => ({
  name, category: 'tiny', difficulty: 1, files: [], whyHard: 'deterministic',
  steps: [{ prompt: 'Task {dir}', freshSession: true }],
  check: ctx => ({ ok: ctx.results.at(-1)?.text === name, detail: `expected ${name}` }),
})
const baseline: HarnessCandidate = { id: 'baseline', edits: [] }
const budget: ImproveBudget = { maxCandidates: 10, maxTaskRuns: 30 }
const tasks = ['stable', 'inv', 'dom'].map(tinyTask)
const inv = edit('inv', 'INV')
const dom = edit('dom', 'DOM')

const withFixture = <T>(
  fn: (f: { created: { id: string; edits: readonly HarnessEdit[] }[]; disposed: string[]; closed: string[]; turns: string[]; directories: string[]; ports: { workspaces: CandidateWorkspacePort; agentFor: (dir: string) => EvaluationAgent } }) => Promise<T>,
  pass = (ids: readonly string[], task: string) => task === 'stable' || ids.includes(task),
) => withTempDir(async root => {
  const created: { id: string; edits: readonly HarnessEdit[] }[] = []
  const disposed: string[] = []; const closed: string[] = []; const turns: string[] = []; const directories: string[] = []
  const workspaces: CandidateWorkspacePort = {
    create: async (id, edits) => {
      const directory = join(root, id); await mkdir(directory)
      for (const item of edits) await writeFile(join(directory, item.apply.path), item.apply.content)
      created.push({ id, edits }); directories.push(directory)
      return { directory, dispose: async () => { disposed.push(id); await rm(directory, { recursive: true, force: true }) } }
    },
  }
  const agentFor = (directory: string): EvaluationAgent => {
    const id = directory.split('/').at(-1)!
    return {
      model: 'offline', start: async () => {}, freshSession: async () => {}, close: async () => { closed.push(id) },
      turn: async prompt => {
        const task = prompt.split('/').at(-1)!
        const ids = await Promise.all(created.find(c => c.id === id)!.edits.map(e => readFile(join(directory, e.apply.path), 'utf8')))
        turns.push(`${id}:${task}`)
        return { text: pass(ids, task) ? task : 'fail', contextTokens: 1, latencyMs: 1, error: undefined, retries: 0, tools: [] }
      },
    }
  }
  return fn({ created, disposed, closed, turns, directories, ports: { workspaces, agentFor } })
})

test('planning declares all runs, including a conditional composition slot, before any turn', () => withFixture(async f => {
  expect(() => planImprovement({ baseline, proposals: [inv, dom], tasks, budget: { maxCandidates: 2, maxTaskRuns: 30 } })).toThrow('3 candidates')
  expect(() => planImprovement({ baseline, proposals: [inv, dom], tasks, budget: { maxCandidates: 3, maxTaskRuns: 11 } })).toThrow('12 task runs')
  expect(f.turns).toHaveLength(0)
  const plan = planImprovement({ baseline, proposals: [inv, dom], tasks, budget })
  expect(plan).toMatchObject({ candidateCount: 3, taskRuns: 12, taskNames: ['stable', 'inv', 'dom'] })
  expect(formatImprovementPlan(plan)).toContain('(3 candidates + 1 baseline) × 3 tasks = 12 task runs')
}))

test('invalid budgets, duplicate names/ids and unsafe edit paths are refused', () => {
  for (const v of [0, -1, 1.5, Infinity, NaN]) expect(() => planImprovement({ baseline, proposals: [], tasks, budget: { ...budget, maxTaskRuns: v } })).toThrow('positive integer')
  expect(() => planImprovement({ baseline, proposals: [], tasks, budget: { ...budget, maxTokens: 0 } })).toThrow('maxTokens')
  expect(() => planImprovement({ baseline, proposals: [], tasks, budget: { ...budget, maxWallMs: -1 } })).toThrow('maxWallMs')
  expect(() => planImprovement({ baseline, proposals: [inv, inv], tasks, budget })).toThrow('duplicate')
  expect(() => planImprovement({ baseline, proposals: [], tasks: [tasks[0]!, tasks[0]!], budget })).toThrow('duplicate task')
  expect(() => planImprovement({ baseline, proposals: [{ ...inv, apply: { path: '../escape.md', content: 'bad' } }], tasks, budget })).toThrow('inside')
})

test('baseline runs first, scores the same tasks, and composes improving INV before DOM edits', () => withFixture(async f => {
  const res = await runImprovement(planImprovement({ baseline, proposals: [dom, inv], tasks, budget }), { ...f.ports, tasks })
  expect(res.status).toBe('completed')
  expect(f.created.map(i => i.id)).toEqual(['baseline', 'dom', 'inv', 'composed'])
  expect(f.created.at(-1)?.edits.map(i => i.scope)).toEqual(['INV', 'DOM'])
  expect(f.turns.map(i => i.split(':')[0])).toEqual(['baseline', 'baseline', 'baseline', 'dom', 'dom', 'dom', 'inv', 'inv', 'inv', 'composed', 'composed', 'composed'])
  expect(res.candidates.map(i => i.passed)).toEqual([1, 2, 2, 3])
  expect(res.recommendation.candidate.id).toBe('composed')
  expect(res.recommendation.candidate.edits.map(i => i.id)).toEqual(['inv', 'dom'])
  expect(res.budgetUsed.taskRuns).toBe(12)
  expect(f.disposed).toEqual(['baseline', 'dom', 'inv', 'composed'])
  expect(new Set(f.directories).size).toBe(4)
  const report = formatImprovementReport(res)
  for (const s of ['| Candidate | stable | inv | dom | Passes | Regressions |', '| composed | PASS | PASS | PASS | 3/3 | none |', 'Task runs: 12/30', 'Recommendation: composed', 'No edits were applied to the source repository']) expect(report).toContain(s)
}))

test('a higher score with a regression and a tie both keep baseline; incomplete composition is skipped', () => withFixture(async f => {
  const res = await runImprovement(planImprovement({ baseline, proposals: [edit('regress'), edit('tie')], tasks, budget }), { ...f.ports, tasks })
  expect(res.candidates[1]).toMatchObject({ passed: 2, improves: false, regressions: ['stable'] })
  expect(res.candidates[2]).toMatchObject({ passed: 1, improves: false })
  expect(res.recommendation.candidate.id).toBe('baseline')
  expect(res.recommendation.reason).toContain('no candidate beat baseline')
  expect(f.created).toHaveLength(3)
  expect(res.budgetUsed.taskRuns).toBe(9)
  expect(formatImprovementReport(res)).toContain('stable')
}, (ids, task) => ids.includes('regress') ? task !== 'stable' : task === 'stable'))

test('a regressing composition cannot replace an individually improving candidate', () => withFixture(async f => {
  const res = await runImprovement(planImprovement({ baseline, proposals: [inv, dom], tasks, budget }), { ...f.ports, tasks })
  expect(res.candidates.at(-1)?.regressions).toEqual(['stable'])
  expect(res.recommendation.candidate.id).toBe('inv')
}, (ids, task) => ids.length === 2 ? task !== 'stable' : task === 'stable' || ids.includes(task)))

test('token budget exhaustion retains completed baseline rows and disposes the workspace', () => withFixture(async f => {
  const res = await runImprovement(planImprovement({ baseline, proposals: [inv], tasks, budget: { ...budget, maxTokens: 2 } }), { ...f.ports, tasks })
  expect(res).toMatchObject({ status: 'budget_exhausted', budgetUsed: { taskRuns: 2, tokens: 2 }, recommendation: { candidate: { id: 'baseline' } } })
  expect(res.candidates[0]?.report.rows).toHaveLength(2)
  expect(res.candidates[0]?.complete).toBeFalse()
  expect(f.disposed).toEqual(['baseline'])
}))

test('abort retains completed rows and never starts the next task or candidate', () => withFixture(async f => {
  const ac = new AbortController()
  const res = await runImprovement(planImprovement({ baseline, proposals: [inv], tasks, budget }), {
    ...f.ports, tasks, signal: ac.signal, onProgress: p => { if (p.type === 'task_completed') ac.abort() },
  })
  expect(res.status).toBe('cancelled')
  expect(res.candidates[0]?.report.rows).toHaveLength(1)
  expect(f.turns).toHaveLength(1)
  expect(f.disposed).toEqual(['baseline'])
  expect(f.closed).toEqual(['baseline'])
}))

test('pre-aborted runs allocate nothing, and task changes cannot bypass the declared plan', () => withFixture(async f => {
  const ac = new AbortController(); ac.abort()
  const plan = planImprovement({ baseline, proposals: [inv], tasks, budget })
  expect((await runImprovement(plan, { ...f.ports, tasks, signal: ac.signal })).status).toBe('cancelled')
  expect(f.created).toHaveLength(0)
  await expect(runImprovement(plan, { ...f.ports, tasks: [tinyTask('other')] })).rejects.toThrow('declared tasks')
  expect(f.turns).toHaveLength(0)
}))

test('wall deadlines interrupt an in-flight turn and still close and dispose', () => withFixture(async f => {
  const res = await runImprovement(planImprovement({ baseline, proposals: [], tasks, budget: { ...budget, maxWallMs: 20 } }), {
    ...f.ports, tasks, agentFor: d => ({ ...f.ports.agentFor(d), turn: async () => new Promise<EvaluationTurnResult>(() => {}) }),
  })
  expect(res.status).toBe('budget_exhausted')
  expect(res.candidates[0]?.report.rows).toHaveLength(0)
  expect(f.closed).toEqual(['baseline'])
  expect(f.disposed).toEqual(['baseline'])
}))

test('agent errors close the agent and always dispose the workspace', () => withFixture(async f => {
  await expect(runImprovement(planImprovement({ baseline, proposals: [inv], tasks, budget }), {
    ...f.ports, tasks, agentFor: d => ({ ...f.ports.agentFor(d), start: async () => { throw new Error('transport failed') } }),
  })).rejects.toThrow('transport failed')
  expect(f.closed).toEqual(['baseline'])
  expect(f.disposed).toEqual(['baseline'])
}))

test('cancelling at candidate announcement never constructs an agent and still disposes', () => withFixture(async f => {
  const ac = new AbortController(); let constructions = 0
  const res = await runImprovement(planImprovement({ baseline, proposals: [inv], tasks, budget }), {
    ...f.ports, tasks, signal: ac.signal,
    agentFor: d => { constructions += 1; return f.ports.agentFor(d) },
    onProgress: p => { if (p.type === 'candidate_started') ac.abort() },
  })
  expect(res.status).toBe('cancelled')
  expect(constructions).toBe(0)
  expect(f.disposed).toEqual(['baseline'])
}))

test('multi-step tasks count once and abort in a grader preserves only prior completed rows', () => withFixture(async f => {
  const ac = new AbortController()
  const selected = [
    { ...tinyTask('stable'), steps: [{ freshSession: true, prompt: 'Task stable' }, { freshSession: false, prompt: 'Task stable' }] },
    { ...tinyTask('inv'), check: () => { ac.abort(); return { ok: true, detail: 'cancelled during grader' } } },
  ]
  const res = await runImprovement(planImprovement({ baseline, proposals: [inv], tasks: selected, budget }), { ...f.ports, tasks: selected, signal: ac.signal })
  expect(res.status).toBe('cancelled')
  expect(res.budgetUsed.taskRuns).toBe(2)
  expect(f.turns).toHaveLength(3)
  expect(res.candidates[0]?.report.rows.map(r => r.name)).toEqual(['stable'])
  expect(f.disposed).toEqual(['baseline'])
}))

test('an injected proposer runs after baseline within declared slots and receives baseline evidence', () => withFixture(async f => {
  const res = await runImprovement(planImprovement({ baseline, proposals: [edit('placeholder')], tasks, budget }), {
    ...f.ports, tasks,
    proposer: { propose: async ctx => { expect(f.turns).toHaveLength(3); expect(ctx.baselineReport.rows).toHaveLength(3); expect(ctx.taskNames).toEqual(['stable', 'inv', 'dom']); return [inv] } },
  })
  expect(res.recommendation.candidate.id).toBe('inv')
  expect(f.disposed).toEqual(['baseline', 'inv'])
}))

test('a proposer cannot expand the approved slots and returns partial baseline evidence', () => withFixture(async f => {
  const res = await runImprovement(planImprovement({ baseline, proposals: [inv], tasks, budget }), { ...f.ports, tasks, proposer: { propose: async () => [inv, dom] } })
  expect(res.status).toBe('budget_exhausted')
  expect(res.stopReason).toContain('2 edits for 1 declared')
  expect(f.turns).toHaveLength(3)
  expect(res.candidates[0]?.complete).toBeTrue()
  expect(f.disposed).toEqual(['baseline'])
}))

test('CLI dry-run declares its budget without loading a transport or creating isolation', () => withTempDir(async root => {
  const output: string[] = []; let loads = 0
  await writeFile(join(root, 'proposals.json'), JSON.stringify([{ id: 'general', edits: [inv] }, { id: 'domain', edits: [dom] }]))
  const code = await runImproveCli(['--proposals', 'proposals.json', '--max-candidates', '3', '--max-task-runs', '12', '--transport', 'does-not-exist.ts', '--dry-run'], {
    cwd: root, tasks, write: t => { output.push(t) },
    createSessionPort: () => { loads += 1; throw new Error('must not load') },
    createIsolation: async () => { throw new Error('must not allocate') },
  })
  expect(code).toBe(0)
  expect(loads).toBe(0)
  expect(output.join('')).toContain('(3 candidates + 1 baseline) × 3 tasks = 12 task runs')
  expect(output.join('')).toContain('composition slot')
}))

test('CLI requires explicit transport, validates JSON and budgets before a transport call, and supports keywords', () => withTempDir(async root => {
  const errors: string[] = []; let loads = 0
  const args = ['--proposals', 'proposals.json', '--max-candidates', '1', '--max-task-runs', '6']
  await writeFile(join(root, 'proposals.json'), JSON.stringify([inv]))
  expect(await runImproveCli(args, { cwd: root, tasks, writeError: t => { errors.push(t) } })).toBe(2)
  expect(errors.join('')).toContain('--transport <module> is required')
  const dep = { cwd: root, tasks, write: () => {}, writeError: (t: string) => { errors.push(t) }, createSessionPort: () => { loads += 1; throw new Error('must not load') } }
  expect(await runImproveCli([...args, '--max-task-runs', '1'], dep)).not.toBe(0)
  expect(loads).toBe(0)
  expect(await runImproveCli([...args, '--keyword', 'inv', '--max-task-runs', '2', '--dry-run'], dep)).toBe(0)
  await writeFile(join(root, 'proposals.json'), JSON.stringify([{ ...inv, scope: 'unknown' }]))
  expect(await runImproveCli([...args, '--dry-run'], dep)).not.toBe(0)
  expect(loads).toBe(0)
}))

test('CLI copies baseline files into private candidates, applies replacements, and leaves source untouched', () => withTempDir(async root => {
  const output: string[] = []; const starts: string[] = []; const homes: string[] = []
  const createSessionPort: EvaluationSessionPortFactory = ctx => ({
    approve: async () => {}, close: async () => {}, reset: async () => {},
    start: async req => { starts.push(req.workspaceDirectory); homes.push(req.homeDirectory); return { model: 'offline' } },
    submit: async function* () { yield { type: 'text', text: (await readFile(join(ctx.workspaceDirectory, 'inv.md'), 'utf8')).trim() }; yield { type: 'turn_end' } },
  })
  await writeFile(join(root, 'inv.md'), 'original')
  await writeFile(join(root, 'proposals.json'), JSON.stringify([inv]))
  expect(await runImproveCli(['--proposals', 'proposals.json', '--max-candidates', '1', '--max-task-runs', '2'], {
    cwd: root, createSessionPort, tasks: [tinyTask('inv')], write: t => { output.push(t) }, writeError: t => { output.push(t) },
  })).toBe(0)
  expect(output.join('')).toContain('Recommendation: inv')
  expect(await readFile(join(root, 'inv.md'), 'utf8')).toBe('original')
  expect(starts).toHaveLength(2)
  expect(new Set(starts).size).toBe(2)
  expect(new Set(homes).size).toBe(2)
  for (const d of starts) expect(await Bun.file(join(d, 'inv.md')).exists()).toBeFalse()
}))

test('CLI rejects symlink source escapes before creating any transport', () => withTempDir(async root => {
  const errors: string[] = []; let loads = 0
  await mkdir(join(root, 'source'))
  await writeFile(join(root, 'outside.md'), 'private')
  await symlink(join(root, 'outside.md'), join(root, 'source', 'inv.md'))
  await writeFile(join(root, 'source', 'proposals.json'), JSON.stringify([inv]))
  const code = await runImproveCli(['--proposals', 'proposals.json', '--max-candidates', '1', '--max-task-runs', '2'], {
    cwd: join(root, 'source'), tasks: [tinyTask('inv')], write: () => {}, writeError: t => { errors.push(t) },
    createSessionPort: () => { loads += 1; throw new Error('must not load') },
  })
  expect(code).not.toBe(0)
  expect(errors.join('')).toContain('symlink')
  expect(loads).toBe(0)
}))
