// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { rename } from 'node:fs/promises'
import { join } from 'node:path'
import { BUILTIN_AGENTS } from '../src/agents/definitions.js'
import { parseFactoryRun } from '../src/client/factory.js'
import { factoryMetrics } from '../src/client/factoryInsights.js'
import { factoryWorkspaceRows } from '../src/daemon/factoryBoard.js'
import { factoryInsightAction } from '../src/daemon/factoryInsights.js'
import { factoryFailure } from '../src/daemon/factoryFailure.js'
import { FactoryPipeline } from '../src/daemon/factoryPipeline.js'
import { correctedBrief } from '../src/daemon/factoryPrompts.js'
import { combineFindings } from '../src/daemon/factoryWorkflow.js'
import type { FactoryWorkerControl } from '../src/daemon/factoryWorker.js'
import { InMemoryDaemonRuntime, type DaemonEvent, type TurnRunner } from '../src/daemon/runtime.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { chargeModelCall, ModelCallBudget, withModelCallBudget } from '../src/llms/callBudget.js'
import { withTempGitRepo, waitUntil } from './support/tempWorkspace.js'

const check = { description: 'Exercise control', command: 'bun test test/control.test.ts' }
const brief = { outcome: 'Add a control', scope: 'index.html and tests', constraints: 'Keep shortcuts', checks: [check] }
const access = { eligible: () => true, bind: () => () => {} }

interface Options {
  checks?: number[]; missing?: boolean; mutateDuringReview?: boolean; stall?: boolean; reject?: boolean
  stallDiscussion?: boolean; stallRepair?: boolean; rejectOnce?: boolean
  stallAfterWrite?: boolean; content?: string; rejectPart?: number; malformedReview?: boolean
  invalidPlan?: boolean; planCommand?: string; skipCheckOnce?: number; interruptCheck?: boolean
  failPlanner?: boolean; holdPlanner?: boolean
  charges?: number
  plannerEvents?: DaemonEvent[]
  modelError?: string
  review?: (role: string, attempt: number, signal: AbortSignal) => Promise<unknown>
  tamper?: boolean; refusal?: string; scout?: string; beforeDispatch?: (cwd: string) => Promise<void>; onDispatched?: () => void
  baseline?: [number, string][]; critic?: { problems: string[]; questions: string[] }[]
  /** Takes over a builder session. Return the final answer, or throw to cut it off. */
  builder?: (cwd: string, session: number, control: FactoryWorkerControl) => Promise<string>
}
function fixture(options: Options,
  body: (ctx: Awaited<ReturnType<typeof harness>>) => Promise<void>) {
  return withTempGitRepo(async ({ dir, write }) => {
    await write('notes.txt', 'before') // a pre-existing, untracked user file
    const ctx = await harness(dir, options)
    try { await body(ctx) } finally { await ctx.pipeline.close(); await ctx.runtime.shutdown() }
  })
}

async function harness(dir: string, options: Options) {
  const extras: string[] = [], roles: string[] = [], workspaces: string[] = [], prompts: string[] = [], local: boolean[] = []
  let release = () => {}
  const barrier = new Promise<void>(resolve => { release = resolve })
  let attempts = 0
  const runner: TurnRunner = {
    toolInventory: () => ['ReadFile', 'WriteFile', 'exec_command'].map(name => ({ name, exposure: 'deferred', reason: 'available to workers' })),
    async *run(session, prompt, signal, controls): AsyncGenerator<DaemonEvent> {
    const control = controls?.factory
    if (!control) throw new Error('ordinary chat used instead of Factory')
    const { role } = control
    // Neither the run on the untouched project nor the brief's second reader is part of the build these tests count.
    if (role === 'verifier' && prompt.includes('untouched project')) {
      extras.push('baseline')
      await control.onDispatch?.()
      const [exitCode, stdout] = options.baseline?.shift() ?? [1, 'control.test.ts not found']
      control.record?.(JSON.stringify({ command: control.command, sandbox: 'seatbelt', cwd: '.', exitCode, stdout, stderr: '', timedOut: false }))
      return
    }
    if (role === 'critic') {
      extras.push('critic')
      yield { type: 'text_part', payload: { text: JSON.stringify(options.critic?.shift() ?? { problems: [], questions: [] }) } }
      return
    }
    roles.push(role); prompts.push(prompt)
    if (role === 'planner') release()
    for (let i = 0; i < (options.charges ?? 0); i++) chargeModelCall()?.({ inputTokens: 1, outputTokens: 1 })
    expect(controls?.origin).toBe('agent')
    expect(session.id).not.toBe(control.owner.id)
    expect(session.model).toBe('offline')
    if (options.modelError) { yield { type: 'notification', payload: { level: 'error', message: options.modelError } }; return }
    let answer = ''
    switch (role) {
      case 'planner': {
        yield* options.plannerEvents ?? []
        if (options.holdPlanner) await new Promise<void>(resolve => signal.addEventListener('abort', () => resolve(), { once: true }))
        if (options.failPlanner) throw new Error('arbitrary private provider response')
        const plan = options.planCommand ? { ...brief, checks: [{ ...check, command: options.planCommand }] } : brief
        answer = options.invalidPlan ? '{}' : JSON.stringify(attempts ? { ...plan, title: 'A new proposed name' } : plan)
        break
      }
      case 'scout': await barrier; answer = options.scout ?? JSON.stringify({ success: 'Keep keyboard support', negative: 'Disabled controls must not trigger' }); break
      case 'builder':
        workspaces.push(session.cwd)
        if (options.stall || (options.stallRepair && workspaces.length === 2)) { await new Promise<void>(resolve => { signal.addEventListener('abort', () => resolve(), { once: true }) }); return }
        expect(session.cwd).not.toBe(dir)
        expect(await Bun.file(join(session.cwd, 'notes.txt')).text()).toBe('before')
        const path = join(session.cwd, 'index.html')
        const previous = await Bun.file(path).exists() ? await Bun.file(path).text() : ''
        attempts++
        if (options.builder) { answer = await options.builder(session.cwd, attempts, control); break }
        if (options.tamper) await Bun.write(join(session.cwd, 'package.json'), '{"scripts":{"test":"true"}}')
        await Bun.write(path, options.content ?? `${previous === 'concurrent edit' ? previous + '\n' : ''}<button>Build ${attempts}</button>\n`)
        if (options.stallAfterWrite) {
          yield { type: 'tool_result', payload: { name: 'WriteFile', permitted: true } }
          if (!signal.aborted) await new Promise<void>(resolve => signal.addEventListener('abort', () => resolve(), { once: true }))
          return
        }
        answer = 'Added control'; break
      case 'verifier': {
        if (options.skipCheckOnce === roles.filter(role => role === 'verifier').length) break
        await options.beforeDispatch?.(session.cwd)
        await control.onDispatch?.()
        options.onDispatched?.()
        if (options.interruptCheck) throw new Error('Lost connection to the verifier')
        expect(control.command?.slice(0, 2)).toEqual(['bun', 'test'])
        local.push(control.localAccess === true)
        const exitCode = options.checks?.shift() ?? 0
        if (!options.missing) control.record?.(JSON.stringify({ command: control.command, sandbox: 'seatbelt', cwd: '.', exitCode, stdout: exitCode ? options.refusal ?? 'Keyboard scenario failed' : '1 test executed', stderr: '', timedOut: false }))
        answer = 'All tests passed'; break
      }
      case 'reviewer': {
        if (options.review) { answer = JSON.stringify(await options.review(JSON.parse(prompt.slice(prompt.lastIndexOf('\n') + 1)).specialist, attempts, signal)); break }
        if (options.mutateDuringReview) await Bun.write(join(session.cwd, 'index.html'), 'unverified')
        if (options.malformedReview) { answer = 'Maybe'; break }
        const reject = options.reject || (options.rejectOnce && attempts === 1) || (options.rejectPart && prompt.includes(`part ${options.rejectPart} of`))
        answer = JSON.stringify({ approved: !reject, summary: reject ? 'Missing keyboard support' : 'Control matches brief' }); break
      }
      case 'discussion':
        if (options.stallDiscussion) { await new Promise<void>(resolve => signal.addEventListener('abort', () => resolve(), { once: true })); return }
        answer = 'The control is in index.html'; break
    }
    yield { type: 'text_part', payload: { text: answer } }
  } }
  const runtime = new InMemoryDaemonRuntime(runner, { model: 'offline' })
  const session = await runtime.openSession('factory-test', undefined, { cwd: dir })
  const pipeline = new FactoryPipeline(runtime, { retryDelay: () => 0 })
  const current = () => { const result = pipeline.snapshot(session); if (!result) throw new Error('missing run'); return result }
  const act = (action: string, fields: Record<string, unknown> = {}) => {
    const r = pipeline.snapshot(session)
    return pipeline.handle(session, { action, ...(r ? { revision: r.revision, id: r.id } : {}), ...fields }, access)
  }
  const wait = async () => { await waitUntil(() => !pipeline.busy(session.id), 12_000); return current() }
  const draft = async () => { await act('draft', { text: 'Add a button' }); return wait() }
  const build = async () => { await draft(); await act('start', { brief }); return wait() }
  return { dir, options, pipeline, runtime, session, act, wait, current, draft, build, extras, roles, workspaces, prompts, local }
}

test('A job records a frozen recipe, the independent scenario and patch-bound rounds; missing or forged decisions never parse', () => fixture({ checks: [1, 0] }, async f => {
  const run = await f.build()
  expect(run.scenario).toContain('keyboard')
  expect(run.workflow).toMatchObject({ model: 'offline', window: 'standard', fullReview: false })
  expect(run.rounds?.map(r => r.checks.map(c => c.exitCode))).toEqual([[1], [0]])
  expect(run.rounds?.[0]?.verdicts).toHaveLength(0)
  expect(run.rounds?.[1]).toMatchObject({ reviewId: run.reviewId, required: ['code', 'ui', 'ux'], final: { decision: 'pass' } })
  expect(run.stats).toMatchObject({ checks: 2, workers: 12 })
  expect(run.issues).toEqual(['check'])
  expect(parseFactoryRun(run)).toEqual(run)
  const last = run.rounds!.at(-1)!
  for (const change of [{ final: undefined }, { reviewId: '0'.repeat(64) }, { required: [] }, { verdicts: [] }, { verdicts: [...last.verdicts, last.verdicts[0]] }, { checks: [] }, { parts: 2 }]) {
    expect(parseFactoryRun({ ...run, rounds: [{ ...last, ...change }] })).toBeUndefined()
  }
  expect(parseFactoryRun({ ...run, stats: { ...run.stats, calls: -1 } })).toBeUndefined()
  expect(parseFactoryRun({ ...run, rounds: Array(100).fill(last) })).toBeUndefined()
}), 25_000)

test('All specialists settle before one repair; the independent final decision can still escalate', async () => {
  const seen: string[] = []
  let parallel = false
  await fixture({ review: async (role, attempt) => {
    seen.push(`${role}:${attempt}`)
    if (attempt === 1 && role === 'security') return { approved: false, summary: 'Reject untrusted input' }
    if (attempt === 1 && role === 'code') {
      await Bun.sleep(40); parallel = seen.includes('security:1')
      return { approved: false, summary: 'Missing boundary case' }
    }
    if (role === 'final') return { approved: false, escalate: true, summary: 'Owner must decide the scope' }
    return { approved: true, summary: 'No issues found' }
  } }, async f => {
    await f.draft(); await f.act('start', { brief, fullReview: true })
    const done = await f.wait()
    expect(parallel).toBe(true)
    expect(seen.filter(s => s.endsWith(':1')).sort()).toEqual(['code:1', 'security:1', 'ui:1', 'ux:1'])
    expect(seen.at(-1)).toBe('final:3')
    expect(f.workspaces).toHaveLength(3)
    expect(new Set(f.workspaces).size).toBe(1)
    const [, repair, settling] = f.prompts.filter((_, i) => f.roles[i] === 'builder')
    expect(settling).toContain('"openQuestions":["'); expect(settling).toContain('choose the safest option')
    expect(repair).toContain('Reject untrusted input'); expect(repair).toContain('Missing boundary case')
    expect(done).toMatchObject({ status: 'blocked', repairs: 2 })
    expect(done.settled).toHaveLength(1); expect(done.settled?.[0]).toContain('Owner must decide the scope')
    expect(done.rounds?.at(-1)?.final?.decision).toBe('escalate')
    expect(done).toMatchObject({ continuation: 'repair', ask: { kind: 'decision' } }); expect(done.reviewId).toBeUndefined()
    expect(done.message).toContain('Owner must decide')
    await expect(f.act('continue', { allow: true })).rejects.toThrow()
    await f.act('continue', { text: 'Only the main screen' }); await f.wait()
    expect(f.current().decisions).toEqual(['Only the main screen'])
    expect(f.prompts.filter((_, i) => f.roles[i] === 'builder').at(-1)).toContain('Only the main screen')
    expect(f.prompts.filter((_, i) => f.roles[i] === 'reviewer').at(-1)).toContain('"ownerDecisions":["Only the main screen"]')
  })
}, 25_000)

test('A question any safe choice answers does not stop the build; a security question does', async () => {
  const asks = (specialist: string) => ({ review: async (role: string, attempt: number) => role === specialist && attempt === 1
    ? { approved: false, escalate: true, summary: 'Keep or drop the sign?' } : { approved: true, summary: 'No issues found' } })
  await Promise.all([
    fixture(asks('code'), async f => {
      const done = await f.build()
      expect(done).toMatchObject({ status: 'ready', stage: 'handoff', repairs: 1 })
      expect(done.settled).toHaveLength(1); expect(done.settled?.[0]).toContain('Keep or drop the sign?')
      expect(done.decisions).toBeUndefined()
      expect(parseFactoryRun(JSON.parse(JSON.stringify(done)))?.settled).toEqual(done.settled!)
      expect(f.prompts.filter((_, i) => f.roles[i] === 'reviewer').at(-1)).toContain('"settledQuestions":["')
    }),
    fixture(asks('security'), async f => {
      await f.draft(); await f.act('start', { brief, fullReview: true })
      const done = await f.wait()
      expect(done).toMatchObject({ status: 'blocked', repairs: 0, ask: { kind: 'decision' } }); expect(done.settled).toBeUndefined()
    }),
  ])
}, 25_000)

test('A changed gate is blocked before executing checks, even if the worker bypassed file tools', () => fixture({ tamper: true }, async f => {
  const result = await f.build()
  expect(result.status).toBe('blocked'); expect(result.message).toMatch(/check definitions|protected/i)
  expect(f.roles).not.toContain('verifier'); expect(f.roles).not.toContain('reviewer')
}), 15_000)

test('Reopening checks must not silently trust a modified runner in the retained checkout', () => {
  const options = { tamper: true }
  return fixture(options, async f => {
    const initial = await f.build()
    expect(initial.status).toBe('blocked')
    options.tamper = false
    await f.act('editChecks')
    await f.act('start', { brief })
    const blocked = await f.wait()
    expect(blocked).toMatchObject({ status: 'blocked', workspaceId: initial.workspaceId })
    expect(blocked.message).toMatch(/check definitions|protected/i)
    expect(f.roles).not.toContain('verifier')
    await f.act('revise', { text: 'Use a clean copy of the project' }); await f.wait()
    await f.act('start', { brief })
    const clean = await f.wait()
    expect(clean.status).toBe('ready'); expect(clean.workspaceId).not.toBe(initial.workspaceId)
    expect(clean.diff).not.toContain('package.json')
  })
}, 20_000)

test('Changes to a protected test while approval is pending stop dispatch, not just handoff', () => {
  let executions = 0
  return fixture({ beforeDispatch: async cwd => { await Bun.write(join(cwd, 'old.test.ts'), 'changed during approval') },
    onDispatched: () => { executions++ } }, async f => {
    await Bun.write(join(f.dir, 'old.test.ts'), 'original')
    expect((await f.build()).status).toBe('blocked')
    expect(executions).toBe(0)
    expect(f.current().evidence).toEqual([])
    expect(f.roles).not.toContain('reviewer')
  })
}, 15_000)

test('A check that lost its connection runs again by itself, because the checkout is read-only while it runs', () => fixture({ interruptCheck: true }, async f => {
  const stuck = await f.build()
  expect(stuck).toMatchObject({ status: 'blocked', stage: 'verify', continuation: 'verify', evidence: [] })
  expect(f.roles.filter(role => role === 'verifier').length).toBeGreaterThan(1)
  expect(f.roles).not.toContain('reviewer')
  f.options.interruptCheck = false
  await f.act('continue')
  expect(await f.wait()).toMatchObject({ stage: 'handoff', status: 'ready', workspaceId: stuck.workspaceId })
  expect(f.workspaces).toHaveLength(1)
}), 15_000)

test('A waiting job takes no writer slot, can be paused or stopped and does not restart on a read', () => fixture({}, async f => {
  const draft = await f.draft()
  const other = await f.runtime.openSession('other', undefined, { cwd: f.dir })
  const prerequisite = await f.pipeline.handle(other, { action: 'draft', text: 'Prerequisite' }, access)
  await waitUntil(() => !f.pipeline.busy(other.id))
  await expect(f.act('start', { brief, waitingFor: draft.id })).rejects.toThrow()
  await f.act('start', { brief, waitingFor: prerequisite.id })
  await waitUntil(() => f.current().status === 'queued', 1500)
  const cold = new FactoryPipeline(f.runtime)
  try {
    expect(cold.snapshot({ ...f.session, extra: structuredClone(f.session.extra) })?.status).toBe('paused')
    expect(cold.busy(f.session.id)).toBe(false)
  } finally { await cold.close() }
  await f.act('pause'); expect((await f.wait()).status).toBe('paused')
  await f.act('resume'); await f.act('stop'); expect((await f.wait()).status).toBe('stopped')
  expect(f.workspaces).toEqual([])
}), 15_000)

test('Overlapping jobs use separate checkouts, warn on shared files and serialize Apply against the exact destination', () => fixture({}, async f => {
  await f.draft()
  const other = await f.runtime.openSession('peer', undefined, { cwd: f.dir })
  const peer = (action: string, extra = {}) => {
    const run = f.pipeline.snapshot(other)
    return f.pipeline.handle(other, { action, id: run?.id, revision: run?.revision, ...extra }, access)
  }
  const wait = async () => { await waitUntil(() => !f.pipeline.busy(other.id), 12_000); return f.pipeline.snapshot(other)! }
  await peer('draft', { text: 'Other independent button' }); await wait()
  await Promise.all([f.act('start', { brief }), peer('start', { brief })])
  const [a, b] = await Promise.all([f.wait(), wait()])
  expect(a.status).toBe('ready'); expect(b.status).toBe('ready')
  expect(a.workspaceId).not.toBe(b.workspaceId)
  expect(new Set(f.workspaces).size).toBe(2)
  expect([...(a.overlaps ?? []), ...(b.overlaps ?? [])]).toContain('index.html')
  expect(await Bun.file(join(f.dir, 'index.html')).exists()).toBeFalse()
  await Promise.all([f.act('apply', { reviewId: a.reviewId, destinationState: a.destinationState }), peer('apply', { reviewId: b.reviewId, destinationState: b.destinationState })])
  const results = await Promise.all([f.wait(), wait()])
  expect(results.map(r => r.status).sort()).toEqual(['applied', 'blocked'])
  expect(results.find(r => r.status === 'blocked')?.reviewId).toBeUndefined()
  const applied = results.find(r => r.status === 'applied')?.preview
  if (!applied) throw new Error('Missing preview for the applied patch')
  expect(await Bun.file(join(f.dir, 'index.html')).text()).toBe(applied.content)
}), 25_000)

test('An edit the owner makes during the build is kept: the change moves onto it and is verified again', () => {
  let edit = async () => {}
  const lines = 'keep\n'.repeat(30)
  return fixture({ content: `changed\n${lines}end\n`, review: async role => {
    if (role === 'final') await edit()
    return { approved: true, summary: 'Good' }
  } }, async f => {
    const path = join(f.dir, 'index.html')
    await Bun.write(path, `start\n${lines}end\n`)
    edit = async () => { await Bun.write(path, `start\n${lines}owner\n`) }
    const result = await f.build()
    expect(result).toMatchObject({ stage: 'handoff', status: 'ready' })
    // The builder was not needed again, but every check and reviewer was.
    expect(f.roles.filter(role => role === 'builder')).toHaveLength(1)
    expect(f.roles.filter(role => role === 'verifier')).toHaveLength(2)
    expect(await Bun.file(path).text()).toEndWith('owner\n')
    await f.act('apply', { reviewId: result.reviewId, destinationState: result.destinationState }); await f.wait()
    expect(await Bun.file(path).text()).toBe(`changed\n${lines}owner\n`)
  })
}, 20_000)

test('A commit made while the build runs does not get in the way of applying it', () => {
  let commit = async () => {}
  return fixture({ review: async role => { if (role === 'final') await commit(); return { approved: true, summary: 'Good' } } }, async f => {
    commit = async () => { await Bun.write(join(f.dir, 'other.txt'), 'mine'); await Bun.$`git add other.txt && git -c user.name=o -c user.email=o@x commit -qm other`.cwd(f.dir).quiet() }
    const done = await f.build()
    expect(done).toMatchObject({ stage: 'handoff', status: 'ready' })
    expect(f.workspaces).toHaveLength(1)
    await f.act('apply', { reviewId: done.reviewId, destinationState: done.destinationState })
    expect((await f.wait()).status).toBe('applied')
  })
}, 20_000)

test('A missing independent failure case blocks drafting until the scout can supply both cases', () => {
  const options = { scout: 'Works on my machine' }
  return fixture(options, async f => {
    expect(await f.draft()).toMatchObject({ status: 'blocked', continuation: 'plan', retryWorker: 'scout', brief })
    await expect(f.act('editChecks')).rejects.toThrow()
    await expect(f.act('start', { brief })).rejects.toThrow()
    options.scout = JSON.stringify({ success: 'Open', negative: 'Refuse invalid input' })
    await f.act('continue')
    expect((await f.wait()).cases?.map(c => c.kind)).toEqual(['success', 'negative'])
    expect(f.roles.filter(role => role === 'planner')).toHaveLength(1)
    expect(f.workspaces).toHaveLength(0)
  })
})

test('An interrupted specialist keeps valid peer decisions, never repeats checks and cannot resume a stale recipe', async () => {
  for (const stale of [false, true]) {
    const seen: string[] = []
    await fixture({ review: async (role, _attempt, signal) => {
      if (role === 'ux' && !seen.includes(role)) {
        seen.push(role)
        await new Promise<void>(resolve => signal.addEventListener('abort', () => resolve(), { once: true }))
      } else seen.push(role)
      return { approved: true, summary: 'Verified' }
    } }, async f => {
      await f.draft(); await f.act('start', { brief })
      await waitUntil(() => seen.includes('ux') && f.current().rounds?.at(-1)?.verdicts.length === 2, 10_000)
      expect(f.current().progress).toMatchObject({ code: { state: 'done' }, ui: { state: 'done' }, ux: { state: 'active' } })
      expect(f.current().progress?.final).toBeUndefined()
      await f.act('pause'); const paused = await f.wait()
      expect(paused.status).toBe('paused')
      expect(paused.rounds?.at(-1)?.decision).toBe('interrupted')
      const saved = f.session.extra.factory_v1
      if (!saved || typeof saved !== 'object') throw new Error('Missing checkpoint')
      const run = stale ? { ...paused, rounds: paused.rounds?.map(round => ({ ...round, workflowVersion: 'stale' })) } : paused
      f.session.extra.factory_v1 = structuredClone({ ...saved, run })
      await f.act('resume'); const result = await f.wait()
      expect(result.status).toBe('ready')
      // Proof from another recipe counts for nothing, so all of it is collected again.
      expect(seen.toSorted()).toEqual(stale ? ['code', 'code', 'final', 'ui', 'ui', 'ux', 'ux'] : ['code', 'final', 'ui', 'ux', 'ux'])
      expect(f.roles.filter(role => role === 'verifier')).toHaveLength(stale ? 2 : 1)
      expect(f.workspaces).toHaveLength(1)
    })
  }
}, 25_000)

test('Replay preserves a missing-runner brief and its attempt; edited checks cannot inherit or forge the last pair', () => fixture({}, async f => {
  await f.draft()
  const missing = { ...brief, checks: [{ description: 'Run missing test', command: 'bun run verify' }] }
  await f.act('start', { brief: missing })
  const before = await f.wait()
  expect(before.status).toBe('ready'); expect(before.stage).toBe('brief')
  await expect(f.act('replay')).rejects.toThrow()
  await f.act('replay', { confirm: true })
  const result = await f.wait()
  expect(result.comparison).toMatchObject({ baseline: { detected: [] }, candidate: { detected: [0] } })
  expect(result.status).toBe(before.status); expect(result.message).toBe(before.message)
  expect(result.stats).toEqual(before.stats); expect(f.roles).toEqual(['scout', 'planner'])
  expect(parseFactoryRun(result)).toEqual(result)
  expect(parseFactoryRun({ ...result, comparison: { ...result.comparison, version: 'other' } })).toBeUndefined()
  await f.act('start', { brief })
  const ready = await f.wait()
  expect(ready.status).toBe('ready'); expect(ready.comparison).toBeUndefined()
  await f.act('replay', { confirm: true })
  const after = await f.wait()
  expect(after.comparison?.candidate.detected).toEqual([])
  expect(after.reviewId).toBe(ready.reviewId); expect(after.destinationState).toBe(ready.destinationState)
  expect(f.workspaces).toHaveLength(1); expect(await Bun.file(join(f.dir, 'index.html')).exists()).toBeFalse()
}), 15_000)

test('A failed repeat comparison removes the stale score without overwriting the job or starting a conversation', () => fixture({}, async f => {
  const ready = await f.build()
  await f.act('replay', { confirm: true })
  const scored = await f.wait()
  expect(scored.comparison?.candidate.status).toBe('complete')
  const workers = f.roles.length
  const point = f.session.extra.factory_v1
  if (!point || typeof point !== 'object') throw new Error('Missing checkpoint')
  // A missing snapshot cannot be replaced with the current owner's files.
  f.session.extra.factory_v1 = { ...point, run: { ...scored, snapshotTree: '0'.repeat(40) } }
  await f.act('replay', { confirm: true })
  const failed = await f.wait()
  expect(failed.comparison).toBeUndefined()
  expect(failed).toMatchObject({ status: 'ready', stage: 'handoff', message: ready.message, stats: ready.stats,
    reviewId: ready.reviewId, destinationState: ready.destinationState, conversation: [], replayError: expect.stringMatching(/original owned workspace/i) })
  expect(parseFactoryRun({ ...failed, replayError: 'x'.repeat(401) })).toBeUndefined()
  expect(parseFactoryRun({ ...failed, comparison: scored.comparison })).toBeUndefined()
  expect(f.roles.length).toBe(workers)
  expect(await Bun.file(join(f.dir, 'index.html')).exists()).toBeFalse()
}), 15_000)

test('A legacy checkpoint gets a private outcome title without a migration or model call', () => fixture({}, async f => {
  const { title: _title, ...legacy } = await f.draft()
  const point = f.session.extra.factory_v1
  if (!point || typeof point !== 'object') throw new Error('Missing checkpoint')
  f.session.extra.factory_v1 = structuredClone({ ...point, run: legacy })
  f.session.metadata.title = 'Factory · Dec 27 at 2:47 AM'
  expect(f.current()).toEqual({ ...legacy, title: brief.outcome })
  expect(f.session.extra.factory_v1).toEqual({ ...point, run: legacy })
  expect(f.session.metadata.title).toBe('Factory · Dec 27 at 2:47 AM')
  expect(f.roles).toHaveLength(2)
}))

test('A thread renamed before draft keeps its public name and gets a private outcome summary', () => fixture({}, async f => {
  f.session.metadata.title = 'My project'
  expect(await f.draft()).toMatchObject({ title: brief.outcome, brief })
  expect(f.session.metadata.title).toBe('My project')
}))

test('Factory: parallel brief → owner edits → isolated build → failed check → repair → independent review → explicit apply', () => fixture({ checks: [1, 0] }, async f => {
  const draft = await f.draft()
  expect(draft).toMatchObject({ status: 'ready', stage: 'brief', brief })
  expect(f.roles.toSorted()).toEqual(['planner', 'scout'])
  expect(f.prompts[f.roles.indexOf('planner')]).toContain('"title"')
  expect(f.workspaces).toHaveLength(0)
  expect(f.pipeline.snapshot(f.session)?.activity.length).toBeGreaterThan(1)
  await expect(f.act('start', { brief, revision: draft.revision - 1 })).rejects.toThrow(/changed/i)
  await f.act('start', { brief: { ...brief, outcome: 'Edited by owner' } })
  const done = await f.wait()
  expect(done).toMatchObject({ status: 'ready', stage: 'handoff', repairs: 1, evidence: [{ ...check, exitCode: 0 }], preview: { path: 'index.html' } })
  expect(done.diff).toContain('Build 2')
  expect(done.diff).not.toContain('notes.txt')
  expect(f.prompts.some(p => p.includes('Edited by owner'))).toBe(true)
  expect(f.roles.slice(2)).toEqual(['builder', 'verifier', 'builder', 'verifier', 'reviewer', 'reviewer', 'reviewer', 'reviewer'])
  expect(await Bun.file(join(f.dir, 'index.html')).exists()).toBe(false)
  await f.act('discuss', { text: 'Where is the control?' }); await f.wait()
  expect(f.current().conversation.at(-1)?.answer).toContain('index.html')
  f.roles.forEach((role, i) => expect(f.prompts[i]).toStartWith(`You are the Darius Immortals ${role}.`))
  const fields = { reviewId: done.reviewId, destinationState: done.destinationState }
  await expect(f.act('apply', { ...fields, reviewId: '0'.repeat(64) })).rejects.toThrow(/changed/i)
  await f.act('apply', fields); await f.wait()
  expect(f.current().status).toBe('applied')
  expect(await Bun.file(join(f.dir, 'index.html')).text()).toContain('Build 2')
  expect(await Bun.file(join(f.dir, 'notes.txt')).text()).toBe('before')
  await expect(f.act('apply', fields)).rejects.toThrow()
}), 25_000)

test('A verifier’s prose cannot replace an actual check', () => fixture({ missing: true }, async f => {
  expect(await f.build()).toMatchObject({ status: 'blocked', evidence: [] })
  expect(f.roles).not.toContain('reviewer')
}), 20_000)

test('A malformed brief can be drafted again without typing a new request', () => {
  const options = { invalidPlan: true }
  return fixture(options, async f => {
    const failed = await f.draft()
    expect(failed).toMatchObject({ status: 'blocked', continuation: 'plan', retryWorker: 'planner' })
    expect(failed.cases).toHaveLength(2)
    expect(failed.message).toMatch(/planner/i)
    options.invalidPlan = false
    await f.act('continue')
    expect(await f.wait()).toMatchObject({ status: 'ready', stage: 'brief', brief })
    expect(f.roles.filter(role => role === 'scout')).toHaveLength(1)
    expect(f.workspaces).toHaveLength(0)
  })
})

test('Progress accepts only fixed worker roles, counts and safe labels, not arguments or raw output', () => fixture({}, async f => {
  const run = await f.draft()
  const valid = { state: 'active', at: 421, actions: 2, event: 'tool', tool: 'ReadFile' }
  const parse = (progress: unknown) => parseFactoryRun({ ...run, progress })
  expect(parse({ planner: valid })).toBeDefined()
  for (const patch of [{ actions: -1 }, { at: Infinity }, { event: 'Approve' }, { tool: 'user-controlled' }, { arguments: 'private' }, { state: 'injected' }]) {
    expect(parse({ scout: { ...valid, ...patch } })).toBeUndefined()
  }
  expect(parse({ other: valid })).toBeUndefined()
  expect(parse([])).toBeUndefined()
}))

test('Live worker activity outlives the log, never counts polling or leaks model data, and settles independently', async () => {
  const plannerEvents: DaemonEvent[] = [
    { type: 'think_part', payload: { think: 'private thinking' } },
    { type: 'tool_call', payload: { name: 'untrusted_name', arguments: 'private argument' } },
    ...Array.from({ length: 77 }, () => ({ type: 'tool_call', payload: { name: 'ReadFile', arguments: 'private path' } })),
    { type: 'tool_result', payload: { permitted: true, name: 'ReadFile', result: 'Error: private content' } },
  ]
  const options = { holdPlanner: true, plannerEvents }
  await fixture(options, async f => {
    await f.act('draft', { text: 'Add a button' })
    await waitUntil(() => !!f.current().cases, 1500)
    const live = f.current()
    expect(live.progress).toMatchObject({ scout: { state: 'done', actions: 0 },
      planner: { state: 'active', actions: 77, event: 'toolError', tool: 'ReadFile' } })
    expect(live.activity.length).toBeLessThanOrEqual(64)
    expect(JSON.stringify(live)).not.toMatch(/private|untrusted_name/)
    expect(parseFactoryRun(live)).toEqual(live)
    await f.act('status')
    expect(f.current()).toEqual(live)
    await f.act('pause')
    expect((await f.wait()).progress).toEqual(live.progress)
    options.holdPlanner = false; options.plannerEvents = []
    await f.act('resume')
    const ready = await f.wait()
    expect(ready.progress?.scout).toEqual(live.progress?.scout)
    expect(ready.progress?.planner).toMatchObject({ state: 'done', actions: 0 })
    await f.act('discuss', { text: 'What did you find?' })
    expect((await f.wait()).progress).toEqual(ready.progress)
  })
})

test('A refused tool is feedback for the worker. It does not end the job or leak the refusal', () => fixture({
  plannerEvents: [{ type: 'tool_call', payload: { name: 'ListDir' } },
    { type: 'tool_result', payload: { name: 'ListDir', permitted: false, result: 'private denial' } }],
}, async f => {
  const ready = await f.draft()
  expect(ready).toMatchObject({ status: 'ready', brief })
  expect(JSON.stringify(ready)).not.toContain('private denial')
}))

test('A worker that keeps failing is tried again before the job stops, and its peer’s result is kept', () => fixture({ failPlanner: true }, async f => {
  const failed = await f.draft()
  expect(failed).toMatchObject({ status: 'blocked', continuation: 'plan', retryWorker: 'planner', progress: { scout: { state: 'done' }, planner: { state: 'failed' } } })
  expect(f.roles.filter(role => role === 'planner')).toHaveLength(3)
  expect(JSON.stringify(failed)).not.toContain('private provider')
}))

test('An expired sign-in is named once and can be retried after signing in', () => {
  const options: Options = { modelError: 'Client claude-code: Failed to authenticate: OAuth session expired and could not be refreshed private-detail' }
  return fixture(options, async f => {
    const failed = await f.draft()
    expect(failed).toMatchObject({ status: 'blocked', stage: 'brief', continuation: 'plan' })
    expect(failed.message).toBe('The provider rejected your sign-in for the selected model. Sign in again in Settings, then retry.')
    expect(JSON.stringify(failed)).not.toContain('private-detail')
    delete options.modelError
    await f.act('continue')
    expect(await f.wait()).toMatchObject({ status: 'ready', brief })
  })
})

test('A failed brief saved without a checkpoint is drafted again from the same request', () => {
  const options: Options = { modelError: 'arbitrary private provider response' }
  return fixture(options, async f => {
    await f.draft()
    const saved = f.session.extra.factory_v1 as { run: Record<string, unknown> }
    delete saved.run.continuation; delete saved.run.progress
    delete options.modelError
    await f.act('revise', { text: 'Try the same request again. Nothing about it has changed.' })
    expect(await f.wait()).toMatchObject({ status: 'ready', stage: 'brief', brief, request: 'Add a button' })
  })
})

test('Known model failures get a next step; unknown provider text is never repeated', () => {
  expect(factoryFailure('Failed to authenticate: OAuth session expired', 'claude-code/opus')).toContain('claude auth login')
  expect(factoryFailure('401 unauthorized', 'gpt')).toContain('Settings')
  expect(factoryFailure("You've hit your usage limit", 'claude-code/opus')).toContain('usage limit')
  expect(factoryFailure('503 service unavailable', 'gpt')).toContain('connection')
  for (const detail of ['arbitrary private provider response', '', undefined]) expect(factoryFailure(detail, 'gpt')).toBeUndefined()
})

test('An unsupported command stays editable and cannot reach a builder until corrected', () => fixture({ planCommand: 'cd cache && bun test' }, async f => {
  const draft = await f.draft()
  expect(draft.progress?.planner?.state).toBe('needsEdit')
  expect(draft).toMatchObject({ stage: 'brief', status: 'ready', proposal: { ...brief, checks: [{ ...check, command: 'cd cache && bun test' }] } })
  expect(draft.message).toMatch(/check 1/i)
  expect(draft.brief).toBeUndefined()
  expect(draft.cases).toHaveLength(2)
  expect(parseFactoryRun(draft)).toEqual(draft)
  await expect(f.act('start', { brief: draft.proposal })).rejects.toThrow(/check 1/i)
  await f.act('discuss', { text: 'How can I check this?' })
  expect((await f.wait()).proposal).toEqual(draft.proposal)
  await f.act('stop'); await f.act('editChecks')
  expect(f.current().proposal).toEqual(draft.proposal)
  expect(f.workspaces).toHaveLength(0)
  await f.act('start', { brief })
  const done = await f.wait()
  expect(done).toMatchObject({ status: 'ready', stage: 'handoff', brief })
  expect(done.proposal).toBeUndefined()
  expect(done.retryWorker).toBeUndefined()
  // It was told what was wrong with the command before the owner had to look at it.
  expect(f.roles.filter(role => role === 'planner')).toHaveLength(3)
  expect(f.prompts.filter((_, i) => f.roles[i] === 'planner').at(-1)).toMatch(/could not be used: Use a supported command/)
}), 20_000)

test('Retry planner keeps good cases, even after an interrupted replacement', () => {
  const options = { planCommand: 'cd app && swift test', failPlanner: false, scout: 'invalid' }
  return fixture(options, async f => {
    const failed = await f.draft()
    expect(failed).toMatchObject({ status: 'blocked', retryWorker: 'scout', proposal: { outcome: brief.outcome } })
    options.scout = JSON.stringify({ success: 'Open', negative: 'Reject invalid' })
    await f.act('continue')
    const editable = await f.wait()
    expect(editable).toMatchObject({ status: 'ready', proposal: failed.proposal })
    expect(f.roles.filter(role => role === 'planner')).toHaveLength(3)
    options.failPlanner = true
    await f.act('continue')
    const interrupted = await f.wait()
    expect(interrupted).toMatchObject({ status: 'ready', proposal: failed.proposal, cases: editable.cases })
    expect(interrupted.message).toMatch(/planner/i)
    expect(interrupted.message).not.toContain('private provider')
    options.failPlanner = false; options.planCommand = check.command
    await f.act('continue')
    expect(await f.wait()).toMatchObject({ status: 'ready', brief, cases: editable.cases })
    expect(f.roles.filter(role => role === 'scout')).toHaveLength(4)
    await expect(f.act('continue')).rejects.toThrow()
  })
})

test('A paused draft resumes only the unsettled worker and a revision cannot inherit old cases', () => {
  const options = { holdPlanner: true, invalidPlan: false, scout: JSON.stringify({ success: 'Open', negative: 'Reject invalid' }) }
  return fixture(options, async f => {
    await f.act('draft', { text: 'Add a button' })
    await waitUntil(() => f.current().cases?.length === 2, 1500)
    await f.act('pause'); expect((await f.wait()).status).toBe('paused')
    options.holdPlanner = false; options.invalidPlan = true
    await f.act('resume')
    expect(await f.wait()).toMatchObject({ status: 'blocked', retryWorker: 'planner' })
    expect(f.roles.filter(role => role === 'scout')).toHaveLength(1)
    options.invalidPlan = false; options.scout = 'bad'
    await f.act('revise', { text: 'Also handle refunds' })
    expect(await f.wait()).toMatchObject({ status: 'blocked', retryWorker: 'scout', brief })
    expect(f.current().cases).toBeUndefined()
    // One good scout, then three unusable tries. Two paused or unusable planners' worth, then a good one.
    expect(f.roles.filter(role => role === 'scout')).toHaveLength(4)
    expect(f.roles.filter(role => role === 'planner')).toHaveLength(5)
  })
})

test('A check that did not start is tried again on its own, preserving earlier evidence on the same patch', () => fixture({ skipCheckOnce: 2 }, async f => {
  await f.draft()
  const checks = [check, { description: 'Check focus', command: 'bun test focus.test.ts' }]
  await f.act('start', { brief: { ...brief, checks } })
  expect(await f.wait()).toMatchObject({ stage: 'handoff', status: 'ready' })
  expect(f.roles.filter(role => role === 'verifier')).toHaveLength(3)
  expect(f.workspaces).toHaveLength(1)
}), 15_000)

test('Live changes and old stopped checkouts can be inspected without resuming, running checks or applying', () => fixture({ stallAfterWrite: true }, async f => {
  await f.draft(); await f.act('start', { brief })
  await waitUntil(() => !!f.current().diff, 4500)
  expect(f.current()).toMatchObject({ stage: 'build', status: 'running' })
  expect(f.current().progress?.builder?.state).toBe('active')
  expect(f.current().progress?.scout).toBeUndefined()
  await f.act('stop'); const stopped = await f.wait()
  expect(stopped.diff).toContain('Build 1')
  expect(stopped.reviewId).toBeUndefined()
  const { diff: _diff, ...legacy } = stopped
  const saved = f.session.extra.factory_v1
  if (!saved || typeof saved !== 'object') throw new Error('Missing checkpoint')
  f.session.extra.factory_v1 = structuredClone({ ...saved, run: legacy })
  const roles = [...f.roles]
  await f.act('inspect'); const inspected = await f.wait()
  expect(inspected.status).toBe('stopped')
  expect(inspected.diff).toBe(stopped.diff)
  expect(inspected.destinationState).toBeUndefined()
  await expect(f.act('apply')).rejects.toThrow()
  await expect(f.act('continue')).rejects.toThrow()
  await f.act('editChecks')
  expect(f.current()).toMatchObject({ status: 'ready', stage: 'brief', brief, workspaceId: stopped.workspaceId })
  expect(f.roles).toEqual(roles)
  expect(await Bun.file(join(f.dir, 'index.html')).exists()).toBe(false)
}), 15_000)

const large = 'first line\n' + 'a real source line\n'.repeat(7_500) + 'last line\n'
test('A large text patch is reviewed in order and applied in full', () => fixture({ content: large }, async f => {
  const done = await f.build()
  expect(done.status).toBe('ready')
  const requests = f.prompts.filter((_, i) => f.roles[i] === 'reviewer')
  expect(requests.length).toBeGreaterThan(2)
  if (!done.diff) throw new Error('Missing reviewed patch')
  const inputs = requests.map(p => JSON.parse(p.slice(p.lastIndexOf('\n') + 1)))
  for (const specialist of ['code', 'ui', 'ux', 'final']) {
    const reviewed = inputs.filter(input => input.specialist === specialist)
    expect(reviewed.length).toBeGreaterThan(2)
    expect(reviewed.map(input => input.patch).join('') === done.diff).toBe(true)
  }
  await f.act('apply', { reviewId: done.reviewId, destinationState: done.destinationState })
  expect((await f.wait()).status).toBe('applied')
  expect(await Bun.file(join(f.dir, 'index.html')).text()).toBe(large)
}), 20_000)

test('A later negative review blocks the whole patch', () => fixture({ content: large, rejectPart: 2 }, async f => {
  const done = await f.build()
  expect(done).toMatchObject({ status: 'blocked', continuation: 'repair', repairs: 2 })
  expect(done.review).toContain('Missing keyboard support')
  expect(done.destinationState).toBeUndefined()
  expect(f.roles.filter(r => r === 'reviewer').length).toBeGreaterThanOrEqual(6)
}), 25_000)

test('Reopening and revising a job preserve repairs in Insights but rerun preflight for the new brief', () => fixture({ checks: [1, 1, 1, 0] }, async f => {
  const blocked = await f.build()
  expect(blocked).toMatchObject({ status: 'blocked', repairs: 2 })
  await f.act('editChecks')
  expect(f.current().repairs).toBe(2)
  await f.act('start', { brief: { ...brief, checks: [{ ...check, command: 'bun run test' }] } })
  const missing = await f.wait()
  expect(missing).toMatchObject({ stage: 'brief', status: 'ready', repairs: 2 })
  expect(missing.message).toContain('package.json')
  expect(f.workspaces).toHaveLength(3)
  await f.act('start', { brief })
  expect(await f.wait()).toMatchObject({ stage: 'handoff', status: 'ready', repairs: 2 })
  await f.act('revise', { text: 'Move the button' })
  const revised = await f.wait()
  expect(revised).toMatchObject({ stage: 'brief', id: blocked.id, repairs: 2 })
  const rows = await factoryWorkspaceRows(f.runtime, f.dir)
  expect(rows).toMatchObject([{ reviewsDone: 0, reviewsTotal: 0, repairs: 2 }])
  expect(factoryMetrics(rows)).toMatchObject({ jobs: 1, handoffs: 1, firstPass: 0, repairs: 2 })
}), 25_000)

test('Open is opt-in from draft, survives pause and revision, and passes 400 calls and eight repairs', () => {
  const options = { charges: 401, stall: true, checks: [...Array<number>(9).fill(1), 0] }
  return fixture(options, async f => {
    await expect(f.act('draft', { text: 'Add a button', window: 'unlimited' })).rejects.toThrow()
    expect(f.roles).toEqual([])
    await f.act('draft', { text: 'Add a button', window: 'open' })
    expect(await f.wait()).toMatchObject({ stage: 'brief', status: 'ready', window: 'open', brief })
    await f.act('start', { brief })
    await waitUntil(() => f.workspaces.length === 1, 4000)
    await f.act('pause')
    expect(await f.wait()).toMatchObject({ status: 'paused', window: 'open', workflow: { window: 'open' } })
    const saved = f.session.extra.factory_v1
    if (!saved || typeof saved !== 'object') throw new Error('Missing checkpoint')
    expect(saved).toMatchObject({ remainingMs: null, remainingCalls: null, repairsLeft: null })
    f.session.extra.factory_v1 = { ...saved, remainingMs: 123 }
    expect(f.current).toThrow(/checkpoint/)
    f.session.extra.factory_v1 = structuredClone(saved)
    options.stall = false
    await f.act('resume')
    const done = await f.wait()
    expect(done).toMatchObject({ stage: 'handoff', status: 'ready', window: 'open', repairs: 9 })
    expect(parseFactoryRun(done)).toEqual(done)
    expect(done.rounds).toHaveLength(10)
    expect(await Bun.file(join(f.dir, 'index.html')).exists()).toBeFalse()
    await f.act('revise', { text: 'Also support refunds' })
    expect(await f.wait()).toMatchObject({ stage: 'brief', status: 'ready', window: 'open', repairs: 9 })
    await f.act('start', { brief, window: 'standard' })
    expect(await f.wait()).toMatchObject({ status: 'blocked', continuation: 'budget', window: 'standard' })
    await f.act('continue', { window: 'open' })
    expect(await f.wait()).toMatchObject({ stage: 'handoff', status: 'ready', window: 'open', workflow: { window: 'standard' } })
  })
}, 30_000)

test('No default opt-in, and an open run never overrides an enclosing call budget', async () => {
  await fixture({ charges: 51 }, async f => {
    expect(await f.draft()).toMatchObject({ status: 'blocked', continuation: 'budget' })
    await f.act('continue', { window: 'open' })
    expect(await f.wait()).toMatchObject({ status: 'ready', window: 'open' })
    expect(f.roles).toHaveLength(3)
  })
  const parent = new ModelCallBudget(1)
  await fixture({ charges: 1 }, async f => {
    await withModelCallBudget(parent, () => f.act('draft', { text: 'Add a button', window: 'open' }))
    expect(await f.wait()).toMatchObject({ status: 'blocked', window: 'open' })
    expect(parent.used).toBe(1)
    expect(parent.exhausted).toBeTrue()
  })
})

test('Only explicit continuation renews a spent window and keeps the repair reason', () => {
  const options = { reject: true }
  return fixture(options, async f => {
    const blocked = await f.build()
    expect(blocked).toMatchObject({ status: 'blocked', continuation: 'repair', repairs: 2 })
    options.reject = false
    await expect(f.act('continue', { window: 'infinite' })).rejects.toThrow()
    await f.act('continue', { window: 'extended' })
    expect(await f.wait()).toMatchObject({ stage: 'handoff', status: 'ready', workspaceId: blocked.workspaceId, repairs: 3, window: 'extended' })
    expect(f.prompts.filter((_, i) => f.roles[i] === 'builder').at(-1)).toContain('Missing keyboard support')
    expect(f.current().continuation).toBeUndefined()
    expect(f.roles.filter(r => r === 'planner')).toHaveLength(1)
    await expect(f.act('continue')).rejects.toThrow()
  })
}, 25_000)

test('The longer work window survives a pause. Resume never replenishes an exhausted window', () => fixture({ stall: true }, async f => {
  await f.draft()
  await expect(f.act('start', { brief, window: 2 })).rejects.toThrow()
  await f.act('start', { brief, window: 'extended' }); await waitUntil(() => f.workspaces.length === 1)
  await f.act('pause'); expect(await f.wait()).toMatchObject({ window: 'extended', status: 'paused' })
  const saved = f.session.extra.factory_v1
  if (!saved || typeof saved !== 'object') throw new Error('Missing checkpoint')
  expect(saved).toMatchObject({ remainingCalls: 400 })
  f.session.extra.factory_v1 = structuredClone({ ...saved, remainingCalls: 0 })
  await f.act('resume'); expect(await f.wait()).toMatchObject({ status: 'blocked', continuation: 'budget' })
  expect(f.workspaces.length).toBe(1)
  await f.act('continue'); await waitUntil(() => f.workspaces.length === 2)
  await f.act('stop'); await f.wait()
  expect(f.workspaces[0]).toBe(f.workspaces[1])
}), 20_000)

test('Retry review never repeats checks; drift invalidates verified work', async () => {
  for (const drift of [false, true]) {
    const options = { malformedReview: true }
    await fixture(options, async f => {
      const blocked = await f.build()
      expect(blocked).toMatchObject({ status: 'blocked', continuation: 'review' })
      if (drift) await Bun.write(join(f.workspaces[0]!, 'index.html'), 'unverified')
      options.malformedReview = false
      await f.act('continue'); const done = await f.wait()
      expect(done.status).toBe('ready')
      // An altered checkout is verified from the start, never waved through on the old proof.
      expect(f.roles.filter(r => r === 'verifier')).toHaveLength(drift ? 2 : 1)
      // Three unclear answers from each of three specialists, then four clear ones.
      expect(f.roles.filter(r => r === 'reviewer')).toHaveLength(13)
      expect(done.diff?.includes('unverified')).toBe(drift)
    })
  }
}, 25_000)

test('Reject changed patch during review and never offer it to the owner', () => fixture({ mutateDuringReview: true }, async f => {
  expect(await f.build()).toMatchObject({ status: 'blocked' })
  expect(f.current().destinationState).toBeUndefined()
}), 20_000)

test('Two repair attempts at most, even after valid checks', () => fixture({ reject: true }, async f => {
  expect(await f.build()).toMatchObject({ status: 'blocked', repairs: 2, review: 'Missing keyboard support' })
  expect(f.roles.filter(r => r === 'builder')).toHaveLength(3)
  expect(f.roles.filter(r => r === 'verifier')).toHaveLength(3)
}), 25_000)

test('Pause and Stop cancel a live writer without automatic relaunch, owner Resume continues only the same worktree', () => fixture({ stall: true }, async f => {
  await f.draft(); await f.act('start', { brief }); await waitUntil(() => f.workspaces.length === 1)
  await f.act('pause'); expect((await f.wait()).status).toBe('paused')
  await f.act('resume'); await waitUntil(() => f.workspaces.length === 2)
  await f.act('stop'); expect((await f.wait()).status).toBe('stopped')
  expect(f.current().diff).toBe('')
  expect(f.workspaces[0]).toBe(f.workspaces[1]); expect(f.roles).not.toContain('verifier')
  await expect(f.act('resume')).rejects.toThrow()
}), 20_000)

test('Destination drift preserves the owner’s edit and a revision starts from that new baseline', () => fixture({}, async f => {
  const done = await f.build()
  expect(done.title).toBe(brief.outcome)
  f.session.metadata.title = 'Renamed by owner'
  await Bun.write(join(f.dir, 'index.html'), 'concurrent edit')
  await f.act('apply', { reviewId: done.reviewId, destinationState: done.destinationState })
  expect((await f.wait()).status).toBe('blocked')
  expect(await Bun.file(join(f.dir, 'index.html')).text()).toBe('concurrent edit')
  await f.act('revise', { text: 'Keep my latest edit and add the button below it' })
  const revised = await f.wait()
  expect(revised).toMatchObject({ stage: 'brief', status: 'ready' })
  expect(revised.title).toBe(done.title)
  expect(f.session.metadata.title).toBe('Renamed by owner')
  expect(revised.workspaceId).toBeUndefined()
  expect(revised.diff).toBeUndefined()
  expect(revised.review).toBeUndefined()
  expect(f.workspaces).toHaveLength(1)
  await f.act('start', { brief })
  const second = await f.wait()
  expect(second).toMatchObject({ stage: 'handoff', status: 'ready' })
  expect(second.workspaceId).not.toBe(done.workspaceId)
  expect(second.diff).toContain('concurrent edit')
  await expect(f.act('apply', { reviewId: done.reviewId, destinationState: done.destinationState })).rejects.toThrow(/changed/i)
  await f.act('apply', { reviewId: second.reviewId, destinationState: second.destinationState })
  expect((await f.wait()).status).toBe('applied')
  expect(await Bun.file(join(f.dir, 'index.html')).text()).toBe('concurrent edit\n<button>Build 2</button>\n')
}), 20_000)

test('losing a discussion worker never invalidates a verified handoff or replays work', () => fixture({ stallDiscussion: true }, async f => {
  const done = await f.build()
  await f.act('discuss', { text: 'What did you test?' })
  await waitUntil(() => f.roles.includes('discussion'))
  expect(f.current().status).toBe('running')
  const restored = new FactoryPipeline(f.runtime)
  try {
    const saved = structuredClone(f.session.extra)
    expect(restored.snapshot({ ...f.session, extra: saved })).toEqual(done)
    expect(f.roles.filter(role => role === 'discussion')).toHaveLength(1)
    expect(f.workspaces).toHaveLength(1)
  } finally { await restored.close(); await f.act('stop'); await f.wait() }
  expect(f.current()).toMatchObject({ stage: 'handoff', status: 'ready', reviewId: done.reviewId, destinationState: done.destinationState })
}), 20_000)

for (const kind of ['check', 'review'] as const) test(`paused repair retains ${kind} feedback but verifies the new patch independently`, () => fixture({
  stallRepair: true, checks: kind === 'check' ? [1, 0] : [0, 0], rejectOnce: kind === 'review',
}, async f => {
  await f.draft(); await f.act('start', { brief })
  await waitUntil(() => f.workspaces.length === 2, 10_000)
  const feedback = kind === 'check' ? 'Keyboard scenario failed' : 'Missing keyboard support'
  expect(f.prompts.at(-1)).toContain(feedback)
  await f.act('pause')
  expect(await f.wait()).toMatchObject({ status: 'paused', repairs: 1 })
  f.session.extra = structuredClone(f.session.extra)
  await f.act('resume')
  const done = await f.wait()
  expect(f.prompts.filter((_, i) => f.roles[i] === 'builder').at(-1)).toContain(feedback)
  expect(done).toMatchObject({ status: 'ready', stage: 'handoff', repairs: 1, evidence: [{ exitCode: 0, output: '1 test executed' }] })
  expect(f.roles.filter(role => role === 'verifier')).toHaveLength(2)
  expect(f.prompts.at(-1)).not.toContain(feedback)
}), 20_000)

test('the read-only planner cannot claim an empty thread for a build it cannot execute', () => withTempGitRepo(async ({ dir }) => {
  let calls = 0
  const runner = new AgentTurnRunner({
    model: 'offline', agentDefinitions: BUILTIN_AGENTS,
    tools: ['ReadFile', 'WriteFile', 'FileEditTool', 'ApplyPatchTool', 'exec_command'].map(name => ({ type: 'function', function: { name, description: name, parameters: {} } })),
    llm: { async *stream() { calls++; yield { content: 'Unexpected model call' } } },
  })
  const runtime = new InMemoryDaemonRuntime(runner, { model: 'offline' }), pipeline = new FactoryPipeline(runtime)
  try {
    const owner = await runtime.openSession('read-only', 'planner', { cwd: dir })
    await expect(pipeline.handle(owner, { action: 'draft', text: 'Make a control' }, access)).rejects.toThrow(/preset.*write.*exec_command/i)
    expect(owner.turnCount).toBe(0)
    expect(owner.extra.factory_v1).toBeUndefined()
    expect(calls).toBe(0)
  } finally { await pipeline.close(); await runtime.shutdown() }
}))

test('Adopted early preflight flags an ignored local runner before approval, just as offline replay predicts', () => fixture({ planCommand: 'bun run test' }, async f => {
  const rows = ['one', 'two'].map(id => ({ id, sessionId: `job-${id}`, title: 'Previous job', stage: 'brief', status: 'ready',
    message: '', revision: 2, updatedAt: 10, repairs: 0, passed: 0, total: 1, reviewsDone: 0, reviewsTotal: 0, issues: ['runner'] } as const))
  const { preferences, proposals } = await factoryInsightAction(f.dir, rows, { action: 'insights' }, access.eligible)
  await factoryInsightAction(f.dir, rows, { action: 'preference', revision: preferences.revision,
    change: { kind: 'adopt', recipe: 'earlyPreflight', proposalId: proposals[0]!.id } }, access.eligible)
  await Bun.write(join(f.dir, 'package.json'), JSON.stringify({ scripts: { test: 'vitest run' } }))
  const draft = await f.draft()
  expect(draft.message).toMatch(/vitest/i)
  expect(draft.problemCheck).toBe(0)
  expect(draft.workspaceId).toBeUndefined(); expect(draft.issues).toContain('runner')
  await f.act('start', { brief: draft.brief })
  const checked = await f.wait()
  expect(checked.message).toBe(draft.message); expect(checked.workflow?.earlyPreflight).toBeTrue()
  await f.act('replay', { confirm: true })
  expect((await f.wait()).comparison?.candidate.detected).toEqual([0])
  expect(f.roles.toSorted()).toEqual(['planner', 'planner', 'scout'])
}), 15_000)

test('a project whose test runner is not installed returns an editable brief instead of spending repair attempts', () => fixture({}, async f => {
  await Bun.write(join(f.dir, 'package.json'), JSON.stringify({ scripts: { test: 'vitest run' } }))
  await f.draft()
  await f.act('start', { brief: { ...brief, checks: [{ ...check, command: 'bun run test' }] } })
  const retry = await f.wait()
  expect(retry).toMatchObject({ status: 'ready', stage: 'brief', repairs: 0, problemCheck: 0 })
  expect(retry.message).toMatch(/vitest/i)
  expect(f.roles).not.toContain('builder')
  await f.act('start', { brief })
  expect(await f.wait()).toMatchObject({ status: 'ready', stage: 'handoff' })
}), 20_000)

test('closing the window pauses the job and the next window resumes it in the same checkout', () => {
  const options: Options = { stall: true }
  return fixture(options, async f => {
    let open = true
    const first = { ...access, eligible: () => open }
    await f.draft()
    const ready = f.current()
    await f.pipeline.handle(f.session, { action: 'start', brief, id: ready.id, revision: ready.revision }, first)
    await waitUntil(() => f.workspaces.length === 1)
    open = false
    const paused = await f.wait()
    expect(paused).toMatchObject({ stage: 'build', status: 'paused', interrupted: true, message: 'Paused while Xerxes was closed' })
    expect(paused.issues).toEqual([])
    expect(parseFactoryRun(paused)).toEqual(paused)
    expect(parseFactoryRun({ ...paused, status: 'blocked' })).toBeUndefined()
    // A closed window can never restart it.
    await expect(f.pipeline.handle(f.session, { action: 'resume', id: paused.id, revision: paused.revision }, first)).rejects.toThrow('private local Desktop')
    options.stall = false
    expect((await f.act('resume')).interrupted).toBeUndefined()
    expect(await f.wait()).toMatchObject({ stage: 'handoff', status: 'ready' })
    expect(new Set(f.workspaces).size).toBe(1)
  })
})

test('closing the window while planning keeps the finished scout; stop and a model change are not resumable', () => fixture({ holdPlanner: true }, async f => {
  let open = true
  await f.pipeline.handle(f.session, { action: 'draft', text: 'Add a button' }, { ...access, eligible: () => open })
  await waitUntil(() => f.current().cases?.length === 2)
  open = false
  expect(await f.wait()).toMatchObject({ stage: 'brief', status: 'paused', interrupted: true })
  await f.act('resume')
  await waitUntil(() => f.roles.filter(r => r === 'planner').length === 2)
  expect(f.roles.filter(r => r === 'scout')).toHaveLength(1)
  f.session.model = 'another-model'
  const changed = await f.wait()
  expect(changed.status).toBe('blocked')
  expect(changed.interrupted).toBeUndefined()
}))

test('a missing project folder stops a draft or build before any model call, and Stop still works', () => fixture({}, async f => {
  const away = `${f.dir}-away`
  await rename(f.dir, away)
  try {
    await expect(f.act('draft', { text: 'Add a button' })).rejects.toThrow(`project folder is missing: ${f.dir}`)
    expect(f.roles).toEqual([])
    await rename(away, f.dir)
    const { status } = await f.draft()
    expect(status).toBe('ready')
    const before = f.roles.length
    await rename(f.dir, away)
    await expect(f.act('start', { brief })).rejects.toThrow('project folder is missing')
    expect(f.roles).toHaveLength(before)
    expect(f.current().status).toBe('ready')
    expect((await f.act('stop')).status).toBe('stopped')
  } finally { await rename(away, f.dir).catch(() => {}) }
}))

test('a check refused a local port asks the owner instead of repairing, and works once allowed', () => fixture({ checks: [1, 0], refusal: 'listen EPERM: operation not permitted 127.0.0.1:0' }, async f => {
  await f.draft(); await f.act('start', { brief })
  const blocked = await f.wait()
  expect(blocked).toMatchObject({ status: 'blocked', repairs: 0, message: expect.stringContaining('port on this computer') })
  expect(blocked.workflow).not.toHaveProperty('localAccess')
  expect(blocked).toMatchObject({ continuation: 'verify', ask: { kind: 'localAccess' } })
  expect(f.workspaces).toHaveLength(1)
  await f.act('editChecks')
  await expect(f.act('start', { brief, localAccess: 'yes' })).rejects.toThrow()
  await f.act('start', { brief, localAccess: true })
  const done = await f.wait()
  // First: Bun's matchers can replace the fields they compare.
  expect(parseFactoryRun(done)).toEqual(done)
  expect(done).toMatchObject({ status: 'ready', stage: 'handoff', workflow: { localAccess: true, version: expect.stringMatching(/\.local$/) } })
  expect(f.local).toEqual([false, true])
}))

test('allowing local ports in one click continues the same build from the refused check', () => fixture({ checks: [0, 1, 0], refusal: 'listen EPERM: operation not permitted 127.0.0.1:0' }, async f => {
  await f.draft()
  await f.act('start', { brief: { ...brief, checks: [check, { description: 'Serve', command: 'bun test test/serve.test.ts' }] } })
  const blocked = await f.wait()
  expect(blocked.ask).toEqual({ kind: 'localAccess' })
  expect(parseFactoryRun(blocked)).toEqual(blocked)
  await f.act('continue', { allow: true })
  const done = await f.wait()
  expect(done).toMatchObject({ status: 'ready', stage: 'handoff', repairs: 0, workflow: { localAccess: true } })
  expect(done.ask).toBeUndefined()
  expect(parseFactoryRun(done)).toEqual(done)
  expect(f.local).toEqual([false, false, true])
  expect(f.workspaces).toHaveLength(1)
}), 15_000)

test('a check that needs a port is found on the untouched project, before the builder spends anything', () => fixture({ baseline: [[1, 'bind: Operation not permitted (os error 1)']] }, async f => {
  const blocked = await f.build()
  expect(blocked).toMatchObject({ stage: 'build', status: 'blocked', continuation: 'build', ask: { kind: 'localAccess' } })
  expect(f.workspaces).toHaveLength(0)
  await f.act('continue', { allow: true })
  expect(await f.wait()).toMatchObject({ status: 'ready', baseline: [{ command: check.command, exitCode: 1 }] })
  expect(f.prompts.filter((_, i) => f.roles[i] === 'builder')[0]).toContain('checksBeforeAnyChange')
}), 15_000)

test('a builder that needs a locked file asks for exactly that file, then continues from its own work', () => {
  const sessions: number[] = []
  return fixture({ builder: async (cwd, session, control) => {
    sessions.push(session)
    if (session === 1) {
      control.onRefused?.({ path: 'Cargo.toml', reason: 'locked' })
      await Bun.write(join(cwd, 'index.html'), '<button>half</button>')
      return 'Added the button.\nNEEDS FILE: Cargo.toml\nNEEDS FILE: src/free.ts\nNEEDS FILE: .env'
    }
    expect(control.edits).toEqual(['Cargo.toml', 'Cargo.lock'])
    expect(await Bun.file(join(cwd, 'index.html')).text()).toBe('<button>half</button>')
    await Bun.write(join(cwd, 'Cargo.toml'), '[package]\nname = "new"\n')
    return 'Finished'
  } }, async f => {
    await Bun.write(join(f.dir, 'Cargo.toml'), '[package]\nname = "old"\n')
    const blocked = await f.build()
    expect(blocked).toMatchObject({ stage: 'build', status: 'blocked', continuation: 'build', ask: { kind: 'files', files: ['Cargo.toml'] }, repairs: 0 })
    expect(blocked.message).toContain('Cargo.toml')
    expect(parseFactoryRun(blocked)).toEqual(blocked)
    await expect(f.act('continue', { allow: ['.env'] })).rejects.toThrow()
    await f.act('continue', { allow: true })
    const done = await f.wait()
    expect(done).toMatchObject({ stage: 'handoff', status: 'ready', summary: 'Finished', workspaceId: blocked.workspaceId })
    expect(done.brief?.edits).toEqual(['Cargo.toml'])
    expect(done.diff).toContain('+name = "new"')
    expect(sessions).toEqual([1, 2])
    expect(f.prompts.filter((_, i) => f.roles[i] === 'reviewer')[0]).toContain('otherwise locked files: Cargo.toml')
  })
}, 20_000)

test('a builder cut off again and again continues from its saved edits while it makes progress, and says so when it does not', async () => {
  await fixture({ builder: async (cwd, session) => {
    await Bun.write(join(cwd, 'index.html'), `<button>${session}</button>`)
    if (session < 6) throw new Error('socket hang up')
    return 'Done'
  } }, async f => {
    expect(await f.build()).toMatchObject({ stage: 'handoff', status: 'ready', repairs: 0 })
    expect(f.roles.filter(role => role === 'builder')).toHaveLength(6)
    expect(f.prompts.filter((_, i) => f.roles[i] === 'builder').at(-1)).toContain('Do not start over')
  })
  await fixture({ builder: async () => 'Nothing to do here' }, async f => {
    const idle = await f.build()
    expect(idle).toMatchObject({ stage: 'build', status: 'blocked', continuation: 'build' })
    expect(idle.message).toContain('Nothing to do here')
    expect(f.roles.filter(role => role === 'builder')).toHaveLength(3)
  })
}, 30_000)

test('one repair gets every failed check, not only the first', () => fixture({ checks: [1, 1, 0, 0] }, async f => {
  await f.draft()
  await f.act('start', { brief: { ...brief, checks: [check, { description: 'Second', command: 'bun test test/second.test.ts' }] } })
  expect(await f.wait()).toMatchObject({ stage: 'handoff', status: 'ready', repairs: 1 })
  const repair = f.prompts.filter((_, i) => f.roles[i] === 'builder').at(-1)
  expect(repair).toContain('test/control.test.ts","description":"Exercise control","exitCode":1')
  expect(repair).toContain('test/second.test.ts","description":"Second","exitCode":1')
}), 20_000)

test('the same failure over and over changes the approach, then stops with a way to keep trying', () => fixture({ checks: Array<number>(40).fill(1) }, async f => {
  await f.act('draft', { text: 'Add a button', window: 'open' }); await f.wait()
  await f.act('start', { brief })
  const stopped = await waitLong(f)
  expect(stopped).toMatchObject({ status: 'blocked', continuation: 'repair' })
  expect(stopped.message).toMatch(/same problem came back 12 times/)
  const prompts = f.prompts.filter((_, i) => f.roles[i] === 'builder')
  expect(prompts[2]).not.toContain('different way'); expect(prompts[3]).toContain('different way')
  f.options.checks = [0]
  await f.act('continue')
  expect(await waitLong(f)).toMatchObject({ stage: 'handoff', status: 'ready' })
}), 40_000)

test('a restart in the middle of a build only pauses it, and the next window continues in the same copy', () => fixture({ stallAfterWrite: true }, async f => {
  await f.draft(); await f.act('start', { brief })
  await waitUntil(() => !!f.current().diff, 4500)
  const saved = structuredClone(f.session.extra)
  await f.act('stop'); await f.wait()
  // What a new daemon process finds on disk.
  f.session.extra = saved
  const cold = new FactoryPipeline(f.runtime, { retryDelay: () => 0 })
  try {
    const restored = cold.snapshot(f.session)
    expect(restored).toMatchObject({ stage: 'build', status: 'paused', interrupted: true })
    expect(parseFactoryRun(restored)).toEqual(restored)
    f.options.stallAfterWrite = false
    await cold.handle(f.session, { action: 'resume', id: restored?.id, revision: restored?.revision }, access)
    await waitUntil(() => !cold.busy(f.session.id), 12_000)
    expect(cold.snapshot(f.session)).toMatchObject({ stage: 'handoff', status: 'ready', workspaceId: restored?.workspaceId })
  } finally { await cold.close() }
}), 20_000)

test('another model can take over a blocked build', () => {
  const options: Options = { modelError: "You've hit your usage limit" }
  return fixture(options, async f => {
    delete options.modelError; await f.draft(); options.modelError = "You've hit your usage limit"
    await f.act('start', { brief })
    const blocked = await f.wait()
    expect(blocked).toMatchObject({ status: 'blocked', continuation: 'build', model: 'offline' })
    expect(blocked.message).toContain('choose another model')
    expect(f.roles.filter(role => role === 'builder')).toHaveLength(1)
    delete options.modelError
    f.session.metadata.provider_profile = 'spare'
    await f.act('continue')
    const done = await f.wait()
    expect(done).toMatchObject({ stage: 'handoff', status: 'ready' })
    expect(parseFactoryRun(done)).toEqual(done)
    f.session.interactionMode = 'plan'
    await expect(f.act('revise', { text: 'More' })).rejects.toThrow('original project and mode')
  })
}, 20_000)

test('when Apply no longer fits, one click rebuilds from the current files and keeps both edits', () => fixture({ content: `<button>New</button>\n${'keep\n'.repeat(20)}end\n` }, async f => {
  const path = join(f.dir, 'index.html')
  await Bun.write(path, `old\n${'keep\n'.repeat(20)}end\n`)
  const done = await f.build()
  await Bun.write(path, `old\n${'keep\n'.repeat(20)}owner\n`)
  await f.act('apply', { reviewId: done.reviewId, destinationState: done.destinationState })
  const blocked = await f.wait()
  expect(blocked).toMatchObject({ stage: 'handoff', status: 'blocked', stale: true })
  expect(parseFactoryRun(blocked)).toEqual(blocked)
  await f.act('rebuild')
  const again = await f.wait()
  expect(again).toMatchObject({ stage: 'handoff', status: 'ready' })
  expect(again.workspaceId).not.toBe(done.workspaceId)
  expect(f.roles.filter(role => role === 'builder')).toHaveLength(1)
  await f.act('apply', { reviewId: again.reviewId, destinationState: again.destinationState }); await f.wait()
  expect(await Bun.file(path).text()).toBe(`<button>New</button>\n${'keep\n'.repeat(20)}owner\n`)
}), 20_000)

test('a second reader corrects the brief once and leaves open questions to the owner', () => fixture({ critic: [{ problems: ['The checks need a manifest entry'], questions: ['Which screen?'] }] }, async f => {
  const ready = await f.draft()
  expect(ready).toMatchObject({ status: 'ready', brief, concerns: ['Which screen?'] })
  expect(parseFactoryRun(ready)).toEqual(ready)
  expect(f.roles.filter(role => role === 'planner')).toHaveLength(2)
  expect(f.prompts.filter((_, i) => f.roles[i] === 'planner').at(-1)).toContain('The checks need a manifest entry')
  expect(f.extras).toEqual(['critic'])
}))

test('a question the corrected brief already settles is not put to the owner', () => {
  const answer = (extra: object) => JSON.stringify({ ...brief, ...extra }), questions = ['Which screen?', 'Is the linter installed?']
  expect(correctedBrief(answer({ openQuestions: [1] }), questions)).toEqual({ brief, questions: ['Which screen?'] })
  expect(correctedBrief(answer({ openQuestions: [] }), questions).questions).toEqual([])
  for (const extra of [{}, { openQuestions: 'none' }, { openQuestions: ['1'] }]) expect(correctedBrief(answer(extra), questions)).toEqual({ brief, questions })
  expect(correctedBrief('no', questions)).toEqual({ questions })
})

test('a folder without Git or a first commit is refused before any model call', () => fixture({}, async f => {
  await rename(join(f.dir, '.git'), join(f.dir, '.gone'))
  await expect(f.act('draft', { text: 'Add a button' })).rejects.toThrow('git init')
  await Bun.$`git init -q`.cwd(f.dir).quiet()
  await expect(f.act('draft', { text: 'Add a button' })).rejects.toThrow('first commit')
  expect(f.roles).toEqual([]); expect(f.session.turnCount).toBe(0)
}))

async function waitLong(f: Awaited<ReturnType<typeof harness>>) { await waitUntil(() => !f.pipeline.busy(f.session.id), 30_000); return f.current() }

test('A rebuild that is interrupted keeps the finished change and brings it along afterwards', () => fixture({}, async f => {
  const ready = await f.build()
  await Bun.write(join(f.dir, 'index.html'), 'owner version')
  await f.act('apply', { reviewId: ready.reviewId, destinationState: ready.destinationState })
  expect(await f.wait()).toMatchObject({ status: 'blocked' })
  await f.act('rebuild')
  await waitUntil(() => f.current().workspaceId !== ready.workspaceId, 10_000)
  await f.act('pause')
  expect(await f.wait()).toMatchObject({ status: 'paused' })
  const seen = f.prompts.length
  await f.act('resume')
  expect(await f.wait()).toMatchObject({ status: 'ready', stage: 'handoff' })
  expect(f.prompts.slice(seen).find((_, i) => f.roles[seen + i] === 'builder')).toContain('Build 1')
}), 25_000)

test('A reviewer who rewords the same objection cannot keep a build going forever', () => {
  let n = 0
  return fixture({ review: async () => ({ approved: false, summary: `Missing keyboard support ${'again '.repeat(n++ % 9)}` }) }, async f => {
    await f.act('draft', { text: 'Add a button', window: 'open' }); await f.wait()
    await f.act('start', { brief, window: 'open' })
    await waitUntil(() => !f.pipeline.busy(f.session.id), 50_000)
    expect(f.current()).toMatchObject({ status: 'blocked', continuation: 'repair', repairs: 14 })
    expect(f.current().message).toContain('after 15 rounds')
  })
}, 60_000)

test('Taking back an unlocked file only restarts the work when the work touched it', async () => {
  const run = (path: string) => fixture({ builder: async cwd => { await Bun.write(join(cwd, path), '{"private":true}\n'); return 'Done' } }, async f => {
    await f.draft(); await f.act('start', { brief: { ...brief, edits: ['package.json'] } })
    const first = await f.wait()
    expect(first.status).toBe('ready')
    await f.act('revise', { text: 'Also make it blue' }); await f.wait()
    await f.act('start', { brief })
    const next = await f.wait()
    expect(next.workspaceId === first.workspaceId).toBe(path !== 'package.json')
  })
  await Promise.all([run('package.json'), run('index.html')])
}, 40_000)

test('A file Git ignores never decides a check', () => fixture({ builder: async cwd => {
  await Bun.write(join(cwd, '.gitignore'), 'generated/\n'); await Bun.write(join(cwd, 'generated/a.js'), ''); await Bun.write(join(cwd, 'index.html'), '<button>A</button>\n')
  return 'Done'
} }, async f => {
  const done = await f.build()
  expect(done.status).toBe('ready')
  expect(done.activity.join('\n')).toContain('Removed generated')
  expect(await Bun.file(join(f.workspaces[0]!, 'generated/a.js')).exists()).toBe(false)
}), 25_000)

test('An ignore rule the build adds never costs the owner an uncommitted file', () => fixture({ builder: async cwd => {
  await Bun.write(join(cwd, '.gitignore'), 'notes.txt\n'); await Bun.write(join(cwd, 'index.html'), '<button>A</button>\n')
  return 'Done'
} }, async f => {
  const ready = await f.build()
  expect(ready.status).toBe('ready')
  expect(ready.diff).not.toContain('notes.txt b/')
  await f.act('apply', { reviewId: ready.reviewId, destinationState: ready.destinationState })
  await f.wait()
  expect(await Bun.file(join(f.dir, '.gitignore')).exists()).toBe(true)
  expect(await Bun.file(join(f.dir, 'notes.txt')).text()).toBe('before')
}), 25_000)

test('Installing what a message asks for is enough to go on, also when the copy already exists', () => fixture({}, async f => {
  await Bun.write(join(f.dir, '.gitignore'), 'node_modules\n'); await Bun.write(join(f.dir, 'package.json'), '{"scripts":{"test":"vitest run"}}')
  expect((await f.build()).status).toBe('ready')
  await f.act('revise', { text: 'Use the test script' }); await f.wait()
  const next = { ...brief, checks: [{ ...check, command: 'bun run test' }] }
  await f.act('start', { brief: next })
  expect(await f.wait()).toMatchObject({ stage: 'brief', message: expect.stringContaining('vitest is missing') })
  await Bun.write(join(f.dir, 'node_modules/.bin/vitest'), '')
  await f.act('start', { brief: next })
  expect((await f.wait()).stage).not.toBe('brief')
}), 25_000)

test('the builder gets every word of a rejection that fits, and an even share of what does not', () => {
  const short = 'Fix a.ts', long = 'x'.repeat(5000)
  expect(combineFindings([{ summary: short }, { summary: long }, { summary: short }])).toBe(`${short}\n${long}`)
  const cut = combineFindings([{ summary: 'a'.repeat(9000) }, { summary: short }, { summary: 'b'.repeat(9000) }])
  expect(cut.length).toBeLessThanOrEqual(8000)
  expect(cut.length).toBeGreaterThan(7990)
  expect(cut.split('\n').map(text => text.endsWith('…'))).toEqual([true, false, true])
  return fixture({ rejectOnce: true, review: async (_role, attempt) => attempt === 1 ? { approved: false, summary: `${'why '.repeat(900)}the end` } : { approved: true, summary: 'Fine' } }, async f => {
    expect((await f.build()).status).toBe('ready')
    expect(f.prompts[f.roles.lastIndexOf('builder')]).toContain('the end')
  })
}, 25_000)

test('Nobody asks for a change in an approved file that Git ignores', () => fixture({}, async f => {
  await Bun.write(join(f.dir, '.gitignore'), 'Cargo.lock\n'); await Bun.write(join(f.dir, 'Cargo.toml'), '[package]\nname = "a"\n'); await Bun.write(join(f.dir, 'Cargo.lock'), 'version = 4\n')
  await f.draft(); await f.act('start', { brief: { ...brief, edits: ['Cargo.toml'] } })
  expect((await f.wait()).status).toBe('ready')
  for (const role of ['builder', 'reviewer']) expect(f.prompts[f.roles.indexOf(role)]).toContain("This project's Git ignores Cargo.lock,")
  expect(f.prompts[f.roles.indexOf('planner')]).not.toContain('Git ignores')
}), 25_000)
