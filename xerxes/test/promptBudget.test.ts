// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'

import { assembleContextLayers, layerDigests, readAssemblyProvenance, recordAssemblyProvenance } from '../src/context/assembly.js'
import { DEFAULT_PROMPT_BUDGETS, evaluateBudget, measureLayers } from '../src/context/promptBudget.js'
import type { DaemonEvent, DaemonSession } from '../src/daemon/runtime.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import type { CompletionRequest, LlmClient } from '../src/llms/client.js'
import { joinSystemSegments } from '../src/streaming/promptCaching.js'
import { withTempDir } from './support/tempWorkspace.js'

const sessionFor = (cwd: string, id = 'prompt-budget'): DaemonSession => ({
  activeTurnId: '', agentId: 'default', cancelRequested: false, cwd, extra: {}, id, interactionMode: 'code',
  sessionKey: id, lastActive: 0, messages: [], metadata: {}, model: 'gpt-4o', planMode: false, status: 'working',
  thinkingContent: [], toolExecutions: [], totalInputTokens: 0, totalOutputTokens: 0, turnCount: 0, workspace: cwd,
})

async function run(runner: AgentTurnRunner, session: DaemonSession, signal = new AbortController().signal): Promise<DaemonEvent[]> {
  const events: DaemonEvent[] = []
  for await (const e of runner.run(session, 'Continue with the original content.', signal)) events.push(e)
  return events
}

const budgetWarnings = (events: readonly DaemonEvent[]) => events.filter(e => e.type === 'notification' && e.payload.prompt_budget !== undefined)

describe('always-on prompt budget', () => {
  test('measures exact, untrimmed UTF-16 characters and chars/4 token estimates rounded up, including join separators', () => {
    const m = measureLayers([{ name: 'bootstrap', text: '  hi\n' }, { name: 'memory', text: '😀' }])
    expect(m.layers).toEqual([{ name: 'bootstrap', chars: 5, estimatedTokens: 2 }, { name: 'memory', chars: 2, estimatedTokens: 1 }])
    expect(m.total).toEqual({ chars: 9, estimatedTokens: 3 })
    expect(measureLayers([])).toEqual({ layers: [], total: { chars: 0, estimatedTokens: 0 } })
  })

  test('defaults report every overage with sizes, token caps and human reasons', () => {
    const names = ['bootstrap', 'tool_guidance', 'memory', 'deferred_catalog']
    const m = measureLayers(names.map(name => ({ name, text: 'x'.repeat((DEFAULT_PROMPT_BUDGETS.layers[name]! + 1) * 4) })))
    const report = evaluateBudget(m)
    expect(report).toMatchObject({ ok: false, total: m.total, layers: m.layers })
    expect(report.overages.map(o => o.layer).sort()).toEqual([...names, 'total'].sort())
    for (const o of report.overages) {
      expect(o.chars).toBeGreaterThan(o.budget * 4)
      expect(o.estimatedTokens).toBe(Math.ceil(o.chars / 4))
      expect(o.reason.length).toBeGreaterThan(30)
      expect(o.reason).toMatch(/[.!]$/)
    }
    expect(report.overages.find(o => o.layer === 'total')?.budget).toBe(24_000)
    expect(report.overages.find(o => o.layer === 'memory')?.reason).toContain('memory')
  })

  test('options override total and individual layer caps without losing defaults or measurements', () => {
    const m = measureLayers([{ name: 'bootstrap', text: 'x'.repeat(16) }, { name: 'custom_layer', text: 'y'.repeat(8) }, { name: 'memory', text: 'z'.repeat((DEFAULT_PROMPT_BUDGETS.layers.memory! + 1) * 4) }])
    const report = evaluateBudget(m, { total: 100_000, layers: { bootstrap: 3, custom_layer: 1 } })
    expect(report.overages.map(o => o.layer)).toEqual(['bootstrap', 'custom_layer', 'memory'])
    expect(report.overages[0]).toMatchObject({ chars: 16, estimatedTokens: 4, budget: 3 })
    expect(report.overages[1]?.reason).toContain('custom_layer')
    expect(report.total).toEqual(m.total)
  })

  test('custom layer names cannot inherit a non-string reason from the object prototype', () => {
    const report = evaluateBudget(measureLayers([{ name: 'toString', text: '12345678' }]), { layers: { toString: 1 } })
    expect(report.overages[0]?.reason).toContain('toString')
    expect(typeof report.overages[0]?.reason).toBe('string')
  })

  test('an exact cap is accepted, zero caps work, and invalid budgets fail explicitly', () => {
    const m = measureLayers([{ name: 'bootstrap', text: '1234' }])
    expect(evaluateBudget(m, { total: 1, layers: { bootstrap: 1 } })).toMatchObject({ ok: true, overages: [] })
    expect(evaluateBudget(m, { total: 0, layers: { bootstrap: 0 } }).overages).toHaveLength(2)
    for (const bad of [-1, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(() => evaluateBudget(m, { total: bad })).toThrow(RangeError)
      expect(() => evaluateBudget(m, { layers: { bootstrap: bad } })).toThrow(/bootstrap/)
    }
  })

  test('measuring and evaluating never trim, truncate or mutate assembled prompt content', () => {
    const text = `  ${'user content\n'.repeat(20_000)}終わり  `
    const segs = Object.freeze(assembleContextLayers({ bootstrap: text, agentPrompt: 'persona', toolGuidance: '', modeHint: '', subagentJoin: '' }).map(s => Object.freeze(s)))
    const before = joinSystemSegments(segs), report = evaluateBudget(measureLayers(segs))
    expect(report.ok).toBe(false)
    expect(joinSystemSegments(segs)).toBe(before)
    expect(segs[0]?.text).toBe(text)
    expect(report.layers[0]?.chars).toBe(text.length)
    expect(report.total.chars).toBe(before.length)
  })

  test('provenance carries the full size report and remains compatible with legacy entries', () => {
    const segs = [{ name: 'bootstrap', text: 'unchanged text' }], budget = evaluateBudget(measureLayers(segs))
    const metadata: Record<string, unknown> = {}, legacy = { layers: layerDigests(segs), recordedAt: 1 }
    recordAssemblyProvenance(metadata, legacy)
    recordAssemblyProvenance(metadata, { layers: layerDigests(segs), recordedAt: 2, budget })
    const records = readAssemblyProvenance(JSON.parse(JSON.stringify(metadata)))
    expect(records).toHaveLength(2)
    expect(records[0]).toEqual(legacy)
    expect(records[1]?.budget).toEqual(budget)
    expect(records[1]?.budget?.layers[0]).toMatchObject({ chars: 14, estimatedTokens: 4 })
  })

  test('provenance rejects malformed optional size reports rather than trusting persisted data', () => {
    const valid = { layers: [], recordedAt: 1, budget: evaluateBudget(measureLayers([])) }
    expect(readAssemblyProvenance({ context_assembly: [
      valid,
      { ...valid, budget: { ...valid.budget, total: { chars: -1, estimatedTokens: 0 } } },
      { ...valid, budget: { ...valid.budget, layers: [{ name: 'memory', chars: 10, estimatedTokens: 'wrong' }] } },
      { ...valid, budget: { ...valid.budget, overages: [{ layer: 'memory', chars: 10, estimatedTokens: 2.5, budget: 1 }] } },
    ] })).toEqual([valid])
  })

  test('runner warns once per session and distinct overage set, even after reload, without changing provider bytes', () => withTempDir(async root => {
    const requests: CompletionRequest[] = []
    const llm: LlmClient = { async *stream(req) { requests.push(req); yield { content: 'done' } } }
    const bootstrap = `BEGIN\n${'unchanged always-on content\n'.repeat(4_000)}END`
    const makeRunner = (prompt = bootstrap) => new AgentTurnRunner({ llm, model: 'gpt-4o', bootstrapSystemPrompt: () => prompt })
    const session = sessionFor(root), runner = makeRunner()
    const first = budgetWarnings(await run(runner, session))
    expect(first).toHaveLength(1)
    expect(first[0]?.payload.level).toBe('warning')
    for (const s of ['bootstrap', `${bootstrap.length} chars`, 'tokens']) expect(String(first[0]?.payload.message)).toContain(s)
    expect(budgetWarnings(await run(runner, session))).toEqual([])

    const rebuilt = makeRunner(), restored = sessionFor(root, session.id)
    restored.metadata = JSON.parse(JSON.stringify(session.metadata))
    expect(budgetWarnings(await run(rebuilt, restored))).toEqual([])
    expect(budgetWarnings(await run(rebuilt, sessionFor(root, 'different-session')))).toHaveLength(1)

    const systemOf = (r: CompletionRequest | undefined) => r?.messages.filter(m => m.role === 'system').map(m => m.content)
    const origSegs = session.requestScaffold?.systemSegments ?? []
    expect(systemOf(requests[0])).toEqual([joinSystemSegments(origSegs)])
    expect(systemOf(requests[1])).toEqual(systemOf(requests[0]))
    expect(systemOf(requests[2])).toEqual(systemOf(requests[0]))
    expect(String(systemOf(requests[0]))).toContain(bootstrap)

    const records = readAssemblyProvenance(session.metadata)
    expect(records).toHaveLength(2)
    expect(records[0]?.budget).toEqual(evaluateBudget(measureLayers(origSegs)))
    expect(records[1]?.budget).toEqual(records[0]?.budget)

    const smaller = makeRunner('x'.repeat(52_000))
    expect(budgetWarnings(await run(smaller, session))).toHaveLength(1)
    expect(budgetWarnings(await run(smaller, session))).toEqual([])
    expect(budgetWarnings(await run(makeRunner(), session))).toEqual([])
    expect(budgetWarnings(await run(makeRunner(bootstrap + 'more'.repeat(4_000)), session))).toEqual([])
  }, 'xerxes-prompt-budget-'))

  test('runner does not warn within budget and still records exact sizes', () => withTempDir(async root => {
    const runner = new AgentTurnRunner({ model: 'gpt-4o', bootstrapSystemPrompt: () => 'short prompt', llm: { async *stream() { yield { content: 'done' } } } })
    const session = sessionFor(root)
    expect(budgetWarnings(await run(runner, session))).toEqual([])
    expect(readAssemblyProvenance(session.metadata)[0]?.budget).toMatchObject({ ok: true, layers: [{ name: 'bootstrap', chars: 12, estimatedTokens: 3 }], overages: [] })
  }, 'xerxes-prompt-budget-small-'))

  test('cancellation after a warning preserves provenance and does not repeat the warning on retry', () => withTempDir(async root => {
    const bootstrap = 'x'.repeat(52_000), ac = new AbortController(), session = sessionFor(root)
    const cancelled = new AgentTurnRunner({ model: 'gpt-4o', bootstrapSystemPrompt: () => bootstrap, llm: { async *stream() { ac.abort(); throw new Error('fixture cancellation') } } })
    const events = await run(cancelled, session, ac.signal)
    expect(budgetWarnings(events)).toHaveLength(1)
    expect(events.some(e => e.payload.stop_reason === 'aborted')).toBe(true)
    expect(readAssemblyProvenance(session.metadata)[0]?.budget?.ok).toBe(false)
    const recovered = new AgentTurnRunner({ model: 'gpt-4o', bootstrapSystemPrompt: () => bootstrap, llm: { async *stream() { yield { content: 'recovered' } } } })
    expect(budgetWarnings(await run(recovered, session))).toEqual([])
  }, 'xerxes-prompt-budget-cancel-'))

  test('provider failure after a warning preserves provenance and warning deduplication', () => withTempDir(async root => {
    const bootstrap = 'x'.repeat(52_000), session = sessionFor(root)
    const failing = new AgentTurnRunner({ model: 'gpt-4o', bootstrapSystemPrompt: () => bootstrap, llm: { async *stream() { throw new Error('invalid request: fixture provider rejected the turn') } } })
    const events = await run(failing, session)
    expect(events.some(e => e.type === 'notification' && e.payload.level === 'error' && String(e.payload.message).includes('fixture provider rejected'))).toBe(true)
    expect(events.some(e => e.payload.stop_reason === 'provider_failed')).toBe(true)
    expect(budgetWarnings(events)).toHaveLength(1)
    expect(readAssemblyProvenance(session.metadata)[0]?.budget?.ok).toBe(false)
    const recovered = new AgentTurnRunner({ model: 'gpt-4o', bootstrapSystemPrompt: () => bootstrap, llm: { async *stream() { yield { content: 'recovered' } } } })
    expect(budgetWarnings(await run(recovered, session))).toEqual([])
  }, 'xerxes-prompt-budget-failure-'))
})
