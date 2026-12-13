// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import {
  SkillAuthoringConfig, SkillAuthoringPipeline, SkillAuthoringTrigger, SkillCandidate,
  SkillLifecycleManager, SkillMatcher, SkillProposalDrafter, SkillTelemetry,
  SkillVariant, SkillVariantPicker, SkillVerifier, ToolSequenceTracker, type SkillCatalogEntry,
} from '../src/extensions/skillAuthoring/index.js'

const skill = (name: string, description: string, tags: readonly string[]): SkillCatalogEntry =>
  ({ instructions: `${description} instructions`, metadata: { name, description, tags, requiredTools: [], version: '1.0.0' } })

function candidate(): SkillCandidate {
  const t = new ToolSequenceTracker()
  t.beginTurn({ agentId: 'coder', turnId: 'turn-1', userPrompt: 'set up continuous integration' })
  t.recordCall({ toolName: 'Read', arguments: { path: 'ci.yml' } })
  t.recordCall({ toolName: 'Edit', arguments: { path: 'ci.yml', apiKey: 'must-not-appear' } })
  t.recordCall({ toolName: 'Bash', arguments: { cmd: 'bun test' } })
  return t.endTurn('CI configured')
}

test('observation tracking detects stable retries and trigger decisions preserve recovered failures', () => {
  let monotonic = 100
  const t = new ToolSequenceTracker({ now: () => 1_000, monotonicNow: () => (monotonic += 8) })
  t.beginTurn({ agentId: 'coder', turnId: 'turn-1', userPrompt: 'repair build' })
  t.markCallStart()
  t.recordCall({ toolName: 'Bash', arguments: { b: 2, a: 1 }, status: 'failure', errorType: 'ExitError' })
  const retry = t.recordCall({ toolName: 'Bash', arguments: { a: 1, b: 2 } })
  const observed = t.endTurn('fixed')

  expect(retry.retryOf).toBe(0)
  expect(observed).toMatchObject({ agentId: 'coder', turnId: 'turn-1', userPrompt: 'repair build', finalResponse: 'fixed', retries: 1, totalDurationMs: 8 })
  expect(observed.signature()).toBe('Bash>Bash')
  expect(new SkillAuthoringTrigger({ config: { minToolCalls: 2, minUniqueTools: 1, maxRetriesAllowed: 1, skipIfSkillSignatureExists: false } }).evaluate(observed))
    .toMatchObject({ eligible: true, reason: 'skill-worthy' })

  const terminal = new SkillCandidate({ events: [{ toolName: 'Read', arguments: {}, status: 'success', durationMs: 0, timestamp: 1 }, { toolName: 'Bash', arguments: {}, status: 'failure', durationMs: 0, timestamp: 2 }] })
  expect(new SkillAuthoringTrigger({ config: { minToolCalls: 2, minUniqueTools: 1, skipIfSkillSignatureExists: false } }).evaluate(terminal))
    .toMatchObject({ eligible: false, reason: 'candidate has unrecovered failures', terminalFailureIndexes: [1] })

  const dup = new SkillAuthoringTrigger({ config: new SkillAuthoringConfig({ minToolCalls: 2, minUniqueTools: 1 }), catalog: { all: () => [skill('build-repair', 'repair builds', ['Bash'])] } })
  expect(dup.reason(observed)).toBe('an existing skill already covers this tool combination')
})

test('semantic matcher only uses its injected embedding port and caches skill vectors', async () => {
  let calls = 0
  const catalog = { all: () => [skill('ci', 'set up continuous integration', ['ci']), skill('docs', 'write documentation', ['docs'])] }
  const matcher = new SkillMatcher({ embed: text => { calls += 1; return text.includes('continuous') || text.includes('ci') ? [1, 0] : [0, 1] } }, { catalog, minScore: 0 })
  expect((await matcher.match('continuous integration', { limit: 1 }))[0]?.skill.metadata.name).toBe('ci')
  expect((await matcher.best('continuous integration'))?.skill.metadata.name).toBe('ci')
  expect(calls).toBe(4)
  matcher.invalidate()
  await matcher.match('continuous integration')
  expect(calls).toBe(7)
})

test('proposal drafting and verification are deterministic, redact secrets, and accept only explicit refiners', async () => {
  const observed = candidate(), verifier = new SkillVerifier(), recipe = verifier.generate(observed)
  expect(verifier.verify(recipe, observed)).toEqual({ passed: true, passedSteps: recipe.map((_, i) => i), failedSteps: [] })

  const draft = new SkillProposalDrafter().create(observed)
  for (const s of ['# When to use', '# Procedure', '# Verification']) expect(draft.markdown).toContain(s)
  expect(draft.markdown).not.toContain('must-not-appear')
  expect(draft.refinement).toBe('none')

  let refinementCalls = 0
  const rejected = new SkillProposalDrafter({ refiner: { refine: () => { refinementCalls += 1; return 'not a valid skill document' } } })
  expect((await rejected.refine(draft)).refinement).toBe('rejected')
  expect(refinementCalls).toBe(1)

  const mismatch = new SkillCandidate({ events: [{ toolName: 'Read', arguments: { path: 'ci.yml' }, status: 'success', durationMs: 0, timestamp: 1 }, { toolName: 'Bash', arguments: { cmd: 'bun test' }, status: 'success', durationMs: 0, timestamp: 2 }] })
  expect(verifier.verify(recipe, mismatch).passed).toBeFalse()
})

test('pipeline exposes a proposal without a store and reports authored only after explicit persistence', async () => {
  const cfg = { minToolCalls: 3, minUniqueTools: 2, skipIfSkillSignatureExists: false }
  const feed = (p: SkillAuthoringPipeline) => { p.beginTurn({ userPrompt: 'set up CI' }); for (const toolName of ['Read', 'Edit', 'Bash']) p.recordCall({ toolName, arguments: {} }) }
  const proposed = new SkillAuthoringPipeline({ config: cfg })
  feed(proposed)
  const propRes = await proposed.onTurnEnd()
  expect(propRes).toMatchObject({ status: 'proposed', authored: false, reason: '' })
  expect(propRes.proposal?.markdown).toContain('# Procedure')

  const saved: string[] = [], telemetry = new SkillTelemetry()
  const persisted = new SkillAuthoringPipeline({
    config: cfg, telemetry,
    proposalStore: { persist: async i => { saved.push(i.proposal.name); return { id: 'proposal-1', location: 'memory://proposal-1' } } },
  })
  feed(persisted)
  const persRes = await persisted.endTurn('done')
  expect(persRes).toMatchObject({ status: 'persisted', authored: true, persistence: { id: 'proposal-1', location: 'memory://proposal-1' } })
  expect(saved).toHaveLength(1)
  expect(telemetry.stats(persRes.proposal?.name ?? '')?.version).toBe('0.1.0')
})

test('telemetry lifecycle decisions require an explicit retirement port and variants are deterministic', async () => {
  const telemetry = new SkillTelemetry()
  for (let i = 0; i < 2; i++) telemetry.recordUsage({ skillName: 'bad-ci', outcome: 'success', durationMs: 10 })
  for (let i = 0; i < 3; i++) telemetry.recordUsage({ skillName: 'bad-ci', outcome: 'failure', durationMs: 20 })
  const mgr = new SkillLifecycleManager(telemetry, { minInvocations: 5, maxSuccessRate: 0.5 })
  expect(mgr.evaluate()).toEqual([{ skillName: 'bad-ci', action: 'proposed', reason: 'success_rate=40% after 5 invocations' }])
  expect(await mgr.apply()).toEqual([{ skillName: 'bad-ci', action: 'unavailable', reason: 'success_rate=40% after 5 invocations; no retirement port configured' }])

  const retired: string[] = []
  const app = new SkillLifecycleManager(telemetry, {
    minInvocations: 5, maxSuccessRate: 0.5,
    retirement: { deprecate: async i => { retired.push(i.skillName); return { action: 'deprecated', deprecatedLocation: 'memory://deprecated/bad-ci' } } },
  })
  expect(await app.apply()).toEqual([{ skillName: 'bad-ci', action: 'deprecated', reason: 'success_rate=40% after 5 invocations', deprecatedLocation: 'memory://deprecated/bad-ci' }])
  expect(retired).toEqual(['bad-ci'])

  const variants = new SkillVariantPicker()
  variants.add(new SkillVariant('ci', 'ci-v2', 0.5))
  expect(variants.pick('ci', 'alice')).toBe(variants.pick('ci', 'alice'))
  variants.add(new SkillVariant('full', 'full-v2', 2))
  expect(variants.pick('full', 'someone')).toBe('full-v2')
})

test('the suggestion producer pre-filters cheaply and emits an event-shaped suggestion', async () => {
  let draftCalls = 0
  const build = () => new SkillAuthoringPipeline({
    config: { minToolCalls: 3, minUniqueTools: 2, skipIfSkillSignatureExists: false },
    drafter: new SkillProposalDrafter({ refiner: { refine: () => { draftCalls += 1; return 'not a valid skill document' } } }),
  })
  const calls = [{ toolName: 'Read', arguments: { path: 'ci.yml' } }, { toolName: 'Edit', arguments: { path: 'ci.yml' } }, { toolName: 'Bash', arguments: { cmd: 'bun test' } }]
  expect(await build().suggest([{ userPrompt: 'do that again', toolCalls: calls.slice(0, 2) }])).toBeUndefined()
  expect(draftCalls).toBe(0)
  expect(await build().suggest([{ userPrompt: 'fix the yaml indentation', toolCalls: calls }])).toBeUndefined()
  expect(draftCalls).toBe(0)

  const suggestion = await build().suggest([
    { userPrompt: 'set up continuous integration', toolCalls: calls.slice(0, 1) },
    { userPrompt: 'now do the same again for releases', toolCalls: calls.slice(1), finalResponse: 'done' },
  ], { sourcePath: '/skills/ci/SKILL.md' })
  expect(draftCalls).toBe(1)
  expect(suggestion).toMatchObject({ sourcePath: '/skills/ci/SKILL.md', toolCount: 3, uniqueTools: ['Read', 'Edit', 'Bash'], version: '0.1.0' })
  expect(suggestion?.skillName).toBeTruthy()
  expect(suggestion?.description).toBeTruthy()

  const live = build()
  live.beginTurn({ userPrompt: 'live turn' })
  live.recordCall({ toolName: 'Grep', arguments: {} })
  await live.suggest([{ userPrompt: 'again and again', toolCalls: calls }])
  expect((await live.endTurn('finished')).candidate.signature()).toBe('Grep')
})
