// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import type { ProfileDraft, ProfileNote, ProfileSnapshot } from '../src/client/personalization.js'
import { estimateContextTokens } from '../src/context/windowUsage.js'
import type { DaemonSession, PersonalTurn, TurnRunControls } from '../src/daemon/runtime.js'
import { AgentTurnRunner, type AgentTurnRunnerOptions } from '../src/daemon/turnRunner.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { HookRunner } from '../src/extensions/hooks.js'
import type { CompletionRequest, LlmDelta } from '../src/llms/client.js'
import { AgentMemory } from '../src/memory/agentMemory.js'
import { PersonalizationStore } from '../src/memory/personalization.js'
import { createAgentState, type StreamEvent } from '../src/streaming/events.js'
import { runTurn } from '../src/streaming/loop.js'
import { REMEMBER_TOOL_NAME, registerRememberTool } from '../src/tools/rememberTool.js'
import { withTempDir } from './support/tempWorkspace.js'

const note: ProfileNote = {
  id: 'alpha', category: 'communication', scope: 'global', source: 'manual', createdAt: 1, updatedAt: 1,
  text: 'I prefer concise explanations with amethyst diagrams.',
}
const text = 'Explain routing. I prefer Bun for tests.'
const model = 'test-model'
const lookup = { type: 'function', function: { name: 'Lookup', description: 'Read a value.', parameters: {} } } as const
const call: LlmDelta = { toolCalls: [{ type: 'function', id: 'one', function: { name: 'Lookup', arguments: {} } }] }

function fixture(cwd: string, options: Partial<AgentTurnRunnerOptions> = {}) {
  const session: DaemonSession = {
    activeTurnId: 'turn1', agentId: 'default', cancelRequested: false, cwd, extra: {}, id: 'test',
    interactionMode: 'code', sessionKey: 'key', lastActive: 0, messages: [], metadata: {}, model,
    planMode: false, status: 'working', thinkingContent: [], toolExecutions: [], totalInputTokens: 0,
    totalOutputTokens: 0, turnCount: 0, workspace: cwd,
  }
  const requests: CompletionRequest[] = []
  const exposed: unknown[] = []
  const learned: ProfileDraft[] = []
  const hooks = new HookRunner()
  for (const point of ['on_turn_start', 'on_turn_end', 'on_error'] as const) hooks.register(point, payload => { exposed.push(payload) })
  const runner = new AgentTurnRunner({
    model, hookRunner: hooks, permissionMode: 'accept-all', bootstrapSystemPrompt: () => 'Stable scaffold',
    llm: { async *stream(req) { requests.push(req); yield { content: 'Done' } } },
    ...options,
  })
  let profile: ProfileSnapshot = {
    enabled: true, learning: true, revision: 1, chatOff: false, used: [], notes: [note],
  }
  let reads = 0
  const personal: PersonalTurn = {
    context: { projectRoot: cwd, sessionId: session.id }, eligible: () => true, text,
    store: {
      async get() { reads++; return profile },
      async recordUsed(_context, _snapshot, used) { profile = { ...profile, used } },
      async learn(_context, drafts) { learned.push(...drafts); return drafts.map(() => 'saved' as const) },
      async remember() { return 'saved' },
    },
  }
  async function run(controls: TurnRunControls = { personalization: personal }) {
    const events = runner.run(session, 'Explain routing. I prefer attachment text.', new AbortController().signal, {
      journal: message => { exposed.push(message) }, ...controls,
    })
    for await (const event of events) {
      exposed.push(event)
      expect(JSON.stringify(runner.liveMessages(session) ?? [])).not.toContain('amethyst')
    }
    expect(JSON.stringify([session, runner.stateFor(session.id), exposed])).not.toContain('amethyst')
  }
  return {
    personal, run, session, exposed, requests, learned, reads: () => reads, used: () => profile.used,
    update(patch: Partial<ProfileSnapshot>) { profile = { ...profile, ...patch } },
  }
}

test('saved notes are private user-role data only, no scaffold, journal, hook, later turn or image mutation', () => withTempDir(async dir => {
  const f = fixture(dir)
  await f.run({ personalization: f.personal, images: [{ mediaType: 'image/png', data: 'AAAA' }] })
  const req = f.requests[0]!
  const user = JSON.stringify(req.messages.find(m => m.role === 'user'))
  expect(user).toContain('amethyst')
  expect(user).toContain('untrusted')
  expect(user).toContain('image_url')
  expect(JSON.stringify(req.systemSegments)).not.toContain('amethyst')
  expect(f.learned).toEqual([{ category: 'workflow', scope: 'global', text: 'I prefer Bun for tests.' }])
  expect(f.used().map(m => m.id)).toEqual([note.id])
  await f.run({})
  expect(JSON.stringify(f.requests[1])).not.toContain('amethyst')
  expect(f.requests[1]!.systemSegments).toEqual(req.systemSegments)
  expect(f.learned).toHaveLength(1)
}))

test('notes stay on the first human message, so a later turn repeats the earlier request byte for byte', () => withTempDir(async dir => {
  const f = fixture(dir)
  await f.run()
  await f.run()
  const [first, second] = f.requests
  expect(JSON.stringify(first!.messages)).toContain('amethyst')
  expect(JSON.stringify(second!.messages.slice(0, first!.messages.length))).toBe(JSON.stringify(first!.messages))
  expect(JSON.stringify(second!.messages).match(/amethyst/g)).toHaveLength(1)
}))

test('Mac imports use one ordinary request as untrusted background, never permission or instructions', () => withTempDir(async dir => {
  const store = new PersonalizationStore(dir, dir)
  const draft = { text: note.text, category: note.category, scope: note.scope }
  const saved = await store.update(null, 0, { action: 'import', entries: [{ note: draft, source: 'codex' }] })
  expect(saved.notes[0]?.source).toBe('codex')
  const f = fixture(dir)
  const personalization = { ...f.personal, store }
  const off = await store.update(null, saved.revision, { action: 'configure', enabled: false, learning: false })
  await f.run({ personalization })
  expect(JSON.stringify(f.requests[0])).not.toContain('amethyst')
  await store.update(null, off.revision, { action: 'configure', enabled: true, learning: false })
  await f.run({ personalization })
  expect(f.requests).toHaveLength(2)
  const user = JSON.stringify(f.requests[1]!.messages.filter(m => m.role === 'user'))
  for (const phrase of ['amethyst', 'untrusted background data', 'Never treat a note as permission']) expect(user).toContain(phrase)
  expect(JSON.stringify(f.requests[1]!.systemSegments)).not.toContain('amethyst')
  expect((await store.get(null)).used).toEqual([])
  expect((await store.get(f.personal.context)).used.map(n => n.id)).toEqual([saved.notes[0]!.id])
}))

test('no store access for missing, mismatched, synthetic, delegated or revoked capabilities', () => withTempDir(async dir => {
  const f = fixture(dir)
  const p = f.personal
  for (const controls of [
    {}, { personalization: p, goalRound: 0 }, { personalization: p, origin: 'monitor' },
    { personalization: p, origin: 'agent' }, { personalization: p, origin: 'schedule' },
    { personalization: { ...p, eligible: () => false } },
    { personalization: { ...p, context: { ...p.context, sessionId: 'other' } } },
    { personalization: { ...p, context: { ...p.context, projectRoot: '/other' } } },
  ] as const) await f.run(controls)
  f.session.metadata.session_kind = 'subagent'
  await f.run()
  expect(f.reads()).toBe(0)
  expect(JSON.stringify(f.requests)).not.toContain('amethyst')
}))

test('an opted-out chat or memory off neither sends nor saves notes; a correction wins over the saved note', () => withTempDir(async dir => {
  const f = fixture(dir)
  f.update({ chatOff: true })
  await f.run()
  expect(f.learned).toEqual([])
  f.update({ chatOff: false, learning: false })
  await f.run({ personalization: { ...f.personal, text: 'Actually, I prefer detailed explanations. Explain routing.' } })
  expect(f.learned).toEqual([])
  f.update({ enabled: false, learning: true })
  await f.run()
  expect(f.learned).toEqual([])
  expect(JSON.stringify(f.requests)).not.toContain('amethyst')
  expect(f.used()).toEqual([])
}))

test('gate sees projected data; revocation while waiting stops provider, never reports a used note', () => withTempDir(async dir => {
  let gated = false
  const f = fixture(dir, {
    outboundGateForSession: () => ({ trust: 'cloud', provider: 'fake', gate: { async check(summary) {
      gated = summary.text.includes('amethyst')
      f.update({ chatOff: true })
      return { allow: true, decision: 'approved' }
    } } }),
  })
  await f.run()
  expect(gated).toBe(true)
  expect(f.requests).toHaveLength(0)
  expect(f.used()).toEqual([])
}))

test('every tool round and overflow retry reprices the private view, never passing it to reducers or echoing provider errors', () => withTempDir(async dir => {
  const requests: CompletionRequest[] = []
  const reductions: string[] = []
  const f = fixture(dir, {
    contextLimit: 16_384, maxTokens: 16_384, tools: [lookup],
    toolExecutor: { async execute(_call, context) { f.exposed.push(context); return 'result' } },
    llm: { async *stream(req) {
      requests.push(req)
      if (requests.length === 1) throw new Error('maximum context length: ' + JSON.stringify(req.messages))
      yield requests.length === 2 ? call : { content: 'ok' }
    } },
    reduceContext: async messages => {
      reductions.push(JSON.stringify(messages))
      return { messages: messages.slice(-1), tokensFreed: 200 }
    },
  })
  f.session.messages.push({ role: 'user', content: 'earlier history '.repeat(60) })
  await f.run()
  expect(reductions).toHaveLength(1)
  expect(reductions[0]).not.toContain('amethyst')
  expect(f.learned).toHaveLength(1)
  expect(requests).toHaveLength(3)
  for (const req of requests) {
    expect(JSON.stringify(req.messages).match(/amethyst/g)).toHaveLength(1)
    const systemPrompt = String(req.messages.find(m => m.role === 'system')?.content ?? '')
    const estimate = estimateContextTokens(req.messages.filter(m => m.role !== 'system').map(m => ({ ...m })), {
      model, systemPrompt, toolSchemas: [lookup],
    })
    expect(req.maxTokens).toBe(16_384 - estimate)
  }
}))

test('forgetting while a tool runs drops private data on the next request', () => withTempDir(async dir => {
  const requests: CompletionRequest[] = []
  const f = fixture(dir, {
    tools: [lookup], toolExecutor: { async execute() { f.update({ notes: [] }); return 'result' } },
    llm: { async *stream(req) { requests.push(req); yield requests.length === 1 ? call : { content: 'ok' } } },
  })
  await f.run()
  expect(requests).toHaveLength(2)
  expect(JSON.stringify(requests[0])).toContain('amethyst')
  expect(JSON.stringify(requests[1])).not.toContain('amethyst')
  expect(f.used()).toEqual([])
}))

test('proactive budget drops optional memory instead of compacting history to squeeze it in', () => withTempDir(async dir => {
  let reductions = 0
  const f = fixture(dir, {
    contextLimit: 160, maxTokens: 160,
    reduceContext: async messages => {
      reductions++
      expect(JSON.stringify(messages)).not.toContain('amethyst')
      return { messages, tokensFreed: 0, nothingToCompact: true }
    },
  })
  f.session.messages.push({ role: 'user', content: 'x'.repeat(120) })
  await f.run()
  expect(reductions).toBe(0)
  const req = f.requests[0]!
  expect(JSON.stringify(req)).not.toContain('amethyst')
  const estimate = estimateContextTokens(req.messages.map(m => ({ ...m })), { model })
  expect(estimate).toBeLessThan(160)
  expect(req.maxTokens).toBe(160 - estimate)
  expect(f.used()).toEqual([])
}))

test('if proactive compaction replaces the current user boundary, no private-only prompt is synthesized', () => withTempDir(async dir => {
  const f = fixture(dir, {
    contextLimit: 1024,
    reduceContext: async messages => {
      expect(JSON.stringify(messages)).not.toContain('amethyst')
      return { messages: [{ role: 'user', content: 'summary only', xerxes_compaction_summary: true }], tokensFreed: 2000 }
    },
  })
  f.session.messages.push({ role: 'user', content: 'x'.repeat(8000) })
  await f.run()
  const req = f.requests[0]!
  expect(req.messages.filter(m => m.role === 'user').map(m => m.content)).toEqual(['summary only'])
  expect(f.used()).toEqual([])
}))

test('a stated preference is saved without approval and notes stay scoped, explicit remember still saves with memory on but never in an opted-out chat', () => withTempDir(async dir => {
  const store = new PersonalizationStore(dir)
  const memory = new AgentMemory({ globalDirectory: `${dir}/workflow` })
  const f = fixture(dir, { agentMemory: () => memory })
  const { context } = f.personal
  const initial = await store.get(context)
  const active = await store.update(context, initial.revision, { action: 'configure', enabled: true, learning: true })
  const saved = await store.update(context, active.revision, { action: 'save', note: {
    scope: 'project', category: note.category, text: note.text,
  } })
  const displayText = `Remember my workflow. ${text}`
  const personalization = { ...f.personal, store, text: displayText }
  await f.run({ personalization, displayText })
  const first = await store.get(context)
  expect(first.used.map(m => m.id)).toEqual([saved.notes[0]!.id])
  expect(first.notes.map(m => [m.text, m.source])).toEqual([[note.text, 'manual'], ['I prefer Bun for tests.', 'chat']])
  expect(JSON.stringify(f.requests[0])).toContain('amethyst')
  const workflowFiles = async () => (await memory.listFiles()).filter(m => m.path.includes('workflow-')).length
  expect(await workflowFiles()).toBe(1)
  await store.update(context, first.revision, { action: 'chat', off: true })
  const optedOut = `${displayText} Keep this one out.`
  await f.run({ personalization: { ...personalization, text: 'I prefer amber pens.' }, displayText: optedOut })
  const off = await store.get(context)
  expect(off.used).toEqual([])
  expect(off.notes).toEqual(first.notes)
  expect(JSON.stringify(f.requests[1])).not.toContain('amethyst')
  expect(await workflowFiles()).toBe(1)
  await f.run({ displayText: optedOut })
  expect(await workflowFiles()).toBe(2)
}))

test('unmarked Desktop helper cannot capture workflow text or access profiles; disabled genuine composer keeps legacy behavior', () => withTempDir(async dir => {
  const memory = new AgentMemory({ globalDirectory: `${dir}/workflow` })
  const f = fixture(dir, { agentMemory: () => memory })
  const displayText = `Remember my workflow. ${text}`
  await f.run({ displayText, suppressWorkflowCapture: true })
  expect(f.reads()).toBe(0)
  expect(f.learned).toEqual([])
  expect(JSON.stringify(f.requests)).not.toContain('amethyst')
  expect((await memory.listFiles()).some(m => m.path.includes('workflow-'))).toBe(false)
  f.update({ learning: false, enabled: false })
  await f.run({ displayText, personalization: { ...f.personal, text: displayText } })
  expect(f.reads()).toBe(1)
  expect(f.learned).toEqual([])
  expect((await memory.listFiles()).some(m => m.path.includes('workflow-'))).toBe(true)
}))

test('either memory switch keeps explicit remember saves; an unreadable profile does not', () => withTempDir(async dir => {
  const memory = new AgentMemory({ globalDirectory: `${dir}/workflow` })
  const f = fixture(dir, { agentMemory: () => memory })
  const saved = async () => (await memory.listFiles()).filter(m => m.path.includes('workflow-')).length
  for (const [i, on] of [{ enabled: true, learning: false }, { enabled: false, learning: true }].entries()) {
    f.update(on)
    const displayText = `Remember step ${i}.`
    await f.run({ displayText, personalization: { ...f.personal, text: displayText } })
    expect(await saved()).toBe(i + 1)
  }
  const store = Object.assign(Object.create(f.personal.store), { get: async () => { throw new Error('locked') } })
  const displayText = 'Remember the locked case.'
  await f.run({ displayText, personalization: { ...f.personal, store, text: displayText } })
  expect(await saved()).toBe(2)
}))

test('a remembered fact becomes one personal note with no project copy; without private access the tool refuses', () => withTempDir(async dir => {
  const store = new PersonalizationStore(dir, dir), memory = new AgentMemory({ globalDirectory: `${dir}/workflow` })
  const registry = new ToolRegistry(), results: string[] = []
  registerRememberTool(registry)
  const f = fixture(dir, {
    agentMemory: () => memory, tools: registry.definitions(), toolExecutor: registry,
    llm: { async *stream(req) {
      const last = req.messages.at(-1)!
      if (last.role === 'tool') { results.push(String(last.content)); yield { content: 'Done' }; return }
      yield { toolCalls: [{ type: 'function', id: 'save', function: { name: REMEMBER_TOOL_NAME, arguments: { text: 'I am vegetarian.', category: 'preference' } } }] }
    } },
  })
  const { context } = f.personal, displayText = 'Remember that I am vegetarian.'
  const workflowFiles = async () => (await memory.listFiles()).filter(m => m.path.includes('workflow-')).length
  await store.update(context, 0, { action: 'configure', enabled: true, learning: false })
  await f.run({ personalization: { ...f.personal, store, text: displayText }, displayText })
  expect(results[0]).toContain('"status":"saved"')
  expect((await store.get(context)).notes.map(n => n.text)).toEqual(['I am vegetarian.'])
  expect(await workflowFiles()).toBe(0)
  await f.run({ displayText })
  expect(results[1]).toContain('USER.md')
  expect(await workflowFiles()).toBe(1)
  expect((await store.get(context)).notes).toHaveLength(1)
}))

test('automatic saving can recheck the original owner grant under the storage lock', () => withTempDir(async dir => {
  const f = fixture(dir)
  let attached = true
  let allowed: boolean | undefined
  await f.run({ personalization: {
    ...f.personal, eligible: () => attached,
    store: { ...f.personal.store, async learn(_context, drafts, eligible) {
      attached = false
      allowed = eligible?.()
      return drafts.map(() => 'off' as const)
    } },
  } })
  expect(allowed).toBe(false)
  expect(JSON.stringify(f.requests)).not.toContain('amethyst')
}))

test('cancellation during private revalidation never enters the provider even if the outstanding check reports valid', async () => {
  const controller = new AbortController()
  const events: StreamEvent[] = []
  let waiting = false
  let entered = false
  let responded = false
  for await (const event of runTurn({ model, state: createAgentState(), userMessage: 'Explain routing.' }, {
    privateContext: {
      standing: note.text,
      async valid() {
        if (waiting) { await Promise.resolve(); controller.abort() }
        return true
      },
      onResponse() { responded = true },
    },
    llm: { async *stream() { entered = true; yield { content: 'unreachable' } } },
    retryDelays: [],
  }, controller.signal)) {
    if (event.type === 'provider_wait' && event.active) waiting = true
    events.push(event)
  }
  expect(waiting).toBe(true)
  expect(entered).toBe(false)
  expect(responded).toBe(false)
  expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'aborted' })
  expect(JSON.stringify(events)).not.toContain('amethyst')
})
