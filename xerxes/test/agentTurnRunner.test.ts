// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { realpath } from 'node:fs/promises'
import { join } from 'node:path'

import { BUILTIN_AGENTS, type AgentDefinition } from '../src/agents/definitions.js'
import { estimateContextTokens } from '../src/context/windowUsage.js'
import { compactionCompletionPort } from '../src/daemon/compactionRunner.js'
import { DaemonInteractionBoard } from '../src/daemon/interactions.js'
import { InMemoryDaemonRuntime, type DaemonEvent, type DaemonSession } from '../src/daemon/runtime.js'
import { AgentTurnRunner, SessionPromptSnapshots, deferredSurfaceForAgent } from '../src/daemon/turnRunner.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { AuditEmitter, InMemoryCollector } from '../src/index.js'
import type { CompletionRequest, LlmClient, LlmDelta } from '../src/llms/client.js'
import { AgentMemory } from '../src/memory/agentMemory.js'
import { AgentSelfMemory } from '../src/memory/agentSelfMemory.js'
import { appendContextDelta, readContextDeltas } from '../src/runtime/contextDeltas.js'
import { createGoal, editGoal, getGoal } from '../src/runtime/goalDomain.js'
import { findGoalEvidenceExecution } from '../src/runtime/goalEvidence.js'
import { registerGoalTools } from '../src/runtime/goalTools.js'
import { registerInteractionModeTool } from '../src/runtime/interactionModeTool.js'
import { DaemonTranscriptStore, type RawMessage, type TranscriptMessageJournalAppend } from '../src/session/daemonTranscript.js'
import type { JsonObject, ToolCall, ToolDefinition } from '../src/types/toolCalls.js'
import { deferred, waitUntil, withTempDir } from './support/tempWorkspace.js'

const toolCall = (name: string, args: JsonObject = {}, id = 'call-1'): ToolCall => ({ id, type: 'function', function: { name, arguments: args } })

const deltaLlm = (rounds: readonly (readonly LlmDelta[])[]): LlmClient => {
  let i = 0
  return { async *stream() { for (const d of rounds[i++] ?? []) yield d } }
}

const textLlm = (content = 'Hello from the real loop.', usage: LlmDelta['usage'] = { inputTokens: 3, outputTokens: 5 }): LlmClient => ({
  async *stream() { yield { content, ...(usage ? { usage } : {}) } },
})
const capturingLlm = (content = 'configured agent reply', usage?: LlmDelta['usage']) => {
  const requests: CompletionRequest[] = []
  const client: LlmClient = { async *stream(req) { requests.push(req); yield { content, ...(usage ? { usage } : {}) } } }
  return { client, requests }
}
const gatedLlm = () => {
  const requests: CompletionRequest[] = []
  const gate = deferred<void>()
  let started = false
  const client: LlmClient = { async *stream(req) { requests.push(req); started = true; await gate.promise; yield { content: 'released' } } }
  return { client, requests, started: () => started, release: () => gate.resolve() }
}
const askUserLlm = (args: JsonObject = { question: 'Which database?' }): LlmClient => ({
  async *stream(req) {
    if (req.messages.some(m => m.role === 'tool')) { yield { content: 'Thanks for the answer.' }; return }
    yield { toolCalls: [toolCall('AskUserQuestionTool', args, 'ask-1')] }
  },
})
const mkTool = (name: string, description = '', parameters: JsonObject = {}): ToolDefinition => ({ type: 'function', function: { name, description, parameters } })
const mkAgent = (name: string, o: Partial<AgentDefinition> = {}): AgentDefinition => ({
  name, description: 'test', systemPrompt: '', model: '', tools: [], allowedTools: null, excludeTools: [], source: 'test', maxDepth: 3, isolation: '', ...o,
})
const mkSession = (id: string, o: Partial<DaemonSession> = {}): DaemonSession => ({
  activeTurnId: '', agentId: 'default', cancelRequested: false, cwd: process.cwd(), extra: {}, id,
  interactionMode: 'code', sessionKey: id, lastActive: 0, messages: [], metadata: {}, model: 'gpt-4o',
  planMode: false, status: 'working', thinkingContent: [], toolExecutions: [], totalInputTokens: 0,
  totalOutputTokens: 0, turnCount: 0, workspace: '/tmp/agents/default', ...o,
})
const collect = async (iter: AsyncIterable<DaemonEvent>): Promise<DaemonEvent[]> => {
  const out: DaemonEvent[] = []
  for await (const event of iter) out.push(event)
  return out
}
const drainRun = async (runner: AgentTurnRunner, session: DaemonSession, text: string, opts?: Parameters<AgentTurnRunner['run']>[3]) =>
  collect(runner.run(session, text, new AbortController().signal, opts))
const withRt = <T>(
  runner: ConstructorParameters<typeof InMemoryDaemonRuntime>[0],
  fn: (rt: InMemoryDaemonRuntime, dir: string) => Promise<T>,
  opts: Partial<NonNullable<ConstructorParameters<typeof InMemoryDaemonRuntime>[1]>> = {},
  prefix = 'xerxes-atr-',
) => withTempDir(async dir => {
  const rt = new InMemoryDaemonRuntime(runner, { currentProjectDirectory: dir, model: 'gpt-4o', sessionDirectory: join(dir, 'sessions'), ...opts })
  try { return await fn(rt, dir) } finally { await rt.shutdown() }
}, prefix)
const sysText = (req?: CompletionRequest) => req?.messages.filter(m => m.role === 'system').map(m => String(m.content)).join('\n') ?? ''
const lastUser = (req?: CompletionRequest) => String(req?.messages.filter(m => m.role === 'user').at(-1)?.content)
const readTool = mkTool('ReadFile', 'Read a file.')

test('only a native foreground owner retries a silent request, with one journaled turn and live safe status', async () => {
  const session = mkSession('interactive', { activeTurnId: 'live' })
  const journal: string[] = []
  const runner = new AgentTurnRunner({ model: 'gpt-4o', llm: deltaLlm([
    [{ finishReason: 'stop', usage: { inputTokens: 2, outputTokens: 0 } }], [{ content: 'Recovered' }],
  ]) })
  const events = await drainRun(runner, session, 'continue', { localOwnerTurn: true, journal: message => { journal.push(String(message.content)) } })
  const retry = events.findIndex(e => e.payload.kind === 'network_retry')
  expect(retry).toBeGreaterThan(0)
  expect(events[retry]).toMatchObject({ type: 'status_update', payload: { cause: 'empty_reply', attempt: 1, text: 'Empty reply', delay: 1000 } })
  expect(events.slice(retry + 1).some(e => e.payload.kind === 'provider_ready')).toBe(true)
  expect(events.some(e => e.type === 'notification' && e.payload.level === 'error')).toBe(false)
  expect(journal).toEqual(['continue', 'Recovered'])
  expect(session.turnCount).toBe(1)
  expect(session.totalApiCalls).toBe(2)
  const unattended = new AgentTurnRunner({ model: 'gpt-4o', llm: deltaLlm([[], [{ content: 'unexpected' }]]) })
  const bounded = await drainRun(unattended, mkSession('background'), 'continue')
  expect(bounded.some(e => e.payload.kind === 'network_retry')).toBe(false)
  expect(bounded.some(e => e.type === 'notification' && e.payload.level === 'error' && /no visible/i.test(String(e.payload.message)))).toBe(true)
})

test.each(['recover', 'stop'])('native EPROTO handshake retry stays in one foreground turn: %s', async action => {
  let calls = 0
  const runner = new AgentTurnRunner({ model: 'gpt-4o', llm: { async *stream() {
    if (++calls === 1) throw new TypeError('EPROTO: The TLS handshake failed. Does the server speak TLS on this port?')
    yield { content: 'Recovered' }
  } } })
  await withRt(runner, async rt => {
    const session = await rt.openSession('handshake')
    const events: DaemonEvent[] = []
    await rt.submitTurn(session.sessionKey, 'continue', event => {
      events.push(event)
      if (action === 'stop' && event.payload.kind === 'network_retry') rt.cancelTurn(session.sessionKey)
    }, { userAuthored: true, nativeSocketTurn: true })
    expect(events.filter(e => e.payload.kind === 'network_retry')).toMatchObject([
      { type: 'status_update', payload: { cause: 'connection', text: 'Connection lost', attempt: 1, delay: 1000 } },
    ])
    expect(events.some(e => e.type === 'notification' && e.payload.level === 'error')).toBe(false)
    expect(events.filter(e => e.type === 'turn_begin')).toHaveLength(1)
    expect(events.filter(e => e.type === 'turn_end')).toMatchObject([
      { payload: { cancelled: action === 'stop', stop_reason: action === 'stop' ? 'aborted' : 'completed' } },
    ])
    expect(calls).toBe(action === 'stop' ? 1 : 2)
  })
})

test('native Stop interrupts a real backoff before the next provider request', () => withRt(
  new AgentTurnRunner({ model: 'gpt-4o', llm: deltaLlm([[], [{ content: 'must not run' }]]) }), async rt => {
    const s = await rt.openSession('backoff')
    const events: DaemonEvent[] = []
    await rt.submitTurn(s.sessionKey, 'go', event => {
      events.push(event)
      if (event.payload.kind === 'network_retry') rt.cancelTurn(s.sessionKey)
    }, { userAuthored: true, nativeSocketTurn: true })
    expect(s.totalApiCalls).toBe(1)
    expect(events.some(e => e.payload.kind === 'network_retry')).toBe(true)
    expect(events.some(e => e.type === 'notification' && e.payload.level === 'error')).toBe(false)
    expect(events.filter(e => e.type === 'turn_end')).toMatchObject([{ payload: { cancelled: true } }])
  },
))

test('silent provider waits are delivered live and terminal errors are not lost in pre-content buffering', () => withTempDir(async dir => {
  const release = deferred<void>()
  const started = deferred<void>()
  const runner = new AgentTurnRunner({ model: 'test-model', llm: { async *stream() { started.resolve(); await release.promise; throw new Error('invalid request: test failure') } } })
  const rt = new InMemoryDaemonRuntime(runner, { sessionDirectory: join(dir, 'sessions') })
  const session = await rt.openSession('silent-provider')
  const events: DaemonEvent[] = []
  const turn = rt.submitTurn(session.sessionKey, 'continue', e => { events.push(e) })
  try {
    await started.promise
    expect(events.some(e => e.type === 'status_update' && e.payload.kind === 'provider_wait')).toBe(true)
  } finally { release.resolve(); await turn }
  expect(events.some(e => e.type === 'notification' && String(e.payload.message).includes('test failure'))).toBe(true)
  expect(events.some(e => e.type === 'status_update' && e.payload.kind === 'provider_ready')).toBe(true)
}))

test('proactive compaction metadata survives turn synchronization and blocks oversized inference', () => withTempDir(async dir => {
  let session!: DaemonSession
  let reductions = 0
  const events: DaemonEvent[] = []
  const runner = new AgentTurnRunner({
    model: 'gpt-test', llm: textLlm(), contextLimit: 100_000, maxTokens: 1000,
    reduceContext: async msgs => {
      reductions++
      expect(events.some(e => e.type === 'status_update' && e.payload.kind === 'compressing')).toBe(true)
      session.metadata.last_compaction = { reason: 'mid-turn-auto-compact', tokens_after: 10 }
      return { messages: msgs.slice(-1), tokensFreed: 150_000 }
    },
  })
  const rt = new InMemoryDaemonRuntime(runner, { sessionDirectory: join(dir, 'sessions') })
  session = await rt.openSession('compaction-metadata')
  session.messages = [{ role: 'user', content: 'historical output '.repeat(50_000) }]
  await rt.submitTurn(session.sessionKey, 'continue', e => { events.push(e) })
  expect(events.filter(e => e.type === 'status_update').map(e => e.payload.kind).filter(Boolean)).toEqual(['compressing', 'compaction', 'provider_wait', 'provider_ready'])
  expect(reductions).toBe(1)
  expect(session.metadata.last_compaction).toMatchObject({ reason: 'mid-turn-auto-compact' })
  expect(session.messages.some(m => String(m.content).includes('historical output'))).toBe(false)
}))

test("compaction is handed the turn's own session, so it reaches the provider that session uses", () => withTempDir(async dir => {
  const seen: string[] = []
  const runner = new AgentTurnRunner({
    model: 'gpt-test', llm: textLlm(), contextLimit: 100_000, maxTokens: 1000,
    reduceContext: async (msgs, _sig, owner) => { seen.push(`${owner.id}:${String(owner.metadata.provider_profile)}`); return { messages: msgs.slice(-1), tokensFreed: 150_000 } },
  })
  const rt = new InMemoryDaemonRuntime(runner, { sessionDirectory: join(dir, 'sessions') })
  const other = await rt.openSession('claude-code-task')
  other.metadata.provider_profile = 'claude-code'
  const mine = await rt.openSession('openrouter-task')
  mine.metadata.provider_profile = 'openrouter'
  mine.messages = [{ role: 'user', content: 'historical output '.repeat(50_000) }]
  await rt.submitTurn(mine.sessionKey, 'continue', () => {})
  expect(seen).toEqual([`${mine.id}:openrouter`])
}))

test('mid-turn compaction uses the active local route and its outbound gate, not the cloud session default', async () => {
  const cloud = capturingLlm(), local = capturingLlm('summary')
  const checked: string[] = []
  const summaries: string[] = []
  const session = mkSession('private-route', { model: 'cloud-model', metadata: { provider_profile: 'cloud' } })
  session.messages = [{ role: 'user', content: 'private history '.repeat(50_000) }]
  const runner = new AgentTurnRunner({
    model: 'cloud-model', llm: cloud.client,
    routeForSession: () => ({ ok: true, model: 'local-model', profile: 'private', trust: 'local', routeId: 'offline', reason: 'private',
      provider: { llm: local.client, contextLimit: () => 100_000, maxOutputTokens: () => 8192 } }),
    outboundGateForSession: () => ({ provider: 'cloud', trust: 'cloud', purpose: 'turn', gate: { async check(request) {
      checked.push(`${request.purpose}:${request.trust}:${request.provider}:${request.model}`)
      return { allow: true, decision: 'sent' }
    } } }),
    reduceContext: async (messages, signal, _owner, target) => {
      summaries.push(`${target?.model}:${target?.contextLimit}:${target?.maxOutputTokens}`)
      const summarize = compactionCompletionPort(target.llm, target.model, undefined, signal, target.provider)
      await summarize({ prompt: 'private history', maxTokens: 512, temperature: 0, stream: false })
      return { messages: messages.slice(-1), tokensFreed: 150_000 }
    },
  })
  await drainRun(runner, session, 'continue')
  expect(summaries).toEqual(['local-model:100000:8192'])
  expect(checked).toEqual(['compaction:local:private:local-model', 'turn:local:private:local-model'])
  expect(local.requests.map(r => r.model)).toEqual(['local-model', 'local-model'])
  expect(cloud.requests).toHaveLength(0)
  expect(session.model).toBe('cloud-model')
})

test('a pinned Opus turn never borrows the workspace window before or after Claude reports its own', async () => {
  const model = 'claude-code/opus'
  const usage = { inputTokens: 2_500, cacheReadTokens: 80_000, outputTokens: 100 }
  for (const reported of [undefined, 1_000_000, 120_000]) {
    let window: number | undefined
    let reductions = 0
    let calls = 0
    const llm: LlmClient = { async *stream() {
      if (++calls === 1) {
        window = reported
        yield { toolCalls: [toolCall('ReadFile', { file_path: 'test.txt' })], usage }
      } else yield { content: 'done' }
    } }
    const runner = new AgentTurnRunner({
      model: 'workspace-default', llm: textLlm(), contextLimit: 131_072, autoCompactThreshold: () => 0.6,
      resolveSessionProvider: () => ({ llm, contextLimit: () => window }),
      permissionMode: 'accept-all', tools: [readTool], toolExecutor: { execute: async () => 'ok' },
      reduceContext: async messages => { reductions++; return { messages, tokensFreed: 0, nothingToCompact: true } },
    })
    const session = mkSession('pinned-opus', { model, metadata: { provider_profile: 'claude-code' } })
    // Keep the first request below 60% of the workspace window; the second is calibrated
    // against Claude's measured 82.5k input, including cached tokens.
    session.messages = [{ role: 'user', content: 'previous conversation '.repeat(8_000) }]
    const events = await drainRun(runner, session, 'continue')
    expect(calls).toBe(2)
    expect(reductions).toBe(reported === 120_000 ? 1 : 0)
    const status = events.find(e => e.type === 'status_update' && e.payload.context_tokens === 82_600)
    expect(status).toBeDefined()
    expect(status?.payload.max_context).toBe(reported)
  }
})

test('a model whose output ceiling is half its window is not compacted at 40% full, and its reply is fitted to the room left', async () => {
  const win = 524_288
  const ceiling = 262_144
  const requested: (number | undefined)[] = []
  let reductions = 0
  const runner = new AgentTurnRunner({
    model: 'mistral-large-4', contextLimit: win, maxOutputTokens: () => ceiling, autoCompactThreshold: () => 0.8,
    llm: { async *stream(req) { requested.push(req.maxTokens); yield { content: 'done' } } },
    reduceContext: async msgs => { reductions += 1; return { messages: msgs, tokensFreed: 0 } },
  })
  await withRt(runner, async rt => {
    const s = await rt.openSession('half-window-output')
    const chunk = 'historical output line with some words '
    const perChunk = estimateContextTokens([{ role: 'user', content: chunk.repeat(1000) }], { model: 'mistral-large-4' }) / 1000
    s.messages = [{ role: 'user', content: chunk.repeat(Math.ceil(win * 0.4 / perChunk)) }]
    await rt.submitTurn(s.sessionKey, 'continue', () => {})
    expect(reductions).toBe(0)
    expect(requested).toHaveLength(1)
    expect(requested[0]).toBe(ceiling)
    s.messages = [{ role: 'user', content: chunk.repeat(Math.ceil(win * 0.7 / perChunk)) }]
    await rt.submitTurn(s.sessionKey, 'continue', () => {})
    expect(reductions).toBe(0)
    expect(requested[1]).toBeLessThan(ceiling)
    expect(requested[1]).toBeGreaterThan(win * 0.25)
  }, { model: 'mistral-large-4' })
})

test('goal evidence resolves a real completed tool call before the next provider inference', () => withTempDir(async root => {
  const registry = new ToolRegistry()
  let rt!: InMemoryDaemonRuntime
  registerGoalTools(registry, {
    sessionId: c => String(c.sessionId), metadata: c => c.metadata, isHumanTurn: () => true, currentRound: () => undefined,
    evidenceExecution: (c, id) => findGoalEvidenceExecution(rt.listSessions().find(r => r.id === c.sessionId)?.toolExecutions ?? [], id),
  })
  registry.register(mkTool('CompareArtifacts', 'Compare two test artifacts', { type: 'object', properties: {} }), () => ({ exit_code: 0 }))
  let calls = 0
  let s!: DaemonSession
  const runner = new AgentTurnRunner({
    model: 'gpt-4o', permissionMode: 'accept-all', toolExecutor: registry, tools: registry.definitions(),
    llm: { async *stream() {
      calls++
      const goal = getGoal(s.metadata, s.id)!
      if (calls === 1) yield { toolCalls: [toolCall('CompareArtifacts', {}, 'artifact-proof')] }
      else if (calls === 2) yield { toolCalls: [toolCall('update_goal', { goal_id: goal.id, revision: goal.revision, action: 'record_evidence', criterion_id: 'equal', tool_call_id: 'artifact-proof', evidence_summary: 'Comparison exited zero' }, 'record-proof')] }
      else if (calls === 3) { expect(goal.criteria?.[0]?.evidence?.toolCallId).toBe('artifact-proof'); yield { toolCalls: [toolCall('update_goal', { goal_id: goal.id, revision: goal.revision, action: 'complete' }, 'complete-goal')] } }
      else yield { content: 'Completed with comparison evidence.' }
    } },
  })
  rt = new InMemoryDaemonRuntime(runner, { model: 'gpt-4o', currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
  s = await rt.openSession('evidence-flow')
  createGoal(s.metadata, s.id, { objective: 'Match the artifacts', criteria: [{ id: 'equal', description: 'Artifacts match' }] }, Date.now())
  await rt.submitTurn(s.sessionKey, 'Verify and finish', () => {})
  expect(s.toolExecutions[1]).toMatchObject({ result: expect.stringContaining('artifact-proof') })
  expect(s.toolExecutions).toHaveLength(3)
  expect(getGoal(s.metadata, s.id)?.phase).toBe('complete')
  expect(calls).toBe(4)
  const reloaded = await new InMemoryDaemonRuntime(undefined, { model: 'gpt-4o', currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
    .openSession(s.id, s.agentId, { resume: true, cwd: s.cwd })
  expect(getGoal(reloaded.metadata, reloaded.id)?.criteria?.[0]?.evidence).toMatchObject({ toolCallId: 'artifact-proof', summary: 'Comparison exited zero' })
}))

test('goal tools update the live session before the next inference and preserve intervening human edits on failure', async () => {
  const registry = new ToolRegistry()
  registerGoalTools(registry, { sessionId: c => String(c.sessionId), metadata: c => c.metadata, isHumanTurn: () => true, currentRound: () => undefined })
  let s!: DaemonSession
  let calls = 0
  const runner = new AgentTurnRunner({
    model: 'gpt-4o', permissionMode: 'accept-all', toolExecutor: registry, tools: registry.definitions(),
    llm: { async *stream() {
      const goal = getGoal(s.metadata, s.id)!
      if (++calls === 1) { yield { toolCalls: [toolCall('update_goal', { goal_id: goal.id, revision: goal.revision, action: 'edit', objective: 'Optimize TPU kernels' }, 'edit-goal')] }; return }
      expect(goal.objective).toBe('Optimize TPU kernels')
      editGoal(s.metadata, s.id, goal, { objective: 'Human revised objective' }, Date.now())
      throw new Error('provider unavailable after goal edit')
    } },
  })
  s = await new InMemoryDaemonRuntime(runner, { model: 'gpt-4o' }).openSession('live-goal', 'default')
  createGoal(s.metadata, s.id, { objective: 'Old review goal' }, Date.now())
  let observed = false
  try {
    for await (const e of runner.run(s, 'change the goal', new AbortController().signal)) {
      if (e.type === 'tool_result') { expect(getGoal(s.metadata, s.id)?.objective).toBe('Optimize TPU kernels'); observed = true }
    }
  } catch (err) { expect(String(err)).toContain('provider unavailable') }
  expect(observed).toBe(true)
  expect(getGoal(s.metadata, s.id)?.objective).toBe('Human revised objective')
})

test('a vendor-prefixed model id runs without being read as a routing prefix', async () => {
  const runner = new AgentTurnRunner({ llm: textLlm(), model: 'stealth/ox-alpha', providerOverrides: { provider: 'openrouter' } })
  const events = await drainRun(runner, mkSession('session-openrouter', { sessionKey: 'test', model: 'stealth/ox-alpha' }), 'hi')
  const status = events.find(e => e.type === 'status_update')
  expect(status).toBeDefined()
  expect((status as unknown as { payload: Record<string, unknown> }).payload).not.toHaveProperty('max_context')
})

test.each([false, true])('agent turn runner fires extension hooks with session selection=%s', async useFactory => {
  const { HookRunner } = await import('../src/extensions/hooks.js')
  const hookRunner = new HookRunner()
  const fired: string[] = []
  hookRunner.register('on_turn_start', p => { fired.push(`start:${String(p.model ?? '')}`) })
  hookRunner.register('on_turn_end', () => { fired.push('end') })
  const runner = new AgentTurnRunner({
    ...(useFactory ? { hookRunnerForSession: (s: DaemonSession) => { expect(s.cwd).toBe(process.cwd()); return hookRunner } } : { hookRunner }),
    llm: textLlm(), model: 'hook-model',
  })
  await drainRun(runner, mkSession('hook-session', { sessionKey: 'hook-key', model: 'hook-model' }), 'hi')
  expect(fired).toEqual(['start:hook-model', 'end'])
})

test('agent turn runner resolves output capacity for the session model after explicit max tokens', async () => {
  const s = mkSession('model-cap-session', { sessionKey: 'model-cap', model: 'pinned-model' })
  const cat = capturingLlm()
  const lookedUp: string[] = []
  await drainRun(new AgentTurnRunner({ llm: cat.client, maxOutputTokens: m => { lookedUp.push(m); return 65_536 }, model: 'global-model' }), s, 'hi')
  expect(lookedUp).toEqual(['pinned-model'])
  expect(cat.requests[0]?.maxTokens).toBe(65_536)

  const exp = capturingLlm()
  await drainRun(new AgentTurnRunner({ llm: exp.client, maxOutputTokens: () => 65_536, maxTokens: 8_192, model: 'global-model' }), { ...s, id: 'explicit-cap-session', messages: [] }, 'hi')
  expect(exp.requests[0]?.maxTokens).toBe(8_192)
})

test('agent turn runner maps portable loop events and supplied live capacity to daemon v35 events', async () => {
  const runner = new AgentTurnRunner({ contextLimit: 128_000, llm: textLlm(), model: 'gpt-4o' })
  const s = mkSession('session-1', { sessionKey: 'test' })
  const events = await drainRun(runner, s, 'say hello')
  expect(events).toEqual([
    { type: 'status_update', payload: { kind: 'provider_wait', text: 'Waiting for model response…', prompt_tokens: expect.any(Number) } },
    { type: 'status_update', payload: { kind: 'provider_ready', text: '' } },
    { type: 'text_part', payload: { text: 'Hello from the real loop.' } },
    { type: 'status_update', payload: { model: 'gpt-4o', usage: { inputTokens: 3, outputTokens: 5 }, total_input_tokens: 3, total_output_tokens: 5, input_tokens: 3, output_tokens: 5, total_tokens: 8, context_tokens: 8, max_context: 128_000, llm_duration_ms: expect.any(Number), ttft_ms: expect.any(Number) } },
    { type: 'status_update', payload: { model: 'gpt-4o', usage: { inputTokens: 3, outputTokens: 5 }, usage_complete: true, stop_reason: 'completed', tool_calls: 0, api_calls: 1, calls: 1, total_input_tokens: 3, total_output_tokens: 5, input_tokens: 3, output_tokens: 5, total_tokens: 8, context_tokens: 59, max_context: 128_000, mode: 'code', plan_mode: false } },
  ])
  expect(events[1]?.payload).not.toHaveProperty('tokens_per_second')
  expect(runner.stateFor('session-1')?.messages.map(m => m.role)).toEqual(['user', 'assistant'])
  expect(s.extra.runtime_telemetry).toMatchObject({ cacheTelemetryKnown: false, llmSteps: 1, llmDurationMs: expect.any(Number), toolSteps: 0, toolDurationMs: 0, ttftSamples: 1, ttftTotalMs: expect.any(Number) })
})

test('agent turn runner keeps live context monotonic when a later round is fully cached', async () => {
  const runner = new AgentTurnRunner({
    llm: deltaLlm([
      [{ toolCalls: [toolCall('ReadFile', {}, 'cached-read')], usage: { inputTokens: 100, outputTokens: 10 } }],
      [{ content: 'done', usage: { inputTokens: 5, outputTokens: 2, cacheReadTokens: 100 } }],
    ]),
    model: 'gpt-4o', permissionMode: 'accept-all', toolExecutor: { execute: async () => 'file contents' }, tools: [readTool],
  })
  const s = mkSession('cached-context')
  const events = await drainRun(runner, s, 'read it')
  expect(events.filter(e => e.type === 'status_update' && e.payload.usage_complete === undefined && e.payload.context_tokens !== undefined).map(e => Number(e.payload.context_tokens))).toEqual([110, 107])
  expect(s.extra.runtime_telemetry).toMatchObject({ cacheTelemetryKnown: true, cacheReadTokens: 100, inputTokens: 5, cacheHitRate: 100 / 105 })
})

test('agent turn runner forwards tool arguments into capability refinement', async () => {
  const observed: Array<Readonly<Record<string, unknown>> | undefined> = []
  const runner = new AgentTurnRunner({
    llm: deltaLlm([[{ toolCalls: [toolCall('ReadFile', { file_path: 'README.md' }, 'read-args')] }], [{ content: 'done' }]]),
    model: 'gpt-4o', permissionMode: 'accept-all',
    toolCapabilities: (_n, _a, args) => { observed.push(args); return { concurrencySafe: true, interruptBehavior: 'cancel' } },
    toolExecutor: { execute: async () => 'body' }, tools: [mkTool('ReadFile', 'Read')],
  })
  await drainRun(runner, mkSession('capability-args'), 'read it')
  expect(observed).toContainEqual({ file_path: 'README.md' })
})

test('agent turn runner reports a model-scheduled next-turn mode in the terminal status event', async () => {
  const s = mkSession('mode-status')
  const registry = new ToolRegistry()
  registerInteractionModeTool(registry, { setMode({ mode }) { s.interactionMode = mode; s.planMode = mode === 'plan'; return { mode, planMode: s.planMode } } })
  const runner = new AgentTurnRunner({
    llm: deltaLlm([[{ toolCalls: [toolCall('SetInteractionModeTool', { mode: 'plan' }, 'mode-plan')] }], [{ content: 'Plan ready.' }]]),
    model: 'gpt-4o', permissionMode: 'accept-all', toolExecutor: registry, tools: registry.definitions(),
  })
  const events = await drainRun(runner, s, 'plan this')
  expect(events.at(-1)).toMatchObject({ type: 'status_update', payload: { mode: 'plan', plan_mode: true } })
  expect(readContextDeltas(s.metadata)).toEqual([expect.objectContaining({ layer: 'interaction-mode', value: 'plan' })])
})

test('agent turn runner synchronizes persisted daemon sessions for explicit resume', () => withRt(new AgentTurnRunner({ llm: textLlm(), model: 'gpt-4o' }), async rt => {
  await rt.submitTurn('tui:agent', 'persist this turn', () => {})
  const live = rt.sessionStatus('tui:agent')!
  expect(live.messages).toMatchObject([{ role: 'user', content: 'persist this turn' }, { role: 'assistant', content: 'Hello from the real loop.' }])
  expect(live).toMatchObject({ totalInputTokens: 3, totalOutputTokens: 5, turnCount: 1 })
  rt.evictSession('tui:agent')
  const resumed = await rt.openSession(live.id, undefined, { resume: true })
  expect(resumed).toMatchObject({ id: live.id, sessionKey: live.id, totalInputTokens: 3, totalOutputTokens: 5, turnCount: 1 })
  expect(resumed.messages.map(m => m.role)).toEqual(['user', 'assistant'])
}))

test('daemon session eviction releases resources owned by the evicted session id', async () => {
  const evicted: string[] = []
  const rt = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: '/workspace', onSessionEvict: id => evicted.push(id) })
  const active = await rt.openSession('tui:evict-owned')
  rt.evictSession(active.sessionKey)
  expect(evicted).toEqual([active.id])
  expect(rt.sessionStatus(active.sessionKey)).toBeUndefined()
})

test('agent turn runner keeps streamed and resumed transcripts aligned when a tool sentinel repeats', () => withRt(new AgentTurnRunner({
  llm: deltaLlm([
    [{ content: 'Reading now.' }, { toolCalls: [toolCall('ReadFile', { path: 'README.md' }, 'read-repeat')], usage: { inputTokens: 4, outputTokens: 2 } }],
    [{ content: 'Reading' }, { content: ' now.', usage: { inputTokens: 6, outputTokens: 2 } }],
  ]),
  model: 'gpt-4o', permissionMode: 'accept-all', toolExecutor: { async execute() { return 'file contents' } }, tools: [readTool],
}), async rt => {
  const events: DaemonEvent[] = []
  await rt.submitTurn('tui:sentinel', 'inspect it', e => events.push(e))
  expect(events.filter(e => e.type === 'text_part').map(e => e.payload.text)).toEqual(['Reading now.'])
  const live = rt.sessionStatus('tui:sentinel')!
  expect(live.messages.filter(m => m.role === 'assistant').map(m => m.content)).toEqual(['Reading now.'])
  expect(live).toMatchObject({ apiCallsComplete: true, totalApiCalls: 2, totalInputTokens: 10, totalOutputTokens: 4, usageComplete: true })
  rt.evictSession('tui:sentinel')
  const resumed = await rt.openSession(live.id, undefined, { resume: true })
  expect(resumed.messages.filter(m => m.role === 'assistant').map(m => m.content)).toEqual(['Reading now.'])
  expect(resumed).toMatchObject({ apiCallsComplete: true, totalApiCalls: 2, usageComplete: true })
}))

test('agent turn runner keeps file attachments provider-facing and preserves authored transcript text', async () => {
  const cap = capturingLlm()
  await withRt(new AgentTurnRunner({ llm: cap.client, model: 'gpt-4o' }), async (rt, dir) => {
    await Bun.write(join(dir, 'context.md'), 'first line\nsecond line')
    const canon = await realpath(dir)
    const events: DaemonEvent[] = []
    const authored = 'review @context.md'
    await rt.submitTurn('tui:attachment', authored, e => events.push(e))
    await rt.submitTurn('tui:attachment', 'continue', () => {})
    const firstUser = cap.requests[0]?.messages.find(m => m.role === 'user')
    expect(firstUser?.content).toContain('<attached_files>')
    expect(firstUser?.content).toContain('1 | first line\n2 | second line')
    expect(events.find(e => e.type === 'turn_begin')?.payload).toMatchObject({ text: authored, mentioned_files: [join(canon, 'context.md')] })
    const live = rt.sessionStatus('tui:attachment')!
    expect(live.messages[0]).toMatchObject({ role: 'user', content: expect.stringContaining('<attached_files>'), text: authored })
    rt.evictSession('tui:attachment')
    const resumed = await rt.openSession(live.id, undefined, { resume: true })
    expect(resumed.messages[0]).toMatchObject({ role: 'user', content: expect.stringContaining('<attached_files>'), text: authored })
  })
})

test('agent turn runner applies the selected agent prompt, model, and allowed tool surface', async () => {
  const cap = capturingLlm()
  const def = mkAgent('reviewer', { description: 'review code', systemPrompt: 'Review safely and explain findings.', model: 'gpt-4.1-mini', tools: ['ReadFile'], allowedTools: ['ReadFile'] })
  const runner = new AgentTurnRunner({ agentDefinitions: new Map([[def.name, def]]), llm: cap.client, model: 'gpt-4o', topK: 64, tools: [mkTool('ReadFile'), mkTool('WriteFile')] })
  await drainRun(runner, mkSession('agent-spec-session', { agentId: 'reviewer', sessionKey: 'agent-spec', model: '', workspace: '/tmp/agents/reviewer' }), 'inspect this')
  expect(cap.requests).toHaveLength(1)
  expect(cap.requests[0]?.model).toBe('gpt-4.1-mini')
  expect(cap.requests[0]?.topK).toBe(64)
  expect(cap.requests[0]?.messages[0]).toMatchObject({ role: 'system', content: 'Review safely and explain findings.' })
  expect(cap.requests[0]?.tools?.map(t => t.function.name)).toEqual(['ReadFile'])
})

test('resumed subagent history keeps its delegated policy and tool ceiling', async () => {
  const cap = capturingLlm()
  const def = mkAgent('reviewer', { description: 'review code', systemPrompt: 'Review safely.' })
  const runner = new AgentTurnRunner({
    agentDefinitions: new Map([[def.name, def]]), llm: cap.client, model: 'gpt-4o', permissionMode: 'accept-all',
    tools: ['ReadFile', 'WriteFile', 'NewlyRegisteredTool', 'SpawnAgents', 'SetInteractionModeTool'].map(n => mkTool(n)),
  })
  const s = mkSession('child-history-session', {
    agentId: 'reviewer', sessionKey: 'child-history', model: '', workspace: '/tmp/agents/reviewer',
    messages: [{ role: 'user', content: 'prior request' }, { role: 'assistant', content: 'prior answer', thinking: 'signed reasoning', thinking_signature: 'provider-signature' }],
    metadata: { delegated_permission_mode: 'plan', project_root: `${process.cwd()}/parent-project`, session_kind: 'subagent', toolsets: ['ReadFile'] },
  })
  await drainRun(runner, s, 'continue the review')
  expect(cap.requests[0]?.tools?.map(t => t.function.name)).toEqual(['ReadFile'])
  expect(cap.requests[0]?.messages.find(m => m.role === 'assistant')).toMatchObject({ thinking: 'signed reasoning', thinking_signature: 'provider-signature' })
  expect(s.metadata.permission_mode).toBe('plan')
  expect(s.metadata.project_root).toBe(`${process.cwd()}/parent-project`)
  expect(s.metadata.status).toBe('completed')
})

test('agent turn runner rejects an unknown selected profile before contacting the model', async () => {
  const cap = capturingLlm()
  const runner = new AgentTurnRunner({ agentDefinitions: new Map(), llm: cap.client, model: 'gpt-4o' })
  await expect(drainRun(runner, mkSession('unknown-agent-session', { agentId: 'missing-profile', sessionKey: 'unknown-agent', model: '', workspace: '/tmp/agents/missing-profile' }), 'do work'))
    .rejects.toThrow('is not a registered agent profile')
  expect(cap.requests).toEqual([])
})

test('plan and researcher modes enforce read-only tool ceilings and a non-YOLO permission mode', async () => {
  const tools = ['ReadFile', 'WriteFile', 'exec_command', 'SpawnAgents', 'SetInteractionModeTool'].map(n => mkTool(n))
  for (const mode of ['plan', 'researcher'] as const) {
    const cap = capturingLlm()
    const s = mkSession(`${mode}-restricted-session`, { interactionMode: mode, sessionKey: `${mode}-restricted`, model: '', planMode: mode === 'plan', workspace: `/tmp/agents/${mode}` })
    await drainRun(new AgentTurnRunner({ agentDefinitions: BUILTIN_AGENTS, llm: cap.client, model: 'gpt-4o', permissionMode: 'accept-all', tools }), s, 'inspect only')
    expect(cap.requests[0]?.tools?.map(t => t.function.name)).toEqual(['ReadFile', 'SetInteractionModeTool'])
    expect(s.metadata.permission_mode).toBe('plan')
    expect(String(cap.requests[0]?.messages[0]?.content)).toContain(mode === 'plan'
      ? 'You are an expert software architect and planner.'
      : 'You are a research assistant focused on understanding codebases.')
  }
})

test('objective mode applies its profile prompt, tool ceiling, and creator identity', async () => {
  const cap = capturingLlm()
  let bootstrapAgentId = ''
  const runner = new AgentTurnRunner({
    agentDefinitions: BUILTIN_AGENTS,
    bootstrapSystemPrompt: ({ agentId }) => { bootstrapAgentId = agentId; return `Catalog for ${agentId}` },
    llm: cap.client, model: 'gpt-4o', permissionMode: 'accept-all',
    tools: ['ReadFile', 'WriteFile', 'AskUserQuestionTool', 'SkillTool', 'SpawnAgents'].map(n => mkTool(n)),
  })
  await drainRun(runner, mkSession('objective-profile-session', { interactionMode: 'objective', sessionKey: 'objective-profile', model: '', workspace: '/tmp/agents/objective' }), 'reach the target')
  expect(bootstrapAgentId).toBe('objective')
  expect(cap.requests[0]?.tools?.map(t => t.function.name)).toEqual(['ReadFile', 'WriteFile', 'SpawnAgents'])
  const prompt = String(cap.requests[0]?.messages[0]?.content)
  expect(prompt).toContain('Catalog for objective')
  expect(prompt).toContain('You are an objective runner for hard engineering goals.')
  expect(prompt).not.toContain('Catalog for default')
})

test('session mode changes notify the host with the durable session id', async () => {
  const changes: Array<{ id: string; mode: string }> = []
  const rt = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: process.cwd(), onSessionModeChange: (id, mode) => changes.push({ id, mode }) })
  const active = await rt.openSession('mode-callback')
  await rt.setSessionMode('mode-callback', 'researcher')
  expect(changes).toEqual([{ id: active.id, mode: 'researcher' }])
})

test('agent turn runner caches a native bootstrap prompt only for the same workspace, model, agent, and tools', async () => {
  const cap = capturingLlm()
  let calls = 0
  const runner = new AgentTurnRunner({ llm: cap.client, model: 'gpt-4o', bootstrapSystemPrompt: ({ model, session }) => { calls += 1; return `Bootstrap ${model} in ${session.cwd}` } })
  const s = mkSession('bootstrap-session', { cwd: '/workspace/bootstrap', sessionKey: 'bootstrap' })
  await drainRun(runner, s, 'first')
  await drainRun(runner, s, 'second')
  expect(calls).toBe(1)
  expect(cap.requests).toHaveLength(2)
  expect(cap.requests[0]?.messages[0]).toMatchObject({ role: 'system', content: 'Bootstrap gpt-4o in /workspace/bootstrap' })
  expect(cap.requests[1]?.messages[0]).toMatchObject({ role: 'system', content: 'Bootstrap gpt-4o in /workspace/bootstrap' })
  await drainRun(runner, { ...s, agentId: 'reviewer', id: 'reviewer-bootstrap-session' }, 'review')
  expect(calls).toBe(2)
})

test('agent turn runner keeps generated prompts request-only while preserving caller-owned system messages', async () => {
  const cap = capturingLlm()
  const runner = new AgentTurnRunner({ bootstrapSystemPrompt: () => 'generated daemon bootstrap', llm: cap.client, model: 'gpt-4o' })
  const s = mkSession('request-only-session', { cwd: '/workspace/request-only', sessionKey: 'request-only', messages: [{ role: 'system', content: 'caller-owned system instruction' }] })
  await drainRun(runner, s, 'first')
  await drainRun(runner, s, 'second')
  expect(cap.requests).toHaveLength(2)
  for (const req of cap.requests) expect(req.messages.filter(m => m.role === 'system')).toEqual([{ role: 'system', content: 'generated daemon bootstrap' }, { role: 'system', content: 'caller-owned system instruction' }])
  expect(s.messages.filter(m => m.role === 'system')).toEqual([{ role: 'system', content: 'caller-owned system instruction' }])
})

test('agent turn runner preserves legacy system messages without guessing their provenance', async () => {
  const cap = capturingLlm()
  const runner = new AgentTurnRunner({ bootstrapSystemPrompt: () => 'generated daemon bootstrap', llm: cap.client, model: 'gpt-4o' })
  const s = mkSession('legacy-prompt-session', {
    cwd: '/workspace/legacy-prompt', sessionKey: 'legacy-prompt', turnCount: 1,
    messages: [{ role: 'system', content: 'generated daemon bootstrap' }, { role: 'system', content: 'caller-owned system instruction' }, { role: 'user', content: 'old request' }, { role: 'assistant', content: 'old response' }],
  })
  await drainRun(runner, s, 'continue')
  expect(cap.requests[0]?.messages.filter(m => m.role === 'system')).toEqual([{ role: 'system', content: 'generated daemon bootstrap' }, { role: 'system', content: 'generated daemon bootstrap' }, { role: 'system', content: 'caller-owned system instruction' }])
  expect(s.messages.filter(m => m.role === 'system')).toEqual([{ role: 'system', content: 'generated daemon bootstrap' }, { role: 'system', content: 'caller-owned system instruction' }])
})

test('agent turn runner invalidates its bootstrap cache when the visible tool surface changes', async () => {
  const cap = capturingLlm()
  let calls = 0
  const defs = new Map<string, AgentDefinition>([['default', mkAgent('default', { tools: ['ReadFile'] })]])
  const runner = new AgentTurnRunner({
    agentDefinitions: defs, bootstrapSystemPrompt: ({ tools }) => { calls += 1; return `Tools: ${(tools ?? []).map(t => t.function.name).join(',')}` },
    llm: cap.client, model: 'gpt-4o', tools: [mkTool('ReadFile'), mkTool('WriteFile')],
  })
  const s = mkSession('tool-cache-session', { cwd: '/workspace/tool-cache', sessionKey: 'tool-cache' })
  await drainRun(runner, s, 'read')
  defs.set('default', mkAgent('default', { tools: ['WriteFile'] }))
  await drainRun(runner, s, 'write')
  expect(calls).toBe(2)
  expect(cap.requests[0]?.messages[0]?.content).toContain('Tools: ReadFile')
  expect(cap.requests[1]?.messages[0]?.content).toContain('Tools: WriteFile')
})

test('agent turn runner rekeys its bootstrap cache when plan mode or the addendum changes', async () => {
  const cap = capturingLlm()
  let calls = 0
  const runner = new AgentTurnRunner({
    bootstrapSystemPrompt: ({ session }) => { calls += 1; return `Bootstrap plan=${session.planMode === true} addendum=${session.systemPromptAddendum ?? ''}` },
    llm: cap.client, model: 'gpt-4o',
  })
  const s = mkSession('rekey-session', { cwd: '/workspace/rekey', sessionKey: 'rekey' })
  await drainRun(runner, s, 'first')
  await drainRun(runner, s, 'second')
  expect(calls).toBe(1)
  s.planMode = true
  await drainRun(runner, s, 'third')
  expect(calls).toBe(2)
  expect(cap.requests[2]?.messages[0]?.content).toContain('plan=true')
  s.systemPromptAddendum = 'Channel workspace notes.'
  await drainRun(runner, s, 'fourth')
  expect(calls).toBe(3)
  expect(cap.requests[3]?.messages[0]?.content).toContain('addendum=Channel workspace notes.')
})

test('agent turn runner includes a trusted session system-prompt addendum', async () => {
  const cap = capturingLlm()
  await drainRun(new AgentTurnRunner({ llm: cap.client, model: 'gpt-4o' }), mkSession('channel-workspace-session', { cwd: '/workspace/channel', sessionKey: 'channel-workspace', systemPromptAddendum: 'Channel workspace: use the current daily notes.' }), 'recall channel context')
  const sys = cap.requests[0]?.messages[0]
  expect(sys?.role).toBe('system')
  expect(sys?.content).toBe('Channel workspace: use the current daily notes.')
})

test('agent turn runner injects project-scoped persistent memory and exposes its project root to tools', () => withTempDir(async root => {
  const memory = new AgentMemory({ globalDirectory: join(root, 'global'), projectRoot: root })
  await memory.write('project', 'MEMORY.md', 'The project requires Bun-native persistence.')
  const selfMemory = new AgentSelfMemory({ agentId: 'default', directory: join(root, 'self-memory'), projectRoot: root })
  await selfMemory.learn('The user prefers direct status reports', 'user_taste')
  const cap = capturingLlm()
  const runner = new AgentTurnRunner({ agentMemory: () => memory, agentSelfMemory: () => selfMemory, llm: cap.client, model: 'gpt-4o' })
  const s = mkSession('memory-session', { cwd: root, sessionKey: 'memory' })
  await drainRun(runner, s, 'recall it')
  const init = cap.requests[0]?.messages[0]
  expect(init?.role).toBe('system')
  const content = typeof init?.content === 'string' ? init.content : ''
  expect(content).toContain('The project requires Bun-native persistence.')
  expect(content).toContain('The user prefers direct status reports')
  expect(runner.stateFor(s.id)?.metadata.project_root).toBe(root)
}))

test('the system prompt stays byte-identical across turns; memory written mid-session rides with the next message', () => withTempDir(async root => {
  const memory = new AgentMemory({ globalDirectory: join(root, 'global'), projectRoot: root })
  await memory.write('global', 'EXPERIENCES.md', 'Bun tests run offline.')
  const selfMemory = new AgentSelfMemory({ agentId: 'default', directory: join(root, 'self-memory'), projectRoot: root })
  await selfMemory.learn('The user prefers direct status reports', 'user_taste')
  const cap = capturingLlm()
  const runner = new AgentTurnRunner({ agentMemory: () => memory, agentSelfMemory: () => selfMemory, llm: cap.client, model: 'gpt-4o' })
  const s = mkSession('stable-prefix-session', { cwd: root, sessionKey: 'stable-prefix' })
  await drainRun(runner, s, 'first question')
  await memory.append('global', 'EXPERIENCES.md', 'Claude Code quotes of tool-call tags are parsed as calls.')
  await selfMemory.learn('The user wants numbers, not adjectives', 'user_taste')
  await drainRun(runner, s, 'second question')
  await drainRun(runner, s, 'third question')

  const [first, second, third] = cap.requests
  const sysOf = (r?: CompletionRequest) => r?.messages.filter(m => m.role === 'system').map(m => m.content)
  expect(sysOf(second)).toEqual(sysOf(first))
  expect(sysOf(third)).toEqual(sysOf(first))
  expect(String(sysOf(first))).toContain('Bun tests run offline.')
  expect(String(sysOf(second))).not.toContain('tool-call tags')
  const conv = (r?: CompletionRequest) => r?.messages.filter(m => m.role !== 'system') ?? []
  expect(conv(second).slice(0, 2) as unknown[]).toEqual([...conv(first), { role: 'assistant', content: 'configured agent reply' }].slice(0, 2))
  const secondUser = String(conv(second).at(-1)?.content)
  expect(secondUser.startsWith('<turn-context>')).toBe(true)
  expect(secondUser).toContain('Claude Code quotes of tool-call tags are parsed as calls.')
  expect(secondUser).not.toContain('Bun tests run offline.')
  expect(secondUser).toContain('The user wants numbers, not adjectives')
  expect(secondUser.endsWith('second question')).toBe(true)
  expect(String(conv(first).at(-1)?.content)).toBe('first question')
  expect(String(conv(third).at(-1)?.content)).toBe('third question')
  const secondRec = s.messages.find(m => m.role === 'user' && String(m.content).endsWith('second question')) as Record<string, unknown> | undefined
  expect(secondRec?.displayText ?? secondRec?.text).toBe('second question')
}))

test('session memory controls reach provider assembly without removing mandatory context', () => withTempDir(async root => {
  const memory = new AgentMemory({ globalDirectory: join(root, 'global'), projectRoot: root })
  await memory.write('project', 'MEMORY.md', 'EXCLUDED_PRIVATE_FACT')
  await memory.write('project', 'KNOWLEDGE.md', 'VISIBLE_KNOWLEDGE')
  const cap = capturingLlm()
  const s = mkSession('controls-session', {
    cwd: root, sessionKey: 'controls', systemPromptAddendum: 'MANDATORY_CONTEXT',
    metadata: { context_controls: { version: 1, revision: 1, pins: [{ scope: 'project', path: 'saved.md', content: 'PINNED_FACT' }], excluded: [{ scope: 'project', path: 'MEMORY.md' }] } },
  })
  await drainRun(new AgentTurnRunner({ agentMemory: () => memory, llm: cap.client, model: 'gpt-4o' }), s, 'recall')
  const sys = String(cap.requests[0]?.messages[0]?.content)
  expect(sys).toContain('PINNED_FACT')
  expect(sys).toContain('VISIBLE_KNOWLEDGE')
  expect(sys).toContain('MANDATORY_CONTEXT')
  expect(sys).not.toContain('EXCLUDED_PRIVATE_FACT')
  expect(s.requestScaffold?.memorySources?.some(src => src.path === 'KNOWLEDGE.md')).toBe(true)
  expect(s.requestScaffold?.memorySources?.some(src => src.scope === 'project' && src.path === 'MEMORY.md')).toBe(false)
}))

test('agent turn runner captures explicit workflow instructions before building the memory prompt', () => withTempDir(async root => {
  const memory = new AgentMemory({ globalDirectory: join(root, 'global'), projectRoot: root })
  const cap = capturingLlm()
  const instruction = 'Remember that every release needs a Bun test run.'
  await drainRun(new AgentTurnRunner({ agentMemory: () => memory, llm: cap.client, model: 'gpt-4o' }), mkSession('workflow-session', { cwd: root, sessionKey: 'workflow' }), instruction)
  const sys = cap.requests[0]?.messages[0]
  expect(sys?.role).toBe('system')
  expect(typeof sys?.content === 'string' ? sys.content : '').toContain(instruction)
}))

test('agent turn runner feeds canonical turn lifecycle records to the audit subsystem', async () => {
  const collector = new InMemoryCollector()
  await drainRun(new AgentTurnRunner({ llm: textLlm(), model: 'gpt-4o', auditEmitter: new AuditEmitter({ collector }) }), mkSession('audit-session', { activeTurnId: 'audit-turn', sessionKey: 'audit' }), 'audit this turn')
  expect(collector.getEvents().map(e => e.toRecord().event_type)).toEqual(['turn_start', 'turn_end'])
  expect(collector.getEvents()[0]?.toRecord().session_id).toBe('audit-session')
})

test('agent turn runner routes AskUserQuestionTool through the native daemon reply board', async () => {
  const board = new DaemonInteractionBoard()
  const s = mkSession('ask-session', { activeTurnId: 'ask-turn', sessionKey: 'ask' })
  const qEvents: DaemonEvent[] = []
  const release = board.bind(s.id, e => { qEvents.push(e); if (e.type === 'question_request') queueMicrotask(() => board.respondQuestion(String(e.payload.id), { answer: 'yes' })) })
  try {
    const events = await drainRun(new AgentTurnRunner({ interactions: board, llm: askUserLlm(), model: 'gpt-4o', tools: [mkTool('AskUserQuestionTool', 'ask', { type: 'object' })] }), s, 'need a choice')
    expect(qEvents).toEqual([expect.objectContaining({ type: 'question_request', payload: expect.objectContaining({ questions: [expect.objectContaining({ question: 'Which database?' })] }) })])
    expect(events).toEqual(expect.arrayContaining([
      expect.objectContaining({ type: 'tool_result', payload: expect.objectContaining({ name: 'AskUserQuestionTool', permitted: true, result: expect.stringContaining('"answer":"yes"'), return_value: expect.stringContaining('"answer":"yes"'), display_blocks: [] }) }),
      { type: 'text_part', payload: { text: 'Thanks for the answer.' } },
    ]))
    expect(s.messages.find(m => m.role === 'tool')?.content).toContain('"answer":"yes"')
    expect(s.extra.runtime_telemetry).toMatchObject({ llmSteps: 0, toolSteps: 1, toolDurationMs: expect.any(Number) })
  } finally { release() }
})

test('a plain AskUserQuestionTool call carries its choices to the client as clickable options', async () => {
  const board = new DaemonInteractionBoard()
  const s = mkSession('ask-options', { activeTurnId: 'ask-turn' })
  const requests: DaemonEvent[] = []
  const release = board.bind(s.id, e => {
    if (e.type !== 'question_request') return
    requests.push(e)
    queueMicrotask(() => board.respondQuestion(String(e.payload.id), { answer: 'Run the script, then the tests (Recommended)' }))
  })
  try {
    await drainRun(new AgentTurnRunner({
      interactions: board, model: 'gpt-4o', tools: [mkTool('AskUserQuestionTool', 'ask', { type: 'object' })],
      llm: askUserLlm({ question: 'D-F7 is the last unapplied fix and the file is too large for the edit tool. How should it land?', options: ['Run the script, then the tests (Recommended)', 'You apply it yourself', ' ', 'Leave D-F7 open and revert the test rewrite'] }),
    }), s, 'finish r8')
    const q = (requests[0]?.payload.questions as Array<Record<string, unknown>>)[0]
    expect(q).toMatchObject({ options: ['Run the script, then the tests (Recommended)', 'You apply it yourself', 'Leave D-F7 open and revert the test rewrite'], allow_free_form: true })
    expect(s.messages.find(m => m.role === 'tool')?.content).toContain('Run the script, then the tests')
  } finally { release() }
})

test('agent turn runner preserves a mode delta appended while its turn is active', async () => {
  const g = gatedLlm()
  try {
    await withRt(new AgentTurnRunner({ llm: g.client, model: 'gpt-4o' }), async rt => {
      const active = rt.submitTurn('tui:mode-race', 'first prompt', () => {})
      await waitUntil(g.started)
      await rt.setSessionMode('tui:mode-race', 'researcher')
      g.release()
      await active
      expect(readContextDeltas(rt.sessionStatus('tui:mode-race')!.metadata)).toEqual([expect.objectContaining({ layer: 'interaction-mode', value: 'researcher' })])
    })
  } finally { g.release() }
})

test('a goal re-arm marker written while a turn runs survives that turn being aborted by a forced restart', async () => {
  const g = gatedLlm()
  try {
    await withRt(new AgentTurnRunner({ llm: g.client, model: 'gpt-4o' }), async (rt, dir) => {
      const active = rt.submitTurn('tui:rearm-race', 'goal round', () => {})
      await waitUntil(g.started)
      const s = rt.sessionStatus('tui:rearm-race')!
      const marker = { goal_id: 'goal-1', revision: 1, at: Date.now() }
      s.metadata.goal_rearm_after_restart = marker
      await rt.flushSessions()
      rt.cancelAllTurns()
      g.release()
      await active
      await rt.flushSessions()
      expect(s.metadata.goal_rearm_after_restart).toEqual(marker)
      const saved = await new DaemonTranscriptStore({ directory: join(dir, 'sessions') }).load(s.id)
      expect(saved?.metadata.goal_rearm_after_restart).toEqual(marker)
    })
  } finally { g.release() }
})

test('agent turn runner consumes a queued context delta exactly once', async () => {
  const cap = capturingLlm()
  await withRt(new AgentTurnRunner({ llm: cap.client, model: 'gpt-4o' }), async rt => {
    const opened = await rt.openSession('tui:mode-once')
    appendContextDelta(opened.metadata, { at: 1, layer: 'interaction-mode', value: 'researcher' })
    await rt.submitTurn('tui:mode-once', 'first prompt', () => {})
    const s = rt.sessionStatus('tui:mode-once')!
    expect(lastUser(cap.requests[0])).toContain('[Context updated]\n- interaction mode: researcher')
    expect(cap.requests[0]?.messages.some(m => m.role === 'system' && String(m.content).includes('[Context updated]'))).toBe(false)
    expect(readContextDeltas(s.metadata)).toEqual([])
    await rt.submitTurn('tui:mode-once', 'second prompt', () => {})
    expect(lastUser(cap.requests[1])).toBe('second prompt')
    expect(cap.requests[1]?.messages.filter(m => m.content.toString().includes('[Context updated]'))).toHaveLength(1)
    expect(readContextDeltas(s.metadata)).toEqual([])
  })
})

test('agent turn runner preserves external undo edits across turns', () => withRt(new AgentTurnRunner({ llm: textLlm(), model: 'gpt-4o' }), async rt => {
  await rt.submitTurn('tui:undo', 'first prompt', () => {})
  const s = rt.sessionStatus('tui:undo')!
  expect(s.messages.map(m => m.role)).toEqual(['user', 'assistant'])
  s.messages.pop(); s.messages.pop()
  s.turnCount = Math.max(0, s.turnCount - 1)
  await rt.submitTurn('tui:undo', 'second prompt', () => {})
  expect(s.messages).toMatchObject([{ role: 'user', content: 'second prompt' }, { role: 'assistant', content: 'Hello from the real loop.' }])
  expect(s.turnCount).toBe(1)
}))

test('agent turn runner preserves idle steering appended to the session across turns', () => withRt(new AgentTurnRunner({ llm: textLlm(), model: 'gpt-4o' }), async rt => {
  await rt.submitTurn('tui:steer', 'first prompt', () => {})
  expect(rt.steerTurn('tui:steer', 'hold on')).toBe(true)
  const s = rt.sessionStatus('tui:steer')!
  expect(s.messages.at(-1)).toMatchObject({ role: 'user', content: '[steer from user]\nhold on' })
  await rt.submitTurn('tui:steer', 'second prompt', () => {})
  expect(s.messages.map(m => `${m.role}:${m.content}`)).toEqual(['user:first prompt', 'assistant:Hello from the real loop.', 'user:[steer from user]\nhold on', 'user:second prompt', 'assistant:Hello from the real loop.'])
}))

test('agent turn runner drops cached session state when the session is evicted', async () => {
  const runner = new AgentTurnRunner({ llm: textLlm(), model: 'gpt-4o' })
  await withRt(runner, async rt => {
    await rt.submitTurn('tui:drop', 'cache this state', () => {})
    const s = rt.sessionStatus('tui:drop')!
    expect(runner.stateFor(s.id)).toBeDefined()
    rt.evictSession('tui:drop')
    expect(runner.stateFor(s.id)).toBeUndefined()
  })
})

test('daemon session eviction aborts the in-flight turn and frees the session key', async () => {
  let runs = 0
  const runner = {
    async *run(_s: DaemonSession, _t: string, sig: AbortSignal): AsyncGenerator<DaemonEvent> {
      runs += 1
      if (runs > 1) { yield { type: 'text_part', payload: { text: 'replacement done' } }; return }
      yield { type: 'text_part', payload: { text: 'gated' } }
      await new Promise<void>(r => { if (sig.aborted) r(); else sig.addEventListener('abort', () => r(), { once: true }) })
    },
  }
  await withRt(runner, async rt => {
    const firstEvents: DaemonEvent[] = []
    const first = rt.submitTurn('tui:evict-turn', 'long work', e => firstEvents.push(e))
    await waitUntil(() => runs === 1)
    rt.evictSession('tui:evict-turn')
    await first
    expect(firstEvents.find(e => e.type === 'turn_end')?.payload).toMatchObject({ cancelled: true })
    expect(rt.sessionStatus('tui:evict-turn')).toBeUndefined()
    const secondEvents: DaemonEvent[] = []
    await rt.submitTurn('tui:evict-turn', 'replacement turn', e => secondEvents.push(e))
    expect(secondEvents.filter(e => e.type === 'text_part').map(e => e.payload.text)).toEqual(['replacement done'])
    expect(secondEvents.some(e => `${e.payload.message ?? ''}`.includes('already active'))).toBe(false)
  })
})

test('daemon cancellation reports false when the session has no active turn', () => withRt(undefined, async rt => {
  await rt.openSession('tui:idle')
  expect(rt.cancelTurn('tui:idle')).toBe(false)
  expect(rt.cancelTurn('missing')).toBe(false)
  expect(rt.sessionStatus('tui:idle')?.cancelRequested).toBe(false)
}))

test('agent turn runner resolves per-turn thinking from keywords, ultra mode, and session defaults', async () => {
  const cases: Array<[string, string, Partial<DaemonSession>, Partial<ConstructorParameters<typeof AgentTurnRunner>[0]>, CompletionRequest['thinking']]> = [
    ['t-keyword', 'please ultrathink this change', {}, {}, { budgetTokens: 32_000, effort: 'high' }],
    ['t-ultra', 'a plain prompt', { ultraMode: true }, {}, { budgetTokens: 32_000, effort: 'high' }],
    ['t-defaults', 'a plain prompt', {}, { reasoningEffort: 'high', thinking: true, thinkingBudget: 24_576 }, { budgetTokens: 24_576, effort: 'high' }],
    ['t-off', 'a plain prompt', {}, {}, undefined],
  ]
  for (const [id, prompt, sOpts, rOpts, expected] of cases) {
    const cap = capturingLlm()
    await drainRun(new AgentTurnRunner({ llm: cap.client, model: 'gpt-4o', ...rOpts }), mkSession(id, sOpts), prompt)
    expect(cap.requests[0]?.thinking).toEqual(expected)
  }
})

test('agent turn runner persists per-message journal entries for crash recovery', async () => {
  const s = mkSession('journal-session')
  const entries: Array<{ readonly index: number; readonly role: unknown }> = []
  const journal: TranscriptMessageJournalAppend = (m: RawMessage, index: number) => { entries.push({ index, role: m.role }) }
  await drainRun(new AgentTurnRunner({ llm: textLlm(), model: 'gpt-4o' }), s, 'journal this turn', { journal })
  expect(entries).toEqual([{ index: 0, role: 'user' }, { index: 1, role: 'assistant' }])
  expect(s.messages.map(m => m.role)).toEqual(['user', 'assistant'])
})

test('a mid-turn compaction keeps journal indexes continuing the saved snapshot so a crash recovers the turn', () => withTempDir(async dir => {
  const store = new DaemonTranscriptStore({ directory: dir, currentProjectDirectory: '/project' })
  const sid = 'abcdefabcdef0011'
  const history: DaemonSession['messages'] = [{ role: 'user', content: 'historical output '.repeat(50_000) }, { role: 'assistant', content: 'historical answer' }]
  await Bun.write(store.pathFor(sid), JSON.stringify({ session_id: sid, generation: 1, turn_count: 1, messages: history }))
  const s = mkSession(sid, { messages: history.map(m => ({ ...m })), model: 'gpt-test', turnCount: 1 })
  const runner = new AgentTurnRunner({ model: 'gpt-test', llm: textLlm(), contextLimit: 100_000, maxTokens: 1000, reduceContext: async msgs => ({ messages: msgs.slice(-1), tokensFreed: 150_000 }) })
  const journalled: Array<{ readonly message: RawMessage; readonly index: number }> = []
  await drainRun(runner, s, 'continue', { journal: (message, index) => { journalled.push({ message, index }) } })
  for (const e of journalled) await store.appendMessage(sid, e.message, e.index)
  const recovered = await store.load(sid)
  expect(recovered?.messages.map(m => m.role)).toEqual(['user', 'assistant', 'user', 'assistant'])
  expect(recovered?.messages.slice(2).map(m => m.content)).toEqual(['continue', 'Hello from the real loop.'])
}))

test('deferred tool loading sends the core surface, not every registered schema', async () => {
  const registry = new ToolRegistry({ deferredToolLoading: true })
  const t = (name: string) => mkTool(name, name, { type: 'object', properties: {} })
  registry.register(t('ReadFile'), async () => 'ok')
  registry.register(t('ToolSearchTool'), async () => 'ok')
  for (let i = 0; i < 40; i += 1) registry.register(t(`Deferrable${i}`), async () => 'ok')
  const cap = capturingLlm()
  await withRt(new AgentTurnRunner({ llm: cap.client, model: 'gpt-4o', toolRegistry: registry, tools: registry.definitions() }), async rt => {
    await rt.openSession('deferred')
    await rt.submitTurn('deferred', 'hello', () => {})
    const sent = (cap.requests[0]?.tools ?? []).map(e => e.function.name)
    expect(sent).toContain('ReadFile')
    expect(sent).toContain('ToolSearchTool')
    expect(sent.some(n => n.startsWith('Deferrable'))).toBe(false)
    expect(sent.length).toBeLessThan(registry.definitions().length)
  })
})

test('an agent that cannot call ToolSearchTool gets its full surface under deferred loading', () => {
  const registry = new ToolRegistry({ deferredToolLoading: true })
  for (const n of ['ReadFile', 'ToolSearchTool', 'FileOutlineTool', 'AskUserQuestionTool']) registry.register(mkTool(n, n, { type: 'object', properties: {} }), async () => 'ok')
  const prof = (name: string, allowedTools: readonly string[] | null) => mkAgent(name, { description: name, source: 'built-in', maxDepth: 1, tools: ['ReadFile', 'ToolSearchTool', 'FileOutlineTool', 'AskUserQuestionTool'], allowedTools })
  const names = (tools: readonly ToolDefinition[]) => tools.map(e => e.function.name)
  expect(names(deferredSurfaceForAgent(registry, [], prof('reviewer', ['ReadFile', 'FileOutlineTool']), undefined))).toContain('FileOutlineTool')
  const searching = names(deferredSurfaceForAgent(registry, [], prof('default', null), undefined))
  expect(searching).toContain('ToolSearchTool')
  expect(searching).toContain('AskUserQuestionTool')
  expect(searching).not.toContain('FileOutlineTool')
  expect(names(deferredSurfaceForAgent(registry, [], prof('default', null), prof('plan', ['ReadFile', 'FileOutlineTool'])))).toContain('FileOutlineTool')
  const wildcard = prof('wildcard', ['ToolSearch*', 'FileOutlineTool'])
  expect(names(deferredSurfaceForAgent(registry, [], wildcard, undefined))).not.toContain('FileOutlineTool')
  const blocked = { ...wildcard, excludeTools: ['ToolSearchTool'] }
  expect(names(deferredSurfaceForAgent(registry, [], wildcard, blocked))).toContain('FileOutlineTool')
  registry.unregister('ToolSearchTool')
  expect(names(deferredSurfaceForAgent(registry, [], wildcard, undefined))).toContain('FileOutlineTool')
})

test('agent turn runner restarts a pre-content overload on the configured fallback model', async () => {
  const runner = new AgentTurnRunner({
    createLlmForModel: m => m === 'fallback-model' ? textLlm('fallback model reply', undefined) : textLlm(),
    fallbackModel: 'fallback-model',
    llm: { async *stream() { throw new Error('HTTP 529: provider is overloaded') } },
    model: 'primary-model', providerOverrides: { provider: 'ollama' },
  })
  const events = await drainRun(runner, mkSession('fallback-session', { sessionKey: 'fallback-key', model: 'primary-model' }), 'hi')
  const texts = events.filter(e => e.type === 'text_part').map(e => String(e.payload.text ?? '')).join('')
  expect(texts).toContain('fallback model reply')
  expect(texts).not.toContain('[Error:')
  expect(events.find(e => e.type === 'notification' && String(e.payload.message ?? '').includes('fallback model'))).toBeDefined()
})

test('agent turn runner does not fall back once content has streamed', async () => {
  const runner = new AgentTurnRunner({
    createLlmForModel: () => textLlm('fallback model reply', undefined), fallbackModel: 'fallback-model',
    llm: { async *stream() { yield { content: 'partial ' }; throw new Error('HTTP 529: provider is overloaded') } },
    model: 'primary-model', providerOverrides: { provider: 'ollama' },
  })
  const events = await drainRun(runner, mkSession('no-fallback-session', { sessionKey: 'no-fallback-key', model: 'primary-model' }), 'hi')
  const joined = events.filter(e => e.type === 'text_part').map(e => String(e.payload.text ?? '')).join('')
  expect(joined).toContain('partial')
  expect(joined).not.toContain('fallback model reply')
})

test('background turn origins do not inherit human or previous goal-round authority', () => withRt(new AgentTurnRunner({ llm: textLlm(), model: 'test-model' }), async rt => {
  const s = await rt.openSession('origin-test')
  await rt.submitTurn('origin-test', 'human task', () => {})
  expect(s.metadata.goal_turn_human).toBe(true)
  for (const origin of ['monitor', 'schedule'] as const) {
    s.metadata.goal_turn_round = 99
    await rt.submitTurn('origin-test', 'background evidence', () => {}, { origin })
    expect(s.metadata.goal_turn_human).toBe(false)
    expect(s.metadata.goal_turn_round).toBeUndefined()
    expect(s.metadata.turn_origin).toBe(origin)
  }
  await expect(rt.submitTurn('origin-test', 'invalid', () => {}, { origin: 'monitor', goalRound: 1 })).rejects.toThrow('authority')
  await rt.submitTurn('origin-test', 'human again', () => {})
  expect(s.metadata.goal_turn_human).toBe(true)
  expect(s.metadata.turn_origin).toBe('human')
}))

test('agent runner exposes output-limit stop reason through the daemon runtime', () => withRt(
  new AgentTurnRunner({ model: 'fixture-model', llm: { async *stream() { yield { content: 'Partial', finishReason: 'length' as const } } } }),
  async rt => {
    const events: DaemonEvent[] = []
    await rt.openSession('limited')
    await rt.submitTurn('limited', 'Continue', e => events.push(e))
    expect(events).toContainEqual(expect.objectContaining({ type: 'status_update', payload: expect.objectContaining({ stop_reason: 'output_limit' }) }))
  },
))

test('runtime tool inventory reflects live registration, deferral and agent filtering without calling the provider', async () => {
  const registry = new ToolRegistry({ deferredToolLoading: true })
  for (const n of ['ReadFile', 'WriteFile', 'Special', 'ToolSearchTool']) registry.register(mkTool(n, n), async () => 'ok')
  const cap = capturingLlm()
  const def = mkAgent('reviewer', { description: '', excludeTools: ['WriteFile'] })
  await withRt(new AgentTurnRunner({ llm: cap.client, model: 'fixture', toolRegistry: registry, tools: registry.definitions(), agentDefinitions: new Map([['reviewer', def]]) }), async rt => {
    await rt.openSession('inventory')
    const s = rt.sessionStatus('inventory')!
    s.agentId = 'reviewer'
    expect(rt.toolInventory('missing')).toBeUndefined()
    expect(rt.toolInventory('inventory')).toEqual([
      expect.objectContaining({ name: 'ReadFile', exposure: 'loaded' }),
      expect.objectContaining({ name: 'WriteFile', exposure: 'filtered' }),
      expect.objectContaining({ name: 'Special', exposure: 'deferred' }),
      expect.objectContaining({ name: 'ToolSearchTool', exposure: 'loaded' }),
    ])
    s.messages.push({ role: 'tool', content: '{"loaded_tool":"Special"}', tool_call_id: 'load' })
    expect(rt.toolInventory('inventory')?.find(t => t.name === 'Special')?.exposure).toBe('loaded')
    registry.unregister('Special')
    expect(rt.toolInventory('inventory')?.some(t => t.name === 'Special')).toBe(false)
    const staticReg = new ToolRegistry()
    staticReg.register(mkTool('ReadFile'), async () => 'ok')
    expect(new AgentTurnRunner({ llm: cap.client, model: 'fixture', toolRegistry: staticReg, tools: [] }).toolInventory(s)[0]?.exposure).toBe('unexposed')
    s.interactionMode = 'plan'
    expect(() => rt.toolInventory('inventory')).toThrow('enforcement profile')
    expect(cap.requests).toHaveLength(0)
  })
})

test('resume reconciles saved active agents against exact live worker ownership', () => withTempDir(async dir => {
  const opts = { sessionDirectory: dir, currentProjectDirectory: dir }
  const orig = new InMemoryDaemonRuntime(undefined, opts)
  const s = await orig.openSession('ownership')
  s.messages.push({ role: 'user', content: 'important work' }, { role: 'assistant', content: 'Working on it.' })
  s.metadata.xerxes_subagent_snapshots_v1 = [{ id: 'dead', status: 'running', summary: 'partial work' }, { id: 'alive', status: 'running' }, { id: 'done', status: 'completed', summary: 'finished report' }]
  await orig.flushSessions()
  const resumed = await new InMemoryDaemonRuntime(undefined, { ...opts, liveSubagentIds: () => ['alive'] }).openSession(s.id, undefined, { resume: true })
  expect(resumed.metadata.xerxes_subagent_snapshots_v1).toMatchObject([{ id: 'dead', status: 'interrupted', summary: 'partial work' }, { id: 'alive', status: 'running' }, { id: 'done', status: 'completed', summary: 'finished report' }])
}))

test('session telemetry keeps cache writes, and a step that rewrote the cache is a miss, not a hit', async () => {
  const runner = new AgentTurnRunner({
    llm: deltaLlm([
      [{ content: 'ok' }, { usage: { inputTokens: 10, outputTokens: 5, cacheReadTokens: 0, cacheCreationTokens: 90_000 } }],
      [{ content: 'ok' }, { usage: { inputTokens: 10, outputTokens: 5, cacheReadTokens: 90_000, cacheCreationTokens: 100 } }],
    ]),
    model: 'gpt-4o',
  })
  const s = mkSession('cache-telemetry')
  await drainRun(runner, s, 'one')
  expect(s.extra.runtime_telemetry).toMatchObject({ cacheTelemetryKnown: true, cacheReadTokens: 0, cacheWriteTokens: 90_000, cacheHitRate: 0 })
  await drainRun(runner, s, 'two')
  const tel = s.extra.runtime_telemetry as { cacheWriteTokens: number; cacheHitRate: number }
  expect(tel.cacheWriteTokens).toBe(90_100)
  expect(tel.cacheHitRate).toBeCloseTo(90_000 / (20 + 90_000 + 90_100), 6)
})

test('goal status travels with the message when it changes; the goal rules stay in a fixed system prompt', async () => {
  const cap = capturingLlm()
  const runner = new AgentTurnRunner({ llm: cap.client, model: 'gpt-4o', tools: [mkTool('update_goal', 'Update the goal.', { type: 'object', properties: {} })] })
  const s = mkSession('goal-status-session', { sessionKey: 'goal-status' })
  await drainRun(runner, s, 'one')
  const goal = createGoal(s.metadata, s.id, { objective: 'Ship the cache fix' }, 1_000)
  await drainRun(runner, s, 'two')
  await drainRun(runner, s, 'three')
  editGoal(s.metadata, s.id, goal, { objective: 'Ship the cache fix and measure it' }, 2_000)
  await drainRun(runner, s, 'four')
  const systems = cap.requests.map(sysText)
  expect(new Set(systems).size).toBe(1)
  expect(systems[0]).not.toContain('Ship the cache fix')
  const latest = cap.requests.map(lastUser)
  expect(latest[0]).toBe('one')
  expect(latest[1]).toContain('Current goal: "Ship the cache fix"')
  expect(latest[2]).toBe('three')
  expect(latest[3]).toContain('Ship the cache fix and measure it')
})

test("a rebuilt runner keeps each session's system prompt byte-identical; a new day is told, not re-rendered", () => withTempDir(async root => {
  const memory = new AgentMemory({ globalDirectory: join(root, 'global'), projectRoot: root })
  await memory.write('global', 'EXPERIENCES.md', 'First note.')
  const cap = capturingLlm()
  const snapshots = new SessionPromptSnapshots()
  let bootstraps = 0
  const build = () => new AgentTurnRunner({ agentMemory: () => memory, llm: cap.client, model: 'gpt-4o', promptSnapshots: snapshots, bootstrapSystemPrompt: () => `bootstrap #${++bootstraps}` })
  const s = mkSession('rebuild-session', { cwd: root, sessionKey: 'rebuild' })
  await drainRun(build(), s, 'one')
  await memory.append('global', 'EXPERIENCES.md', 'Written after the first turn.')
  await drainRun(build(), s, 'two')
  snapshots.promptDay.set(s.id, '1999-01-01 Friday')
  await drainRun(build(), s, 'three')
  expect(new Set(cap.requests.map(sysText)).size).toBe(1)
  expect(bootstraps).toBe(1)
  const latest = cap.requests.map(lastUser)
  expect(latest[1]).toContain('Written after the first turn.')
  expect(latest[2]).toContain("Today's date is now")
  expect(latest[2]).not.toContain('Written after the first turn.')
}))

test.each([true, false])('hosted connector schemas and catalog stay on private Desktop turns (deferred: %s)', async deferredToolLoading => {
  const registry = new ToolRegistry({ deferredToolLoading })
  const hosted = 'mcp__linear__list_issues_p123456789abc', manual = 'mcp__manual__list_issues_123456789abc'
  for (const n of ['ReadFile', 'ToolSearchTool', hosted, manual]) registry.register(mkTool(n, `${n} description`, { type: 'object', properties: {} }), async () => 'ok')
  const cap = capturingLlm()
  let allowed = true
  const runner = new AgentTurnRunner({ llm: cap.client, model: 'gpt-4o', toolRegistry: registry, tools: registry.definitions(),
    privateDesktopTurn: id => id === 'desk' && allowed, promptProfileForSession: () => 'full' })
  const s = mkSession('desk')
  await drainRun(runner, s, 'one')
  expect(JSON.stringify(cap.requests[0])).toContain(hosted)
  allowed = false
  await drainRun(runner, s, 'two')
  expect(JSON.stringify(cap.requests[1])).not.toContain(hosted)
  expect(JSON.stringify(cap.requests[1])).toContain(manual)
  expect(runner.toolInventory(s).some(t => t.name === hosted)).toBe(false)
})

test.each(['full', 'lean', 'eager'] as const)('a retry drops private connector listings and schemas after Desktop access ends (%s)', async profile => {
  const registry = new ToolRegistry({ deferredToolLoading: profile !== 'eager' })
  const hosted = 'mcp__linear__issues_p123456789abc', manual = 'mcp__custom__issues_123456789abc'
  for (const name of ['ReadFile', 'ToolSearchTool', hosted, manual]) registry.register(mkTool(name, name), async () => 'ok')
  const requests: CompletionRequest[] = []
  let allowed = true
  const runner = new AgentTurnRunner({ model: 'gpt-4o', toolRegistry: registry, tools: registry.definitions(),
    privateDesktopTurn: () => allowed, promptProfileForSession: () => profile === 'lean' ? 'lean' : 'full',
    bootstrapSystemPrompt: ({ tools }) => (tools ?? []).map(t => t.function.name).join(' '),
    llm: { async *stream(request) {
      requests.push(request)
      if (requests.length === 1) { allowed = false; return }
      yield { content: 'Normal chat continues' }
    } },
  })
  const session = mkSession('desk')
  const events = await drainRun(runner, session, 'continue', { localOwnerTurn: true })
  expect(events.some(e => e.payload.kind === 'network_retry')).toBe(true)
  expect(requests).toHaveLength(2)
  expect(JSON.stringify(requests[0])).toContain(hosted)
  expect(JSON.stringify(requests[1])).toContain(manual)
  expect(JSON.stringify(requests[1])).not.toContain(hosted)
  expect(JSON.stringify(session.requestScaffold)).not.toContain(hosted)
  expect(session.messages.at(-1)?.content).toBe('Normal chat continues')
})

test('revocation during outbound approval checks the reduced request again and blocks stale dispatch', async () => {
  const hosted = 'mcp__linear__issues_p123456789abc'
  const checked: string[] = [], sent: string[] = []
  let allowed = true, executed = false
  const runner = new AgentTurnRunner({ model: 'gpt-4o', tools: [mkTool('ReadFile'), mkTool(hosted)],
    privateDesktopTurn: () => allowed, permissionMode: 'accept-all',
    bootstrapSystemPrompt: ({ tools }) => (tools ?? []).map(t => t.function.name).join(' '),
    outboundGateForSession: () => ({ provider: 'cloud', trust: 'cloud', gate: { async check(summary) {
      checked.push(summary.text)
      allowed = false
      return { allow: true, decision: 'sent' }
    } } }),
    toolExecutor: { async execute() { executed = true; return 'unexpected' } },
    llm: { async *stream(request) {
      sent.push(JSON.stringify(request))
      if (sent.length === 1) yield { toolCalls: [toolCall(hosted, {}, 'stale')] }
      else yield { content: 'No access' }
    } },
  })
  await drainRun(runner, mkSession('desk'), 'go')
  expect(checked[0]).toContain(hosted)
  expect(checked[1]).not.toContain(hosted)
  expect(sent[0]).toContain('ReadFile')
  expect(sent[0]).not.toContain(hosted)
  expect(executed).toBe(false)
})

test('loading a deferred tool appends it to the tools array and leaves the system prompt byte-identical', async () => {
  const { TOOL_SEARCH_LOADED_KEY } = await import('../src/executors/toolRegistry.js')
  const registry = new ToolRegistry({ deferredToolLoading: true })
  for (const n of ['ReadFile', 'ToolSearchTool', 'Alpha', 'Beta', 'Gamma', 'WriteFile']) registry.register(mkTool(n, `${n} does one thing.`, { type: 'object', properties: {} }), async () => 'ok')
  const cap = capturingLlm()
  const runner = new AgentTurnRunner({ llm: cap.client, model: 'gpt-4o', toolRegistry: registry, tools: registry.definitions(), bootstrapSystemPrompt: ({ tools }) => `bootstrap listing ${(tools ?? []).map(e => e.function.name).join(',')}` })
  const s = mkSession('deferred-prefix')
  await drainRun(runner, s, 'one')
  s.messages.push(
    { role: 'assistant', content: '', tool_calls: [toolCall('ToolSearchTool', { query: 'Gamma Alpha' }, 's1')] },
    { role: 'tool', tool_call_id: 's1', name: 'ToolSearchTool', content: `[{"${TOOL_SEARCH_LOADED_KEY}":"Gamma"},{"${TOOL_SEARCH_LOADED_KEY}":"Alpha"}]` },
  )
  await drainRun(runner, s, 'two')
  const [first, second] = cap.requests
  const names = (r?: CompletionRequest) => (r?.tools ?? []).map(e => e.function.name)
  expect(names(second).slice(0, names(first).length)).toEqual(names(first))
  expect(names(second).slice(names(first).length)).toEqual(['Gamma', 'Alpha'])
  expect(sysText(second)).toBe(sysText(first))
})

test('a harness-written prompt is tagged with its origin, live and in the saved transcript', () => withRt(new AgentTurnRunner({ llm: textLlm(), model: 'test-model' }), async rt => {
  const s = await rt.openSession('origin-tag')
  const begins: Array<Record<string, unknown>> = []
  const onEvent = (e: DaemonEvent) => { if (e.type === 'turn_begin') begins.push(e.payload) }
  await rt.submitTurn('origin-tag', 'human task', onEvent)
  await rt.submitTurn('origin-tag', 'Goal round 1/unlimited — ship it', onEvent, { goalRound: 1 })
  await rt.submitTurn('origin-tag', 'monitor saw a failure', onEvent, { origin: 'monitor' })
  expect(begins.map(p => p.origin)).toEqual([undefined, 'goal', 'monitor'])
  expect(begins[1]!.goal_round).toBe(1)
  expect((s.messages.filter(m => m.role === 'user') as Array<{ origin?: string }>).map(m => m.origin)).toEqual([undefined, 'goal', 'monitor'])
}))

test('a prompt carries its display text from the moment it is appended, not only at turn end', async () => {
  let seenMidTurn: Array<Record<string, unknown>> = []
  const llm: LlmClient = { async *stream(req) { seenMidTurn = req.messages.filter(m => m.role === 'user') as unknown as Array<Record<string, unknown>>; yield { content: 'ok', usage: { inputTokens: 1, outputTokens: 1 } } } }
  await withRt(new AgentTurnRunner({ llm, model: 'test-model' }), async rt => {
    await rt.openSession('display-on-append')
    await rt.submitTurn('display-on-append', 'expanded prompt with attached file contents', () => {}, { displayText: 'look at @a.ts' })
    const typed = seenMidTurn.at(-1)!
    expect(String(typed.content)).toContain('expanded prompt')
    expect(typed.displayText).toBe('look at @a.ts')
    expect(typed.origin).toBeUndefined()
    await rt.submitTurn('display-on-append', 'Goal round 1/unlimited — ship it', () => {}, { goalRound: 1 })
    expect(seenMidTurn.at(-1)!.origin).toBe('goal')
  })
})

test('a delegating agent is shown the models its providers offer, once per session', async () => {
  const cap = capturingLlm('ok', { inputTokens: 3, outputTokens: 1 })
  let rendered = 0
  const runner = new AgentTurnRunner({
    llm: cap.client, model: 'claude-code/sonnet', permissionMode: 'accept-all', tools: [mkTool('Workflow')],
    delegationModels: () => { rendered += 1; return `# Models for delegated agents\n- claude-code (this conversation): claude-code/sonnet, claude-code/haiku (call ${rendered})` },
  })
  const s = mkSession('delegation-models-session', { interactionMode: 'default', sessionKey: 'delegation-models', model: '', workspace: process.cwd() })
  await drainRun(runner, s, 'first')
  await drainRun(runner, s, 'second')
  const prompts = cap.requests.map(r => String(r.messages[0]?.content))
  expect(prompts[0]).toContain('# Models for delegated agents')
  expect(prompts[0]).toContain('claude-code/haiku (call 1)')
  expect(prompts.at(-1)).toContain('claude-code/haiku (call 1)')
  expect(rendered).toBe(1)
})

test('an agent that cannot delegate is not shown the delegated-agent models', async () => {
  const cap = capturingLlm('ok', { inputTokens: 3, outputTokens: 1 })
  const runner = new AgentTurnRunner({ llm: cap.client, model: 'm', permissionMode: 'accept-all', tools: [mkTool('ReadFile')], delegationModels: () => '# Models for delegated agents\n- x: y' })
  await drainRun(runner, mkSession('no-delegation-session', { interactionMode: 'default', sessionKey: 'no-delegation', model: '', workspace: process.cwd() }), 'go')
  expect(String(cap.requests[0]?.messages[0]?.content)).not.toContain('Models for delegated agents')
})

test("the conversation's agents preference reaches the model every turn", async () => {
  const cap = capturingLlm('ok', { inputTokens: 3, outputTokens: 1 })
  const runner = new AgentTurnRunner({ llm: cap.client, model: 'm', permissionMode: 'accept-all', tools: [mkTool('Workflow')] })
  const s = mkSession('delegation-mode-session', { interactionMode: 'default', sessionKey: 'delegation-mode', model: '', workspace: process.cwd() })
  await drainRun(runner, s, 'one')
  s.metadata.delegation_mode = 'eager'
  await drainRun(runner, s, 'two')
  s.metadata.delegation_mode = 'off'
  await drainRun(runner, s, 'three')
  const prompts = cap.requests.map(r => String(r.messages[0]?.content))
  expect(prompts[0]).toContain('# Delegation: auto')
  expect(prompts[0]).toContain('ask the user once with AskUserQuestionTool')
  expect(prompts[1]).toContain('# Delegation: eager')
  expect(prompts.at(-1)).toContain('# Delegation: off')
})

test("an agents preference changed while a turn runs survives that turn's end", async () => {
  let change: (() => void) | undefined
  const runner = new AgentTurnRunner({
    llm: { async *stream() { change?.(); yield { content: 'ok', usage: { inputTokens: 3, outputTokens: 1 } } } },
    model: 'm', permissionMode: 'accept-all', tools: [mkTool('Workflow')],
  })
  const s = mkSession('delegation-mid-turn-session', { interactionMode: 'default', sessionKey: 'delegation-mid-turn', model: '', workspace: process.cwd() })
  change = () => { s.metadata.delegation_mode = 'off' }
  await drainRun(runner, s, 'one')
  expect(s.metadata.delegation_mode).toBe('off')
  change = () => { delete s.metadata.delegation_mode }
  await drainRun(runner, s, 'two')
  expect(s.metadata).not.toHaveProperty('delegation_mode')
})

test("the runner exposes a running turn's messages before the session catches up", async () => {
  const gate = deferred<void>()
  const paused = deferred<void>()
  let calls = 0
  const registry = new ToolRegistry()
  registry.register(mkTool('ReadFile', 'read', { type: 'object', properties: {} }), async () => 'file body')
  const runner = new AgentTurnRunner({
    model: 'm', permissionMode: 'accept-all', toolExecutor: registry, tools: registry.definitions(),
    llm: { async *stream() { if (++calls === 1) { yield { toolCalls: [toolCall('ReadFile', {}, 'r1')] }; return } paused.resolve(); await gate.promise; yield { content: 'finished' } } },
  })
  const s = mkSession('live-messages-session', { activeTurnId: 'turn-1', interactionMode: 'default', sessionKey: 'live-messages', model: '', workspace: process.cwd() })
  const turn = drainRun(runner, s, 'read it')
  await paused.promise
  const live = runner.liveMessages(s)!
  expect(s.messages).toHaveLength(0)
  expect(live.map(m => m.role)).toEqual(['user', 'assistant', 'tool'])
  gate.resolve()
  await turn
  s.activeTurnId = ''
  expect(runner.liveMessages(s)).toBeUndefined()
  expect(s.messages.length).toBeGreaterThanOrEqual(4)
})

test('a running turn that compacted mid-way still exposes its live window, though shorter than the session', async () => {
  const release = deferred<void>()
  const paused = deferred<void>()
  const summary = { role: 'user' as const, content: '[CONTEXT COMPACTION — REFERENCE ONLY] earlier', xerxes_compaction_summary: true as const }
  const runner = new AgentTurnRunner({
    model: 'gpt-test', contextLimit: 100_000, maxTokens: 1000,
    reduceContext: async msgs => ({ messages: [summary, msgs.at(-1)!], tokensFreed: 150_000 }),
    llm: { async *stream() { paused.resolve(); await release.promise; yield { content: 'finished' } } },
  })
  const s = mkSession('live-compacted-session', {
    activeTurnId: 'turn-1', interactionMode: 'default', sessionKey: 'live-compacted', model: '', turnCount: 2, workspace: process.cwd(),
    messages: [{ role: 'user', content: 'historical output '.repeat(50_000) }, { role: 'assistant', content: 'old answer' }, { role: 'user', content: 'older question' }, { role: 'assistant', content: 'older answer' }],
  })
  const turn = drainRun(runner, s, 'keep going')
  await paused.promise
  expect(s.messages).toHaveLength(4)
  expect(runner.liveMessages(s)?.map(m => m.content)).toEqual([summary.content, 'keep going'])
  release.resolve()
  await turn
  s.activeTurnId = ''
  expect(runner.liveMessages(s)).toBeUndefined()
})

test('a compaction summary keeps its typed marker through the next turn', () => withRt(new AgentTurnRunner({ model: 'test-model', llm: textLlm() }), async rt => {
  const s = await rt.openSession('summary-marker')
  s.messages = [{ role: 'user', content: '[CONTEXT COMPACTION — REFERENCE ONLY] earlier work', xerxes_compaction_summary: true }, { role: 'assistant', content: 'retained answer' }]
  s.turnCount = 1
  await rt.submitTurn(s.sessionKey, 'next question', () => {})
  expect(s.messages[0]).toMatchObject({ role: 'user', xerxes_compaction_summary: true })
  expect(s.messages.filter(m => m.xerxes_compaction_summary === true)).toHaveLength(1)
}))

test.each(['manual', 'accept-all'] as const)('native %s waits for every answer and never executes sibling actions proposed before the reply', async permissionMode => {
  const board = new DaemonInteractionBoard(), s = mkSession('interactive', { activeTurnId: 'live' })
  const requests: DaemonEvent[] = [], executed: string[] = []
  const release = board.bind(s.id, e => { if (e.type === 'question_request') requests.push(e) })
  let rounds = 0
  const llm: LlmClient = { async *stream(req) {
    rounds++
    if (req.messages.some(m => m.role === 'tool')) { yield { content: 'I will leave it alone.' }; return }
    yield { toolCalls: [
      toolCall('WriteFile', { file_path: 'before', content: 'a' }, 'before'),
      toolCall('AskUserQuestionTool', { questions: [
        { id: 'target', question: 'Where?', options: [{ label: 'Here' }, { label: 'Nowhere' }], allow_free_form: false },
        { id: 'reason', question: 'Why?' },
      ] }, 'ask'),
      toolCall('WriteFile', { file_path: 'after', content: 'b' }, 'after'),
    ] }
  } }
  const runner = new AgentTurnRunner({
    interactions: board, llm, model: 'gpt-4o', permissionMode,
    tools: ['WriteFile', 'AskUserQuestionTool'].map(t => mkTool(t, '', { type: 'object' })),
    toolExecutor: { async execute(call) { executed.push(call.id); return 'unexpected' } },
    toolCapabilities: () => ({ concurrencySafe: true, interruptBehavior: 'cancel' }),
  })
  const run = drainRun(runner, s, 'ask me first')
  try {
    await waitUntil(() => requests.length === 1)
    expect(rounds).toBe(1); expect(executed).toEqual([]); expect(board.pendingPermissionIds()).toEqual([])
    const first = String(requests[0]!.payload.id)
    expect(board.respondQuestion(first, { target: 'Invalid' })).toBe(false)
    expect(board.respondQuestion(first, { target: 'Nowhere' })).toBe(true)
    await waitUntil(() => requests.length === 2)
    expect(rounds).toBe(1); expect(executed).toEqual([])
    const second = String(requests[1]!.payload.id)
    expect(second).not.toBe(first)
    expect(board.respondQuestion(second, { target: 'wrong field' })).toBe(false)
    expect(board.respondQuestion(second, { reason: '   ' })).toBe(false)
    expect(board.respondQuestion(second, { reason: 'Cancel the change' })).toBe(true)
    const events = await run
    expect(events.some(e => e.type === 'approval_request')).toBe(false)
    expect(executed).toEqual([]); expect(rounds).toBe(2)
    const results = s.messages.filter(m => m.role === 'tool').map(m => String(m.content))
    expect(results.filter(result => result.includes('Not run.'))).toHaveLength(2)
    expect(results.join(' ')).toContain('Nowhere'); expect(results.join(' ')).toContain('Cancel the change')
  } finally { release(); await run }
})

test('native questions do not inherit a timer from a background turn', async () => {
  const board = new DaemonInteractionBoard(), s = mkSession('timer', { activeTurnId: 'live' })
  const release = board.bind(s.id, () => {})
  const original = board.askDetailed.bind(board)
  let timed = false
  board.askDetailed = (sessionId, question, signal) => {
    timed = question.autoAnswer !== undefined
    return original(sessionId, question, signal)
  }
  const run = drainRun(new AgentTurnRunner({
    interactions: board, model: 'gpt-4o', tools: [mkTool('AskUserQuestionTool')],
    llm: askUserLlm({ question: 'Which one?', options: ['First (Recommended)', 'Second'] }),
  }), s, 'decide', { goalRound: 2 })
  try {
    await waitUntil(() => board.pendingQuestionIds().length === 1)
    expect(timed).toBe(false)
    expect(board.respondQuestion(board.pendingQuestionIds()[0]!, { answer: 'Second' })).toBe(true)
    await run
    expect(s.messages.find(m => m.role === 'tool')?.content).toContain('"answer":"Second"')
  } finally { release(); await run }
})
