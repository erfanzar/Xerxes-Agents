// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdirSync, readdirSync, readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'

import {
  AgentSwitchEvent,
  AuditEmitter,
  AuditEvent,
  CompositeCollector,
  ErrorEvent,
  HookMutationEvent,
  InMemoryCollector,
  JSONLSinkCollector,
  OTelCollector,
  SandboxDecisionEvent,
  SkillAuthoredEvent,
  SkillFeedbackEvent,
  SkillUsedEvent,
  ToolCallAttemptEvent,
  ToolCallCompleteEvent,
  ToolCallFailureEvent,
  ToolLoopBlockEvent,
  ToolLoopWarningEvent,
  ToolPolicyDecisionEvent,
  TurnEndEvent,
  TurnStartEvent,
  cleanOtelAttributes,
  type OTelAttributes,
  type OTelSpan,
  type OTelTracer,
} from '../src/audit/index.js'
import { withTempDir } from './support/tempWorkspace.js'

interface RecSpan extends OTelSpan {
  readonly name: string
  readonly attributes: Record<string, boolean | number | string>
  readonly events: Array<{ readonly attributes: OTelAttributes | undefined; readonly name: string }>
  ended: boolean
}
const mkTracer = (): OTelTracer & { readonly spans: RecSpan[] } => {
  const spans: RecSpan[] = []
  return {
    spans,
    startSpan(name, options) {
      const span: RecSpan = {
        name, attributes: { ...(options?.attributes ?? {}) }, events: [], ended: false,
        addEvent(n, attributes) { this.events.push({ name: n, attributes }) },
        end() { this.ended = true },
        setAttribute(k, v) { this.attributes[k] = v },
      }
      spans.push(span)
      return span
    },
  }
}

test('all audit event classes retain their stable discriminator and JSONL field names', () => {
  const events = [
    new AuditEvent({ metadata: { nested: { value: 1 } } }),
    new TurnStartEvent({ promptPreview: 'start' }),
    new TurnEndEvent({ contentPreview: 'end', functionCallsCount: 2 }),
    new ToolCallAttemptEvent({ toolName: 'Read', argumentsPreview: '{}' }),
    new ToolCallCompleteEvent({ toolName: 'Read', durationMs: 1.5, resultPreview: 'ok' }),
    new ToolCallFailureEvent({ toolName: 'Write', errorType: 'Error', errorMessage: 'nope' }),
    new ToolPolicyDecisionEvent({ toolName: 'Bash', action: 'deny', policySource: 'global' }),
    new SandboxDecisionEvent({ toolName: 'Bash', context: 'shell', reason: 'unsafe', backendType: 'docker' }),
    new ToolLoopWarningEvent({ toolName: 'Read', pattern: 'repeat', severityLevel: 'high', callCount: 4 }),
    new ToolLoopBlockEvent({ toolName: 'Read', pattern: 'repeat', callCount: 8 }),
    new HookMutationEvent({ hookName: 'before_tool_call', mutatedField: 'arguments' }),
    new ErrorEvent({ errorType: 'RuntimeError', errorMessage: 'broken', errorContext: 'loop' }),
    new SkillUsedEvent({ skillName: 'review', version: '1', outcome: 'success' }),
    new SkillAuthoredEvent({ skillName: 'review', uniqueTools: ['Read'], confirmedByUser: true }),
    new SkillFeedbackEvent({ skillName: 'review', rating: 'positive' }),
    new AgentSwitchEvent({ fromAgent: 'planner', toAgent: 'coder', reason: 'capability' }),
  ]
  expect(new Set(events.map(e => e.eventType)).size).toBe(events.length)
  expect(new ToolCallFailureEvent().severity).toBe('error')
  expect(new ToolLoopWarningEvent().severity).toBe('warning')
  expect(new ToolLoopBlockEvent().severity).toBe('error')
  for (const e of events) {
    const rec = JSON.parse(e.toJson()) as Record<string, unknown>
    expect(rec.event_type).toBe(e.eventType)
    expect(typeof rec.timestamp).toBe('string')
    for (const k of ['agent_id', 'turn_id', 'session_id', 'metadata']) expect(rec).toHaveProperty(k)
  }
  expect(events[0]?.toRecord().metadata).toEqual({ nested: { value: 1 } })
})

test('audit records retain valid UTC timestamps, special text, and detached JSON-safe metadata', () => {
  const metadata: Record<string, unknown> = { nested: { values: [1, 2] } }
  const event = new AuditEvent({ metadata })
  ;(metadata.nested as { values: number[] }).values.push(3)
  expect(event.timestamp.endsWith('Z')).toBeTrue()
  expect(Number.isNaN(new Date(event.timestamp).getTime())).toBeFalse()
  expect(event.toRecord().metadata).toEqual({ nested: { values: [1, 2] } })
  const circular: Record<string, unknown> = {}
  circular.self = circular
  expect(JSON.parse(new AuditEvent({ metadata: { circular } }).toJson()).metadata.circular.self).toBe('[Circular]')
  expect(JSON.parse(new ErrorEvent({ errorMessage: 'He said "hello" & <goodbye>' }).toJson()).error_message).toBe('He said "hello" & <goodbye>')
  expect(cleanOtelAttributes({ absent: null, date: new Date('2026-01-01T00:00:00.000Z'), nested: { value: true } })).toEqual({
    date: '2026-01-01T00:00:00.000Z', nested: '{"value":true}',
  })
})

test('emitter stamps session ids, truncates previews, covers skill/switch events, and respects hook replacement', () => {
  const memory = new InMemoryCollector()
  const emitter = new AuditEmitter({ collector: memory, sessionId: 'session-1' })
  const turnId = emitter.emitTurnStart({ agentId: 'coder', prompt: 'x'.repeat(250) })
  emitter.emitToolCallAttempt({ toolName: 'Read', args: { path: 'README.md' }, agentId: 'coder', turnId })
  emitter.emitToolCallComplete({ toolName: 'Read', durationMs: 4.5, result: 'done', agentId: 'coder', turnId })
  emitter.emitSkillAuthored({ skillName: 'review', toolCount: 1, uniqueTools: ['Read'], confirmedByUser: true })
  emitter.emitAgentSwitch({ fromAgent: 'planner', toAgent: 'coder', reason: 'capability', turnId })
  emitter.emitTurnEnd({ agentId: 'coder', turnId, content: 'complete', functionCallsCount: 1 })
  const events = memory.getEvents()
  expect(events).toHaveLength(6)
  expect(events.every(e => e.sessionId === 'session-1')).toBeTrue()
  expect((events[0] as TurnStartEvent).promptPreview).toHaveLength(200)
  expect((events[1] as ToolCallAttemptEvent).argumentsPreview).toBe('{"path":"README.md"}')
  expect((events[3] as SkillAuthoredEvent).uniqueTools).toEqual(['Read'])
  expect((events[4] as AgentSwitchEvent).toAgent).toBe('coder')
  const hookCalls: string[] = []
  const hooked = new AuditEmitter({
    collector: memory,
    hookRunner: { hasHooks: p => p === 'on_loop_warning', run: (p, d) => hookCalls.push(`${p}:${d.toolName}:${d.count}`) },
  })
  hooked.emitLoopWarning({ toolName: 'Read', count: 3 })
  expect(hookCalls).toEqual(['on_loop_warning:Read:3'])
  expect(memory.getEventsByType('tool_loop_warning')).toHaveLength(0)
  hooked.emitToolLoopWarning({ toolName: 'Read', count: 3 })
  expect(memory.getEventsByType('tool_loop_warning')).toHaveLength(1)
})

test('emitter covers failure, policy, loop, sandbox, hook, error, and skill audit actions', () => {
  const memory = new InMemoryCollector()
  const emitter = new AuditEmitter({ collector: memory, sessionId: 'session-methods' })
  const ctx = { agentId: 'coder', turnId: 'turn-methods' }
  emitter.emitToolCallFailure({ ...ctx, errorMessage: 'denied', errorType: 'PermissionError', toolName: 'Bash' })
  emitter.emitToolPolicyDecision({ ...ctx, action: 'deny', source: 'global', toolName: 'Bash' })
  emitter.emitToolLoopWarning({ ...ctx, count: 3, pattern: 'repeat', severity: 'high', toolName: 'Read' })
  emitter.emitToolLoopBlock({ ...ctx, count: 4, pattern: 'repeat', toolName: 'Read' })
  emitter.emitSandboxDecision({ ...ctx, backendType: 'docker', context: 'shell', reason: 'policy', toolName: 'Bash' })
  emitter.emitHookMutation({ ...ctx, hookName: 'before_tool_call', mutatedField: 'arguments', toolName: 'Bash' })
  emitter.emitError({ ...ctx, context: 'runtime', errorMessage: 'broken', errorType: 'RuntimeError' })
  emitter.emitSkillUsed({ ...ctx, durationMs: 12.5, outcome: 'success', skillName: 'review', triggeredAutomatically: false, version: '1' })
  emitter.emitSkillFeedback({ ...ctx, rating: 'positive', reason: 'useful', skillName: 'review', source: 'user' })
  const events = memory.getEvents()
  expect(events.map(e => e.eventType)).toEqual(['tool_call_failure', 'tool_policy_decision', 'tool_loop_warning', 'tool_loop_block', 'sandbox_decision', 'hook_mutation', 'error', 'skill_used', 'skill_feedback'])
  expect(events.every(e => e.agentId === 'coder' && e.sessionId === 'session-methods' && e.turnId === ctx.turnId)).toBeTrue()
  expect((events[0] as ToolCallFailureEvent).errorMessage).toBe('denied')
  expect((events[1] as ToolPolicyDecisionEvent).policySource).toBe('global')
  expect((events[2] as ToolLoopWarningEvent).severityLevel).toBe('high')
  expect((events[4] as SandboxDecisionEvent).backendType).toBe('docker')
  expect((events[5] as HookMutationEvent).mutatedField).toBe('arguments')
  expect((events[7] as SkillUsedEvent).triggeredAutomatically).toBeFalse()
  expect((events[8] as SkillFeedbackEvent).reason).toBe('useful')
})

test('collectors preserve ordering, bound memory, fan out, and write valid JSON Lines', () => withTempDir(async dir => {
  const path = join(dir, 'nested', 'audit.jsonl')
  const memory = new InMemoryCollector({ maxEvents: 2 })
  const jsonl = new JSONLSinkCollector(path)
  const collector = new CompositeCollector([memory, jsonl])
  collector.emit(new TurnStartEvent({ turnId: 'one' }))
  collector.emit(new TurnEndEvent({ turnId: 'one' }))
  collector.emit(new ErrorEvent({ errorType: 'E' }))
  collector.flush()
  await jsonl.close()
  expect(memory.size).toBe(2)
  expect(memory.getEvents().map(e => e.eventType)).toEqual(['turn_end', 'error'])
  const rows = readFileSync(path, 'utf8').trim().split('\n').map(l => JSON.parse(l) as Record<string, unknown>)
  expect(rows).toHaveLength(3)
  expect(rows.map(r => r.event_type)).toEqual(['turn_start', 'turn_end', 'error'])
  expect(() => jsonl.emit(new AuditEvent())).toThrow('closed')
}))

test('collectors return detached snapshots and leave caller-owned text sinks usable', async () => {
  const memory = new InMemoryCollector()
  memory.emit(new TurnStartEvent({ turnId: 'snapshot' }))
  const snapshot = memory.getEvents()
  snapshot.pop()
  expect(memory.size).toBe(1)
  memory.clear()
  expect(memory.size).toBe(0)
  const chunks: string[] = []
  let flushCount = 0
  const sink = { flush() { flushCount += 1 }, write(v: string) { chunks.push(v) } }
  const jsonl = new JSONLSinkCollector(sink)
  jsonl.emit(new ErrorEvent({ errorMessage: 'streamed', errorType: 'E' }))
  jsonl.flush()
  await jsonl.close()
  sink.write('caller-still-owns-this-sink\n')
  expect(flushCount).toBe(2)
  expect(JSON.parse(chunks[0] ?? '')).toMatchObject({ error_message: 'streamed', event_type: 'error' })
  expect(chunks[1]).toBe('caller-still-owns-this-sink\n')
  expect(() => jsonl.emit(new AuditEvent())).toThrow('closed')
})

test('OTel collector records a no-op fallback without dependencies and attaches child events to injected turn spans', () => {
  const fallback = new OTelCollector()
  new AuditEmitter({ collector: fallback }).emitToolCallAttempt({ toolName: 'Read', args: '{}' })
  fallback.emit(new HookMutationEvent({ hookName: 'unknown', mutatedField: 'field' }))
  expect(fallback.hasOtel).toBeFalse()
  expect(fallback.fallbackLog.map(e => e.name)).toContain('tool.attempt:Read')
  expect(fallback.fallbackLog.map(e => e.name)).toContain('hook_mutation')

  const tracer = mkTracer()
  const collector = new OTelCollector({ serviceName: 'audit-test', tracer })
  const emitter = new AuditEmitter({ collector, sessionId: 'session-2' })
  const turnId = emitter.emitTurnStart({ agentId: 'agent', prompt: 'hello' })
  emitter.emitToolCallAttempt({ toolName: 'Read', args: '{}', turnId })
  emitter.emitTurnEnd({ turnId, functionCallsCount: 1 })
  expect(collector.hasOtel).toBeTrue()
  expect(tracer.spans).toHaveLength(1)
  expect(tracer.spans[0]?.name).toBe('xerxes.turn')
  expect(tracer.spans[0]?.attributes['service.name']).toBe('audit-test')
  expect(tracer.spans[0]?.events.map(e => e.name)).toEqual(['tool.attempt:Read'])
  expect(tracer.spans[0]?.attributes['xerxes.function_calls_count']).toBe(1)
  expect(tracer.spans[0]?.ended).toBeTrue()
  expect(collector.openTurnCount).toBe(0)

  expect(emitter.emitTurnStart({ agentId: 'agent', prompt: 'will flush' })).toHaveLength(12)
  expect(collector.openTurnCount).toBe(1)
  collector.flush()
  expect(collector.openTurnCount).toBe(0)
  expect(tracer.spans[1]?.ended).toBeTrue()
  collector.emit(new HookMutationEvent({ hookName: 'unknown', mutatedField: 'field' }))
  expect(tracer.spans[2]?.name).toBe('hook_mutation')
  expect(tracer.spans[2]?.ended).toBeTrue()
})

test('JSONL file sink writes owner-only files inside a private directory', () => withTempDir(async dir => {
  const path = join(dir, 'nested', 'audit.jsonl')
  const collector = new JSONLSinkCollector(path)
  collector.emit(new ErrorEvent({ errorType: 'E', errorMessage: 'perm' }))
  await collector.close()
  if (process.platform !== 'win32') {
    expect(statSync(path).mode & 0o777).toBe(0o600)
    expect(statSync(join(dir, 'nested')).mode & 0o777).toBe(0o700)
  }
  expect(readFileSync(path, 'utf8')).toContain('"error_type"')
}))

test('JSONL file sink rotates at maxBytes and retains only the newest segments', () => withTempDir(async dir => {
  const path = join(dir, 'audit.jsonl')
  const collector = new JSONLSinkCollector(path, { maxBytes: 256, maxFiles: 2, flushIntervalMs: 60_000 })
  for (let i = 0; i < 12; i += 1) {
    collector.emit(new ErrorEvent({ errorType: 'E', errorMessage: `payload-${i}-${'x'.repeat(80)}` }))
    await collector.drain()
  }
  await collector.close()
  const active = readFileSync(path, 'utf8')
  expect(active).toContain('payload-11')
  expect(active).not.toContain('payload-0')
  const segments = readdirSync(dir).filter(n => n.startsWith('audit.jsonl.')).sort()
  expect(segments).toEqual(['audit.jsonl.1', 'audit.jsonl.2'])
  for (const seg of segments) for (const l of readFileSync(join(dir, seg), 'utf8').trim().split('\n')) expect(() => JSON.parse(l)).not.toThrow()
}))

test('JSONL file sink drops and counts events once the bounded queue is full', () => withTempDir(async dir => {
  const path = join(dir, 'audit.jsonl')
  const collector = new JSONLSinkCollector(path, { maxQueueSize: 3, flushIntervalMs: 60_000 })
  for (let i = 0; i < 10; i += 1) collector.emit(new ErrorEvent({ errorType: 'E', errorMessage: `e${i}` }))
  expect(collector.droppedEvents).toBe(7)
  expect(collector.pendingCount).toBe(3)
  await collector.close()
  expect(readFileSync(path, 'utf8').trim().split('\n')).toHaveLength(3)
  expect(collector.failedWriteBatches).toBe(0)
  expect(() => collector.emit(new ErrorEvent({ errorType: 'E' }))).toThrow('closed')
}))

test('emitter.flush awaits durable drain so buffered records reach disk before shutdown', () => withTempDir(async dir => {
  const path = join(dir, 'audit.jsonl')
  const jsonl = new JSONLSinkCollector(path, { flushIntervalMs: 60_000 })
  const emitter = new AuditEmitter({ collector: jsonl })
  emitter.emitTurnStart({ turnId: 'durable-turn' })
  await emitter.flush()
  const content = readFileSync(path, 'utf8')
  expect(content).toContain('"event_type":"turn_start"')
  expect(content).toContain('"turn_id":"durable-turn"')
  const composite = new AuditEmitter({
    collector: new CompositeCollector([new InMemoryCollector(), new JSONLSinkCollector(join(dir, 'composite.jsonl'), { flushIntervalMs: 60_000 })]),
  })
  composite.emitToolCallFailure({ errorMessage: 'boom', errorType: 'E', toolName: 'Bash' })
  await composite.flush()
  expect(readFileSync(join(dir, 'composite.jsonl'), 'utf8')).toContain('"event_type":"tool_call_failure"')
  await composite.close()
  expect(() => composite.emit(new ErrorEvent())).toThrow('closed')
  expect(() => jsonl.emit(new ErrorEvent())).not.toThrow()
}))

test('queue-full drops and failed write batches surface as throttled console warnings', () => withTempDir(async dir => {
  const warnings: string[] = []
  const orig = console.warn
  console.warn = (...parts: unknown[]) => warnings.push(parts.map(String).join(' '))
  try {
    const dropping = new JSONLSinkCollector(join(dir, 'drop', 'audit.jsonl'), { maxQueueSize: 2, flushIntervalMs: 60_000 })
    for (let i = 0; i < 6; i += 1) dropping.emit(new ErrorEvent({ errorType: 'E', errorMessage: `e${i}` }))
    expect(dropping.droppedEvents).toBe(4)
    await dropping.close()
    expect(warnings).toHaveLength(1)
    expect(warnings[0]).toContain('audit durability loss')
    expect(warnings[0]).toContain('dropped 4 audit event(s)')

    const failingPath = join(dir, 'not-a-file')
    mkdirSync(failingPath)
    const failing = new JSONLSinkCollector(failingPath, { maxBytes: 10 * 1024 * 1024 })
    failing.emit(new ErrorEvent({ errorType: 'E', errorMessage: 'unwritable' }))
    await failing.drain()
    expect(failing.failedWriteBatches).toBe(1)
    expect(failing.lastError).toBeInstanceOf(Error)
    await failing.close()
    expect(warnings).toHaveLength(2)
    expect(warnings[1]).toContain('write batch')

    const base = warnings.length
    const def = new JSONLSinkCollector(join(dir, 'deferred', 'audit.jsonl'), { maxQueueSize: 1, flushIntervalMs: 60_000 })
    def.emit(new ErrorEvent())
    def.emit(new ErrorEvent())
    await Bun.sleep(20)
    def.emit(new ErrorEvent())
    await Bun.sleep(20)
    expect(warnings.length - base).toBe(2)
    await def.close()
    expect(warnings.length - base).toBe(2)
    expect(def.droppedEvents).toBe(2)
  } finally { console.warn = orig }
}))

test('OTel collector evicts stale open turns and bounds the fallback log with counters', () => {
  const tracer = mkTracer()
  const collector = new OTelCollector({ maxFallbackEntries: 3, maxOpenTurns: 2, tracer })
  for (let i = 0; i < 5; i += 1) collector.emit(new TurnStartEvent({ turnId: `turn-${i}` }))
  expect(collector.openTurnCount).toBe(2)
  expect(collector.evictedTurnCount).toBe(3)
  expect(tracer.spans.filter(s => s.ended)).toHaveLength(3)
  const fallback = new OTelCollector({ maxFallbackEntries: 4 })
  for (let i = 0; i < 10; i += 1) fallback.emit(new ErrorEvent({ errorType: 'E', errorMessage: `m${i}` }))
  expect(fallback.fallbackLog).toHaveLength(4)
  expect(fallback.evictedFallbackCount).toBe(6)
  expect(fallback.fallbackLog[0]?.attributes.error_message).toBe('m6')
  expect(() => new OTelCollector({ maxOpenTurns: 0 })).toThrow('positive integer')
})
