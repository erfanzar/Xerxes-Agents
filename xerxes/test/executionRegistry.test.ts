// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { EntryKind, ExecutionRegistry, ExecutionStatus } from '../src/runtime/executionRegistry.js'
import { deferred } from './support/tempWorkspace.js'

const tick = async () => { await Promise.resolve(); await Promise.resolve() }

test('execution registry preserves command/tool lookup, routing, schemas, and immediate outcomes', async () => {
  let monotonic = 10
  const reg = new ExecutionRegistry({ monotonicNow: () => monotonic })
  reg.registerCommand('Help', i => { monotonic = 17; return 'help:' + String(i.topic) }, { description: 'Show command and tool help', category: 'core', sourceHint: 'builtin' })
  reg.registerTool('ReadFile', i => 'read:' + String(i.path), { description: 'Read files from the workspace', category: 'filesystem', safe: true })
  reg.registerTool('Custom', undefined, { description: 'Custom schema', schema: { name: 'Custom', input_schema: { type: 'object', properties: { key: { type: 'string' } } } } })

  expect(reg.commandCount).toBe(1); expect(reg.toolCount).toBe(2)
  expect(reg.getCommand('help')).toMatchObject({ name: 'Help', kind: EntryKind.COMMAND })
  expect(reg.getTool('readfile')).toBeUndefined()
  expect(reg.listTools({ safeOnly: true }).map(e => e.name)).toEqual(['ReadFile'])
  expect(reg.route('read files from filesystem', 2)[0]).toMatchObject({ name: 'ReadFile', kind: EntryKind.TOOL, sourceHint: '' })
  expect(await reg.executeCommand('HELP', { topic: 'tools' })).toEqual({ name: 'Help', kind: EntryKind.COMMAND, handled: true, result: 'help:tools', durationMs: 7, error: '' })
  expect(await reg.executeTool('ReadFile', { path: 'README.md' })).toMatchObject({ handled: true, result: 'read:README.md' })
  expect(await reg.executeTool('missing')).toEqual({ name: 'missing', kind: EntryKind.TOOL, handled: false, result: 'Unknown tool: missing', durationMs: 0, error: '' })
  expect(reg.toolSchemas()).toEqual([
    { name: 'ReadFile', description: 'Read files from the workspace', input_schema: { type: 'object', properties: {} } },
    { name: 'Custom', input_schema: { type: 'object', properties: { key: { type: 'string' } } } },
  ])
  expect(reg.summary()).toContain('`/Help`'); expect(reg.summary()).toContain('`ReadFile` [safe]')
})

test('execution registry accepts both agent function objects and OpenAI function definitions', async () => {
  const reg = new ExecutionRegistry()
  reg.registerFromAgentFunctions([
    { name: 'LocalTool', description: 'locally callable', callable_func: (i: Readonly<Record<string, unknown>>) => 'local:' + String(i.value) },
    { type: 'function', function: { name: 'WireTool', description: 'wire-only definition', parameters: { type: 'object' } } },
    { function: { description: 'invalid without a name' } },
  ])
  expect(reg.listTools().map(t => t.name)).toEqual(['LocalTool', 'WireTool'])
  expect(reg.getTool('WireTool')).toMatchObject({ description: 'wire-only definition', handler: undefined })
  await expect(reg.executeTool('LocalTool', { value: 'ok' })).resolves.toMatchObject({ result: 'local:ok' })
})

test('registered handlers run as retained execution records with status, result, error, duration, and immutable data', async () => {
  let now = 1; let monotonic = 100
  const metadata = { nested: { owner: 'runtime' } }
  const reg = new ExecutionRegistry({ now: () => now, monotonicNow: () => monotonic })
  reg.registerCommand('echo', i => { monotonic = 106; return String(i.message) })
  reg.registerTool('fail', () => { monotonic = 112; throw new Error('nope') })

  const ok = reg.submitCommand('ECHO', { message: 'hello' }, { executionId: 'success', metadata })
  metadata.nested.owner = 'changed'
  expect(ok).toMatchObject({ status: ExecutionStatus.RUNNING, entryName: 'echo', createdAt: 1, startedAt: 1 })
  now = 2
  const complete = await reg.waitExecution('success', { settled: true })
  expect(complete).toMatchObject({ status: ExecutionStatus.SUCCESS, result: 'hello', error: '', durationMs: 6, finishedAt: 2, metadata: { nested: { owner: 'runtime' } } })
  expect(Object.isFrozen(complete?.metadata)).toBe(true)

  now = 3
  const failed = reg.submitTool('fail', {}, { executionId: 'failure' })
  expect(await reg.waitExecution(failed.id, { settled: true })).toMatchObject({ status: ExecutionStatus.FAILURE, result: '', error: 'Error: nope', durationMs: 6 })
})

test('detached executions honor FIFO capacity and cancellation cannot be overwritten by late success', async () => {
  const gates = new Map<string, ReturnType<typeof deferred<string>>>(); const started: string[] = []; let secondSig: AbortSignal | undefined
  const reg = new ExecutionRegistry({
    maxConcurrent: 1,
    runner: (rec, sig) => { started.push(rec.entryName); const g = deferred<string>(); gates.set(rec.entryName, g); if (rec.entryName === 'second') secondSig = sig; return g.promise },
  })
  const first = reg.submit(EntryKind.TOOL, 'first', {}, { executionId: 'first' })
  const second = reg.submit(EntryKind.TOOL, 'second', {}, { executionId: 'second' })
  const third = reg.submit(EntryKind.TOOL, 'third', {}, { executionId: 'third' })
  await tick()
  expect(first.status).toBe(ExecutionStatus.RUNNING); expect(reg.getExecution(second.id)?.status).toBe(ExecutionStatus.PENDING); expect(started).toEqual(['first'])
  expect(reg.cancelExecution(third.id)).toBe(true); expect(reg.getExecution(third.id)?.status).toBe(ExecutionStatus.CANCELLED)

  gates.get('first')?.resolve('first done')
  expect((await reg.waitExecution(first.id, { settled: true }))?.status).toBe(ExecutionStatus.SUCCESS)
  await tick()
  expect(reg.getExecution(second.id)?.status).toBe(ExecutionStatus.RUNNING); expect(started).toEqual(['first', 'second'])
  expect(reg.cancelExecution(second.id)).toBe(true); expect(secondSig?.aborted).toBe(true)
  gates.get('second')?.resolve('late result')
  expect(await reg.waitExecution(second.id, { settled: true })).toMatchObject({ status: ExecutionStatus.CANCELLED, result: '', error: '' })
  expect(reg.cancelExecution(second.id)).toBe(false)
})

test('shutdown memoizes physical cleanup while callers independently timeout and cancellation escalates', async () => {
  const gate = deferred<string>(); let signal: AbortSignal | undefined; let runs = 0
  const reg = new ExecutionRegistry({ runner: (_r, sig) => { runs += 1; signal = sig; return gate.promise } })
  reg.submit(EntryKind.TOOL, 'running', {}, { executionId: 'running' }); await tick()
  await reg.shutdown({ timeoutMs: 0 })
  expect(reg.runningCount).toBe(1); expect(signal?.aborted).toBe(false)
  const waiting = reg.shutdown({ timeoutMs: 1_000 }); let done = false; void waiting.then(() => { done = true })
  await tick(); expect(done).toBe(false)
  await reg.shutdown({ cancelRunning: true, timeoutMs: 0 })
  expect(signal?.aborted).toBe(true); expect(reg.getExecution('running')?.status).toBe(ExecutionStatus.CANCELLED); expect(runs).toBe(1)
  gate.resolve('late success'); await waiting; expect(reg.runningCount).toBe(0)
})

test('shutdown validates every caller before changing registry state', () => {
  const reg = new ExecutionRegistry({ runner: r => r.entryName })
  expect(() => reg.shutdown({ timeoutMs: -1 })).toThrow('timeoutMs must be a non-negative integer')
  expect(() => reg.shutdown({ cancelRunning: 'yes' as unknown as boolean })).toThrow('cancelRunning must be a boolean')
  expect(reg.submit(EntryKind.TOOL, 'still accepted', {}, { executionId: 'accepted' }).id).toBe('accepted')
})

test('retention prunes only settled terminal records and shutdown cancels pending work then rejects submissions', async () => {
  let now = 1; const pending = deferred<string>()
  const reg = new ExecutionRegistry({ maxCompleted: 1, maxConcurrent: 1, now: () => now, runner: r => r.entryName === 'first' ? pending.promise : r.entryName })
  const first = reg.submit(EntryKind.TOOL, 'first', {}, { executionId: 'first' })
  const queued = reg.submit(EntryKind.TOOL, 'queued', {}, { executionId: 'queued' })
  await tick(); await reg.shutdown({ timeoutMs: 0 })
  expect(reg.getExecution(queued.id)?.status).toBe(ExecutionStatus.CANCELLED)
  expect(() => reg.submit(EntryKind.TOOL, 'after')).toThrow('shutting down')
  now = 2; pending.resolve('done')
  expect((await reg.waitExecution(first.id, { settled: true }))?.status).toBe(ExecutionStatus.SUCCESS)
  expect(reg.getExecution(queued.id)).toBeUndefined(); expect(reg.listExecutions().map(r => r.id)).toEqual(['first'])
})
