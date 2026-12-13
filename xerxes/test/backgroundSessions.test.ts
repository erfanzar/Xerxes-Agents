// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { BackgroundSessionManager, BackgroundStatus } from '../src/runtime/backgroundSessions.js'
import { deferred } from './support/tempWorkspace.js'

const tick = async () => { await Promise.resolve(); await Promise.resolve() }

test('background sessions detach, preserve injected timestamps, and expose immutable snapshots', async () => {
  let now = 10
  const metadata = { nested: { mode: 'safe' } }
  const mgr = new BackgroundSessionManager({ now: () => now, runner: s => 'answered:' + s.prompt })
  const sub = mgr.submit('hello', { sessionId: 'session-a', metadata })
  metadata.nested.mode = 'changed'
  expect(sub).toMatchObject({ id: 'session-a', prompt: 'hello', status: BackgroundStatus.RUNNING, startedAt: 10, finishedAt: 0 })
  expect(Object.isFrozen(sub)).toBe(true)
  now = 11
  const settled = await mgr.wait('session-a', { settled: true })
  expect(settled).toMatchObject({
    status: BackgroundStatus.SUCCEEDED, result: 'answered:hello', error: '', startedAt: 10, finishedAt: 11, metadata: { nested: { mode: 'safe' } },
  })
  expect(Object.isFrozen(settled?.metadata)).toBe(true)
  expect(mgr.listSessions()).toHaveLength(1)
})

test('background sessions capture runner failures and maintain FIFO under the concurrency cap', async () => {
  const gates = new Map<string, ReturnType<typeof deferred<string>>>(), started: string[] = []
  const mgr = new BackgroundSessionManager({
    maxConcurrent: 1,
    runner: s => { started.push(s.prompt); const g = deferred<string>(); gates.set(s.prompt, g); return g.promise },
  })
  const first = mgr.submit('first', { sessionId: 'first' }), second = mgr.submit('second', { sessionId: 'second' })
  await tick()
  expect(first.status).toBe(BackgroundStatus.RUNNING)
  expect(mgr.get(second.id)?.status).toBe(BackgroundStatus.PENDING)
  expect(started).toEqual(['first'])
  gates.get('first')?.resolve('first done')
  expect((await mgr.wait(first.id, { settled: true }))?.status).toBe(BackgroundStatus.SUCCEEDED)
  await tick()
  expect(mgr.get(second.id)?.status).toBe(BackgroundStatus.RUNNING)
  expect(started).toEqual(['first', 'second'])
  gates.get('second')?.resolve('second done')
  expect((await mgr.wait(second.id, { settled: true }))?.result).toBe('second done')
  const failures = new BackgroundSessionManager({ runner: () => { throw new Error('nope') } })
  const failed = failures.submit('fail', { sessionId: 'failed' })
  expect(await failures.wait(failed.id, { settled: true })).toMatchObject({ status: BackgroundStatus.FAILED, result: '', error: 'Error: nope' })
})

test('cancellation aborts cooperative runners, retains cancelled state against late success, and skips pending work', async () => {
  const firstGate = deferred<string>(), started: string[] = []
  let firstSignal: AbortSignal | undefined
  const mgr = new BackgroundSessionManager({
    maxConcurrent: 1,
    runner: (s, sig) => { started.push(s.prompt); if (s.prompt === 'first') { firstSignal = sig; return firstGate.promise } return 'should not run' },
  })
  const first = mgr.submit('first', { sessionId: 'first' }), pending = mgr.submit('pending', { sessionId: 'pending' })
  await tick()
  expect(mgr.cancel(pending.id)).toBe(true)
  expect(mgr.get(pending.id)?.status).toBe(BackgroundStatus.CANCELLED)
  expect(mgr.cancel(first.id)).toBe(true)
  expect(firstSignal?.aborted).toBe(true)
  expect(mgr.get(first.id)?.status).toBe(BackgroundStatus.CANCELLED)
  firstGate.resolve('late success')
  expect(await mgr.wait(first.id, { settled: true })).toMatchObject({ status: BackgroundStatus.CANCELLED, result: '', error: '' })
  expect(started).toEqual(['first'])
  expect(mgr.cancel(first.id)).toBe(false)
})

test('shutdown memoizes physical cleanup while callers independently timeout and cancellation escalates', async () => {
  const gate = deferred<string>()
  let signal: AbortSignal | undefined, runs = 0
  const mgr = new BackgroundSessionManager({ runner: (_s, sig) => { runs += 1; signal = sig; return gate.promise } })
  mgr.submit('running', { sessionId: 'running' })
  await tick()
  await mgr.shutdown({ timeoutMs: 0 })
  expect(mgr.runningCount).toBe(1)
  expect(signal?.aborted).toBe(false)
  const waiting = mgr.shutdown({ timeoutMs: 1_000 })
  let waitingReturned = false
  void waiting.then(() => { waitingReturned = true })
  await tick()
  expect(waitingReturned).toBe(false)
  await mgr.shutdown({ cancelRunning: true, timeoutMs: 0 })
  expect(signal?.aborted).toBe(true)
  expect(mgr.get('running')?.status).toBe(BackgroundStatus.CANCELLED)
  expect(runs).toBe(1)
  gate.resolve('late success')
  await waiting
  expect(mgr.runningCount).toBe(0)
})

test('shutdown validates every caller before changing manager state', () => {
  const mgr = new BackgroundSessionManager({ runner: s => s.prompt })
  expect(() => mgr.shutdown({ timeoutMs: -1 })).toThrow('timeoutMs must be a non-negative integer')
  expect(() => mgr.shutdown({ cancelRunning: 'yes' as unknown as boolean })).toThrow('cancelRunning must be a boolean')
  expect(mgr.submit('still accepted', { sessionId: 'accepted' }).id).toBe('accepted')
})

test('completed retention prunes only settled terminal sessions and shutdown rejects new submissions', async () => {
  let now = 1
  const mgr = new BackgroundSessionManager({ maxCompleted: 2, now: () => now, runner: s => s.prompt })
  for (const [n, id] of [[1, 'one'], [2, 'two'], [3, 'three']] as const) {
    now = n; await mgr.wait(mgr.submit(id, { sessionId: id }).id, { settled: true })
  }
  expect(mgr.get('one')).toBeUndefined()
  expect(mgr.listSessions().map(s => s.id)).toEqual(['two', 'three'])
  await mgr.shutdown()
  expect(() => mgr.submit('after shutdown')).toThrow('shutting down')
})
