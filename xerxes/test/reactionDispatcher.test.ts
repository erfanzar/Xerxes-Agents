// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ReactionDispatcher } from '../src/runtime/reactionDispatcher.js'
import { ReactionMailbox } from '../src/runtime/reactionMailbox.js'
import { deferred, waitUntil } from './support/tempWorkspace.js'

const setup = (offer = true) => {
  const mb = new ReactionMailbox(':memory:')
  if (offer) { mb.configure({ owner: 'owner', runId: 'watch', expiresAt: Date.now() + 60_000, maxReactions: 3, maxDurationMs: 100 }); mb.offer('owner', 'watch', 1) }
  return mb
}
type DispOpts = ConstructorParameters<typeof ReactionDispatcher>[1]
const run = async (mb: ReactionMailbox, opts: DispOpts, fn: (d: ReactionDispatcher) => Promise<void>, cleanup?: () => void) => {
  const d = new ReactionDispatcher(mb, opts)
  try { await fn(d) } finally { cleanup?.(); await d.close(); mb.close() }
}
const passAdmit: DispOpts['admit'] = async (_o, w) => w()

test('queued cancellation prevents claiming and never invokes the provider', async () => {
  const mb = setup(), gate = deferred<void>(); let calls = 0
  await run(mb, { admit: async (_o, w) => { await gate.promise; await w() }, run: async () => { calls++ } }, async d => {
    const work = d.dispatch('owner'); d.cancel('owner'); gate.resolve(); await work
    expect(calls).toBe(0); expect(mb.unresolved('owner')).toEqual([]); expect(mb.claim('owner')).toBeUndefined()
  })
})

test('deadline abort does not release ownership while the executor still runs', async () => {
  const mb = setup(), started = deferred<void>(), cleanup = deferred<void>(); let sig: AbortSignal | undefined, calls = 0
  await run(mb, { admit: passAdmit, run: async (_c, a) => { sig = a; calls++; started.resolve(); await cleanup.promise } }, async d => {
    const work = d.dispatch('owner'); await started.promise; await waitUntil(() => Boolean(sig?.aborted), 500, 5)
    expect(sig?.aborted).toBe(true); mb.offer('owner', 'watch', 2); expect(d.dispatch('owner')).toBe(work); expect(mb.claim('owner')).toBeUndefined(); expect(calls).toBe(1)
    cleanup.resolve(); await work; expect(mb.unresolved('owner')).toEqual([]); expect(calls).toBe(2); expect(mb.claim('owner')).toBeUndefined()
  }, () => cleanup.resolve())
})

test('executor failure is observable and settles its claim without retrying its evidence', async () => {
  const mb = setup()
  await run(mb, { admit: passAdmit, run: async () => { throw new Error('provider down') } }, async d => {
    await expect(d.dispatch('owner')).rejects.toThrow('provider down'); expect(mb.unresolved('owner')).toEqual([]); expect(mb.claim('owner')).toBeUndefined()
  })
})

test('events offered during execution are drained after releasing and reacquiring admission', async () => {
  const mb = setup(), seen: number[] = []; let admissions = 0
  await run(mb, { admit: async (_o, w) => { admissions++; await w() }, run: async c => { seen.push(c.throughSequence); if (seen.length === 1) mb.offer('owner', 'watch', 4) } }, async d => {
    await d.dispatch('owner'); expect(seen).toEqual([1, 4]); expect(admissions).toBe(3); expect(mb.unresolved('owner')).toEqual([])
  })
})

test('per-watch revocation interrupts only the matching active reaction', async () => {
  const mb = setup(), started = deferred<void>(), cleanup = deferred<void>(); let sig: AbortSignal | undefined
  mb.configure({ owner: 'owner', runId: 'other', expiresAt: Date.now() + 60_000, maxReactions: 1, maxDurationMs: 5000 })
  await run(mb, { admit: passAdmit, run: async (_c, a) => { sig = a; started.resolve(); await cleanup.promise } }, async d => {
    const work = d.dispatch('owner'); await started.promise
    mb.cancel('owner', 'other'); expect(sig?.aborted).toBe(false)
    mb.cancel('other-owner', 'watch'); expect(sig?.aborted).toBe(false)
    mb.cancel('owner', 'watch'); expect(sig?.aborted).toBe(true); expect(mb.unresolved('owner')).toHaveLength(1)
    cleanup.resolve(); await work; expect(mb.unresolved('owner')).toEqual([]); expect(mb.offer('owner', 'watch', 2)).toBe(false)
  }, () => cleanup.resolve())
})

test('reconciliation offers previously unqueued durable events once and respects cancellation', async () => {
  const mb = setup(false), seen: number[] = []
  for (const runId of ['watch', 'stopped']) mb.configure({ owner: 'owner', runId, expiresAt: Date.now() + 60_000, maxReactions: 3, maxDurationMs: 1000 })
  mb.cancel('owner', 'stopped')
  await run(mb, { admit: passAdmit, run: async c => { seen.push(c.throughSequence) } }, async d => {
    expect(mb.claim('owner')).toBeUndefined()
    await d.reconcile('owner', id => { expect(id).toBe('watch'); return 4 }); await d.reconcile('owner', () => 4)
    expect(seen).toEqual([4]); expect(mb.inspect('owner', 'watch')).toMatchObject({ attempts: 1, pendingEvents: 0 })
    await d.reconcile('owner', () => 5); expect(seen).toEqual([4, 5])
  })
})

test('reconciliation never reads evidence or starts work while an executor is unresolved', async () => {
  const mb = setup(), claim = mb.claim('owner')!; let read = false, ran = false
  await run(mb, { admit: passAdmit, run: async () => { ran = true } }, async d => {
    await d.reconcile('owner', () => { read = true; return 3 })
    expect(read).toBe(false); expect(ran).toBe(false); expect(mb.unresolved('owner')).toEqual([claim])
  }, () => mb.settle(claim, 'cancelled'))
})

for (const failure of ['cancel', 'throw'] as const) test(`one watch's ${failure} does not strand another queued watch`, async () => {
  const mb = setup(), started = deferred<void>(), cleanup = deferred<void>(), seen: string[] = []; let sig: AbortSignal | undefined
  mb.configure({ owner: 'owner', runId: 'next', expiresAt: Date.now() + 70_000, maxReactions: 1, maxDurationMs: 5000 })
  await run(mb, {
    admit: passAdmit,
    run: async (c, a) => { seen.push(c.runId); if (c.runId === 'watch') { sig = a; started.resolve(); await cleanup.promise; if (failure === 'throw') throw new Error('first provider failed') } else expect(a.aborted).toBe(false) },
  }, async d => {
    const observed = d.dispatch('owner').catch(e => e); await started.promise; mb.offer('owner', 'next', 1)
    if (failure === 'cancel') d.cancel('owner', 'watch')
    expect(sig?.aborted).toBe(failure === 'cancel'); expect(seen).toEqual(['watch']); expect(mb.claim('owner')).toBeUndefined()
    cleanup.resolve(); const res = await observed
    if (failure === 'throw') expect(res.message).toBe('first provider failed')
    expect(seen).toEqual(['watch', 'next']); expect(mb.inspect('owner', 'next')?.lastOutcome).toBe('completed')
  }, () => cleanup.resolve())
})

test('completion arriving after an empty admission check still wakes the owner', async () => {
  const mb = setup(false), seen: string[] = []; let admissions = 0, joined: Promise<void> | undefined, dispRef!: ReactionDispatcher
  mb.configure({ owner: 'owner', runId: 'late-watch', expiresAt: Date.now() + 60_000, maxReactions: 1, maxDurationMs: 1000 })
  await run(mb, { admit: async (_o, w) => { await w(); if (++admissions === 1) { mb.offer('owner', 'late-watch', 1); joined = dispRef.dispatch('owner') } }, run: async c => { seen.push(c.runId) } }, async d => {
    dispRef = d; const first = d.dispatch('owner'); await first
    expect(joined).toBe(first); expect(seen).toEqual(['late-watch']); expect(mb.inspect('owner', 'late-watch')).toMatchObject({ attempts: 1, pendingEvents: 0 })
  })
})

test('a completion in the promise settlement microtask starts a fresh drain', async () => {
  const mb = setup(false); let admissions = 0, calls = 0, joined: Promise<void> | undefined, dispRef!: ReactionDispatcher
  mb.configure({ owner: 'owner', runId: 'settling-watch', expiresAt: Date.now() + 60_000, maxReactions: 1, maxDurationMs: 1000 })
  await run(mb, {
    admit: async (_o, w) => { await w(); if (++admissions === 1) queueMicrotask(() => queueMicrotask(() => { mb.offer('owner', 'settling-watch', 1); joined = dispRef.dispatch('owner') })) },
    run: async () => { calls++ },
  }, async d => {
    dispRef = d; await d.dispatch('owner'); await joined
    expect(calls).toBe(1); expect(mb.inspect('owner', 'settling-watch')).toMatchObject({ attempts: 1, pendingEvents: 0 })
  })
})
