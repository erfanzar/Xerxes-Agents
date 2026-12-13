// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { ReactionMailbox } from '../src/runtime/reactionMailbox.js'
import { withTempDir } from './support/tempWorkspace.js'

const policy = { owner: 'owner', runId: 'watch', expiresAt: 10_000, maxReactions: 2, maxDurationMs: 1000 }
const withMem = (fn: (mb: ReactionMailbox) => void, now: () => number = () => 100): void => {
  const mb = new ReactionMailbox(':memory:', now)
  try { fn(mb) } finally { mb.close() }
}

test('bursts coalesce, new events wait for the active claim, and attempts are bounded', () => withMem(mb => {
  mb.configure(policy); expect(mb.claim('owner')).toBeUndefined()
  mb.offer('owner', 'watch', 1); mb.offer('owner', 'watch', 5)
  const first = mb.claim('owner')!
  expect(first).toMatchObject({ fromSequence: 1, throughSequence: 5, deadline: 1100 }); expect(mb.isAuthorized(first)).toBe(true)
  mb.offer('owner', 'watch', 9); expect(mb.claim('owner')).toBeUndefined()
  mb.settle(first, 'completed')
  const second = mb.claim('owner')!; expect(second).toMatchObject({ fromSequence: 6, throughSequence: 9 })
  mb.settle(second, 'failed', 'provider failure')
  expect(mb.offer('owner', 'watch', 10)).toBe(false); expect(mb.claim('owner')).toBeUndefined()
}))

test('cancellation revokes authority without releasing an unsettled executor', () => {
  let now = 100
  withMem(mb => {
    mb.configure(policy); mb.configure({ ...policy, runId: 'second' }); mb.offer('owner', 'watch', 1)
    const claim = mb.claim('owner')!; now = 2000; expect(mb.isAuthorized(claim)).toBe(false)
    mb.offer('owner', 'second', 1); expect(mb.claim('owner')).toBeUndefined()
    mb.cancel('owner'); mb.settle(claim, 'interrupted')
    expect(mb.claim('owner')).toBeUndefined(); expect(mb.offer('owner', 'second', 2)).toBe(false)
    expect(() => mb.settle(claim, 'completed')).toThrow('differently')
  }, () => now)
})

test('reopen preserves claims and two connections cannot admit overlapping owner work', () => withTempDir(dir => {
  const path = join(dir, 'mailbox.sqlite')
  let first = new ReactionMailbox(path, () => 100); const second = new ReactionMailbox(path, () => 100)
  try {
    first.configure(policy); first.offer('owner', 'watch', 2)
    const claim = first.claim('owner')!; expect(second.claim('owner')).toBeUndefined()
    first.close(); first = new ReactionMailbox(path, () => 5000)
    expect(first.unresolved('owner')).toEqual([claim]); expect(first.claim('owner')).toBeUndefined()
    expect(first.unresolved('other')).toEqual([]); expect(first.offer('other', 'watch', 3)).toBe(false)
    expect(() => first.settle({ ...claim, owner: 'other' }, 'completed')).toThrow('Unknown')
    first.settle(claim, 'interrupted', 'executor confirmed stopped'); first.offer('owner', 'watch', 3)
    expect(first.claim('owner')?.fromSequence).toBe(3)
  } finally { first.close(); second.close() }
}, 'xerxes-mailbox-'))

test('reaction health distinguishes queued, active, unsettled cancellation and exhausted budgets', () => {
  let now = 100
  withMem(mb => {
    mb.configure({ ...policy, maxReactions: 1 })
    expect(mb.inspect('other', 'watch')).toBeUndefined(); expect(mb.inspect('owner', 'watch')?.state).toBe('waiting')
    mb.offer('owner', 'watch', 2); expect(mb.inspect('owner', 'watch')).toMatchObject({ state: 'queued', pendingEvents: 2, attempts: 0 })
    const claim = mb.claim('owner')!
    expect(mb.inspect('owner', 'watch')).toMatchObject({ state: 'running', activeClaimId: claim.id, attempts: 1, pendingEvents: 0 })
    now = 2000; expect(mb.inspect('owner', 'watch')?.state).toBe('awaiting-cleanup')
    mb.settle(claim, 'failed', 'provider unavailable')
    expect(mb.inspect('owner', 'watch')).toMatchObject({ state: 'exhausted', activeClaimId: null, lastOutcome: 'failed', lastError: 'provider unavailable' })
    mb.configure({ ...policy, runId: 'another' }); mb.offer('owner', 'another', 1)
    const next = mb.claim('owner')!; mb.cancel('owner', 'another')
    expect(mb.inspect('owner', 'another')?.state).toBe('cancelling')
    mb.settle(next, 'cancelled'); expect(mb.inspect('owner', 'another')?.state).toBe('cancelled')
  }, () => now)
})

test('restart records a dead executor as interrupted and revokes all its session grants', () => withTempDir(dir => {
  const path = join(dir, 'mailbox.sqlite')
  let mb = new ReactionMailbox(path, () => 100, { pid: 900001, isAlive: () => true })
  try {
    mb.configure(policy); mb.configure({ ...policy, runId: 'second' }); mb.offer('owner', 'watch', 1)
    const claim = mb.claim('owner')!; mb.offer('owner', 'second', 2); mb.close()
    mb = new ReactionMailbox(path, () => 200, { isAlive: () => false })
    expect(mb.unresolved('owner')).toEqual([])
    expect(mb.inspect('owner', 'watch')).toMatchObject({ state: 'cancelled', lastOutcome: 'interrupted', attempts: 1 })
    expect(mb.inspect('owner', 'watch')?.lastError).toContain('effects may be incomplete')
    expect(mb.inspect('owner', 'second')?.state).toBe('cancelled'); expect(mb.claim('owner')).toBeUndefined()
    expect(() => mb.settle(claim, 'completed')).toThrow('differently')
  } finally { mb.close() }
}, 'xerxes-reaction-recovery-'))

test('live or reused executor PIDs remain fenced even after the deadline', () => withTempDir(dir => {
  const path = join(dir, 'mailbox.sqlite')
  const first = new ReactionMailbox(path, () => 100, { pid: 900002, isAlive: () => true })
  try {
    first.configure(policy); first.offer('owner', 'watch', 1); const claim = first.claim('owner')!
    const next = new ReactionMailbox(path, () => 5000, { isAlive: () => true })
    try { expect(next.unresolved('owner')).toEqual([claim]); expect(next.inspect('owner', 'watch')?.state).toBe('awaiting-cleanup'); expect(next.claim('owner')).toBeUndefined() }
    finally { next.close() }
  } finally { first.close() }
}, 'xerxes-reaction-live-'))

test('legacy claims without executor identity remain unresolved after schema migration', () => withTempDir(dir => {
  const path = join(dir, 'mailbox.sqlite')
  const legacy = new Database(path)
  legacy.exec(`CREATE TABLE reaction_claims (id TEXT PRIMARY KEY, owner TEXT NOT NULL, run_id TEXT NOT NULL, first INTEGER NOT NULL, last INTEGER NOT NULL, deadline INTEGER NOT NULL, outcome TEXT NOT NULL, error TEXT); INSERT INTO reaction_claims VALUES('old','owner','watch',1,1,50,'claimed',NULL);`)
  legacy.close()
  const mb = new ReactionMailbox(path, () => 100, { isAlive: () => false })
  try {
    mb.configure(policy); mb.offer('owner', 'watch', 2)
    expect(mb.unresolved('owner')[0]?.id).toBe('old'); expect(mb.inspect('owner', 'watch')?.state).toBe('awaiting-cleanup'); expect(mb.claim('owner')).toBeUndefined()
  } finally { mb.close() }
}, 'xerxes-reaction-legacy-'))

test('usage is charged once per settled claim and missing observations remain incomplete', () => withMem(mb => {
  mb.configure(policy); mb.offer('owner', 'watch', 1)
  const first = mb.claim('owner')!; expect(mb.inspect('owner', 'watch')?.usage.complete).toBe(false)
  mb.settle(first, 'completed', undefined, { inputTokens: 120, outputTokens: 30, complete: true })
  mb.settle(first, 'completed', undefined, { inputTokens: 120, outputTokens: 30, complete: true })
  expect(mb.inspect('owner', 'watch')?.usage).toEqual({ inputTokens: 120, outputTokens: 30, complete: true })
  mb.offer('owner', 'watch', 2); const second = mb.claim('owner')!
  expect(() => mb.settle(second, 'completed', undefined, { inputTokens: -1, outputTokens: 0, complete: true })).toThrow('usage')
  mb.settle(second, 'failed', 'no usage returned')
  expect(mb.inspect('owner', 'watch')?.usage).toEqual({ inputTokens: 120, outputTokens: 30, complete: false })
}))

test('live usage checkpoints are monotonic, claim scoped, and preserved by unknown settlement', () => withMem(mb => {
  mb.configure(policy); mb.offer('owner', 'watch', 1)
  const claim = mb.claim('owner')!; const usage = { inputTokens: 12, outputTokens: 3, complete: true }
  mb.checkpointUsage(claim, usage); mb.checkpointUsage(claim, usage)
  expect(mb.inspect('owner', 'watch')?.usage).toEqual({ ...usage, complete: false })
  expect(() => mb.checkpointUsage({ ...claim, owner: 'other' }, usage)).toThrow('claim')
  expect(() => mb.checkpointUsage({ ...claim, throughSequence: 2 }, usage)).toThrow('claim')
  expect(() => mb.checkpointUsage(claim, { ...usage, inputTokens: 1 })).toThrow('decreasing')
  expect(() => mb.settle(claim, 'completed', undefined, { ...usage, inputTokens: 1 })).toThrow('decrease')
  mb.cancel('owner', 'watch'); mb.checkpointUsage(claim, { ...usage, inputTokens: 15 })
  mb.settle(claim, 'cancelled', 'executor ended without final counters')
  expect(mb.inspect('owner', 'watch')?.usage).toEqual({ inputTokens: 15, outputTokens: 3, complete: false })
  expect(() => mb.checkpointUsage(claim, usage)).toThrow('claim')
}))

test('abrupt executor death preserves the authoritative reaction aggregate without replay', () => withTempDir(async dir => {
  const path = join(dir, 'mailbox.sqlite')
  const script = `import { ReactionMailbox } from ${JSON.stringify(join(import.meta.dir, '../src/runtime/reactionMailbox.ts'))}; const m = new ReactionMailbox(${JSON.stringify(path)}); m.configure({owner:'owner',runId:'watch',expiresAt:Date.now()+60000,maxReactions:2,maxDurationMs:5000}); m.offer('owner','watch',1); const c = m.claim('owner'); m.checkpointUsage(c,{inputTokens:23,outputTokens:7,complete:true}); console.log('checkpoint persisted'); setInterval(() => {},1000);`
  const child = Bun.spawn([process.execPath, '-e', script], { stdout: 'pipe', stderr: 'pipe' })
  let mb: ReactionMailbox | undefined
  try {
    const reader = child.stdout.getReader(); const ready = await reader.read(); reader.releaseLock()
    expect(new TextDecoder().decode(ready.value)).toContain('checkpoint persisted')
    child.kill(9); await child.exited
    mb = new ReactionMailbox(path)
    expect(mb.inspect('owner', 'watch')).toMatchObject({ state: 'cancelled', lastOutcome: 'interrupted', usage: { inputTokens: 23, outputTokens: 7, complete: false } })
    expect(mb.claim('owner')).toBeUndefined()
    mb.close(); mb = new ReactionMailbox(path)
    expect(mb.inspect('owner', 'watch')?.usage.inputTokens).toBe(23)
  } finally { child.kill(9); await child.exited; mb?.close() }
}, 'xerxes-mailbox-crash-'), 10_000)

test.each(['completed', 'failed', 'cancelled', 'interrupted'] as const)('settled %s one-shot reactions release grant capacity without deleting evidence', outcome => withMem(mb => {
  for (let i = 0; i < 20; i++) {
    const runId = `completion-${i}`; mb.configure({ ...policy, runId, maxReactions: 1 }); mb.offer('owner', runId, 1)
    const claim = mb.claim('owner')!; expect(claim.runId).toBe(runId); mb.settle(claim, outcome)
  }
  expect(mb.inspect('owner', 'completion-0')).toMatchObject({ state: 'exhausted', attempts: 1, lastOutcome: outcome })
  expect(mb.claim('owner')).toBeUndefined()
}))

test.each(['live', 'cancelled', 'expired'] as const)('unsettled %s execution still occupies grant capacity', state => {
  let now = 100
  withMem(mb => {
    mb.configure({ ...policy, runId: 'active', maxReactions: 1, expiresAt: 200 }); mb.offer('owner', 'active', 1)
    const claim = mb.claim('owner')!
    if (state === 'cancelled') mb.cancel('owner', 'active')
    if (state === 'expired') now = 300
    for (let i = 0; i < 15; i++) mb.configure({ ...policy, runId: `waiting-${i}` })
    expect(() => mb.configure({ ...policy, runId: 'overflow' })).toThrow('limit reached')
    expect(mb.unresolved('owner')).toHaveLength(1)
    mb.settle(claim, 'cancelled')
    expect(() => mb.configure({ ...policy, runId: 'replacement' })).not.toThrow()
    expect(mb.inspect('owner', 'active')?.lastOutcome).toBe('cancelled')
  }, () => now)
})

test.each(['exhausted', 'unknown'] as const)('persistent reaction token threshold rejects %s usage without starving another watch', kind => withTempDir(dir => {
  const path = join(dir, 'mailbox.sqlite'); let mb = new ReactionMailbox(path, () => 100)
  try {
    mb.configure({ ...policy, maxTotalTokens: 10 }); mb.offer('owner', 'watch', 1)
    const claim = mb.claim('owner')!; expect(claim.tokenBudget).toEqual({ maximum: 10, priorTokens: 0, priorComplete: true })
    mb.settle(claim, 'completed', undefined, { inputTokens: 7, outputTokens: 3, complete: kind === 'exhausted' })
    mb.close(); mb = new ReactionMailbox(path, () => 100)
    mb.offer('owner', 'watch', 2); expect(mb.claim('owner')).toBeUndefined()
    expect(mb.inspect('owner', 'watch')).toMatchObject({ state: 'exhausted', attempts: 1, pendingEvents: 1, tokenBudget: { maximum: 10, blocked: true } })
    mb.configure({ ...policy, runId: 'other' }); mb.offer('owner', 'other', 1); expect(mb.claim('owner')?.runId).toBe('other')
  } finally { mb.close() }
}, 'reaction-token-limit-'))

test('reaction claims carry measured prior consumption for provider admission', () => withMem(mb => {
  mb.configure({ ...policy, maxTotalTokens: 20 }); mb.offer('owner', 'watch', 1)
  mb.settle(mb.claim('owner')!, 'completed', undefined, { inputTokens: 7, outputTokens: 3, complete: true })
  mb.offer('owner', 'watch', 2); expect(mb.claim('owner')?.tokenBudget).toEqual({ maximum: 20, priorTokens: 10, priorComplete: true })
}))

test('token-exhausted policies release capacity while retaining accounting', () => withMem(mb => {
  for (let i = 0; i < 20; i++) {
    const runId = `watch-${i}`; mb.configure({ ...policy, runId, maxTotalTokens: 1 }); mb.offer('owner', runId, 1)
    mb.settle(mb.claim('owner')!, 'completed', undefined, { inputTokens: 1, outputTokens: 0, complete: true })
  }
  expect(mb.inspect('owner', 'watch-0')).toMatchObject({ usage: { inputTokens: 1, complete: true }, tokenBudget: { blocked: true } })
}))

test('guarded policy edits preserve spend and cursors, reject active/stale edits, and survive restart', () => withTempDir(dir => {
  const path = join(dir, 'mailbox.sqlite'); let mb = new ReactionMailbox(path, () => 100)
  try {
    mb.configure({ ...policy, maxTotalTokens: 10 }); const initial = mb.inspect('owner', 'watch')!.policy!
    mb.offer('owner', 'watch', 1); expect(() => mb.updatePolicy('owner', 'watch', initial)).toThrow('changed')
    const claim = mb.claim('owner')!; expect(() => mb.updatePolicy('owner', 'watch', mb.inspect('owner', 'watch')!.policy!)).toThrow('active reaction')
    mb.settle(claim, 'completed', undefined, { inputTokens: 7, outputTokens: 3, complete: true }); mb.offer('owner', 'watch', 2)
    const before = mb.inspect('owner', 'watch')!
    expect(() => mb.updatePolicy('other', 'watch', before.policy!)).toThrow('Unknown')
    mb.updatePolicy('owner', 'watch', { ...before.policy!, maxReactions: 3, maxTotalTokens: 30 })
    expect(() => mb.updatePolicy('owner', 'watch', before.policy!)).toThrow('changed')
    mb.close(); mb = new ReactionMailbox(path, () => 100)
    expect(mb.inspect('owner', 'watch')).toMatchObject({ attempts: 1, pendingEvents: 1, usage: { inputTokens: 7, outputTokens: 3 }, policy: { maxReactions: 3, maxTotalTokens: 30 } })
    const next = mb.claim('owner')!; expect(next).toMatchObject({ fromSequence: 2, throughSequence: 2, tokenBudget: { priorTokens: 10, maximum: 30 } })
    mb.settle(next, 'completed', undefined, { inputTokens: 2, outputTokens: 1, complete: true })
    mb.cancel('owner', 'watch'); expect(() => mb.updatePolicy('owner', 'watch', mb.inspect('owner', 'watch')!.policy!)).toThrow('Cancelled')
  } finally { mb.close() }
}, 'reaction-policy-edit-'))
