// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { RunHistory } from '../src/runtime/runHistory.js'
import { withTempDir } from './support/tempWorkspace.js'

const input = { ownerSessionId: 'owner', workspace: '/repo', kind: 'schedule' as const, sourceId: 'cron-1', title: 'Run tests' }
const withMem = (fn: (h: RunHistory) => void, opts?: ConstructorParameters<typeof RunHistory>[1]): void => {
  const h = new RunHistory(':memory:', opts); try { fn(h) } finally { h.close() }
}

test('run completion and versioned acknowledgement survive reconnect and are owner scoped', () => withTempDir(dir => {
  const path = join(dir, 'runs.sqlite'); let h = new RunHistory(path)
  try {
    const run = h.start(input); expect(h.list('owner', { unreadOnly: true })).toEqual([])
    const completed = h.finish('owner', run.id, 'succeeded', { output: 'tests passed' })
    expect(completed.unread).toBe(true); expect(h.inspect('other', run.id)).toBeUndefined()
    expect(() => h.acknowledge('other', run.id, completed.revision)).toThrow()
    expect(() => h.acknowledge('owner', run.id, run.revision)).toThrow('changed')
    h.close(); h = new RunHistory(path); expect(h.list('owner', { unreadOnly: true })).toHaveLength(1)
    h.acknowledge('owner', run.id, completed.revision); h.close(); h = new RunHistory(path)
    expect(h.list('owner', { unreadOnly: true })).toEqual([])
    expect(h.inspect('owner', run.id)?.output).toBe('tests passed')
    expect(() => h.finish('owner', run.id, 'failed')).toThrow('different outcome')
  } finally { h.close() }
}, 'xerxes-runs-'))

test('restart marks dead owners interrupted while preserving live runs and bounded output', () => withTempDir(dir => {
  const path = join(dir, 'runs.sqlite'); let h = new RunHistory(path, { pid: 99999, isAlive: () => true })
  try {
    const dead = h.start(input); h.close()
    h = new RunHistory(path, { isAlive: pid => pid === process.pid })
    expect(h.inspect('owner', dead.id)).toMatchObject({ state: 'interrupted', unread: true })
    const live = h.start(input)
    const second = new RunHistory(path); try { expect(second.inspect('owner', live.id)?.state).toBe('running') } finally { second.close() }
    const finished = h.finish('owner', live.id, 'failed', { output: 'x'.repeat(90_000), error: 'exit 1' })
    expect(finished.output.length).toBe(64_000); expect(finished.outputTruncated).toBe(true)
    expect(() => h.list('owner', { limit: 99999 })).toThrow()
  } finally { h.close() }
}, 'xerxes-runs-recovery-'))

test('completion listeners fire once after persistence and keep quiet foreground successes out of the inbox', () => withMem(h => {
  const seen: string[] = []
  const unsub = h.subscribe(r => { expect(h.inspect(r.ownerSessionId, r.id)?.state).toBe(r.state); seen.push(r.id) })
  const run = h.start(input); h.checkpointOutput('owner', run.id, 'partial output')
  h.finish('owner', run.id, 'failed', { error: 'failure' }); h.finish('owner', run.id, 'failed')
  expect(h.inspect('owner', run.id)?.output).toBe('partial output'); expect(seen).toEqual([run.id])
  h.finish('owner', h.start(input).id, 'succeeded', { notify: false }); expect(seen).toEqual([run.id])
  unsub(); h.finish('owner', h.start(input).id, 'failed'); expect(seen).toEqual([run.id])
}))

test('monitor evidence replays after reopening with stable cursors and revision-aware attention', () => withTempDir(dir => {
  const path = join(dir, 'runs.sqlite'); let h = new RunHistory(path)
  try {
    const run = h.start({ ...input, kind: 'monitor' }); const first = { sequence: 1, text: 'error first', at: 100 }
    expect(h.appendEvent('owner', run.id, first, first.text)).toBe(true)
    const rev = h.inspect('owner', run.id)!.revision; expect(h.list('owner', { unreadOnly: true })).toHaveLength(1)
    h.acknowledge('owner', run.id, rev)
    expect(h.appendEvent('owner', run.id, first, first.text)).toBe(false); expect(h.inspect('owner', run.id)?.unread).toBe(false)
    h.appendEvent('owner', run.id, { sequence: 2, text: 'error second', at: 101 }, 'second tail')
    expect(() => h.acknowledge('owner', run.id, rev)).toThrow('changed')
    h.close(); h = new RunHistory(path)
    const page = h.events('owner', run.id, 0, 1); expect(page).toEqual({ events: [first], nextCursor: 1, hasMore: true })
    expect(h.events('owner', run.id, page.nextCursor)).toEqual({ events: [{ sequence: 2, text: 'error second', at: 101 }], nextCursor: 2, hasMore: false })
    expect(h.events('owner', run.id, 2).events).toEqual([]); expect(h.inspect('owner', run.id)?.output).toBe('second tail')
    expect(() => h.events('other', run.id)).toThrow('Unknown run')
    expect(() => h.appendEvent('other', run.id, first, 'spoof')).toThrow('Unknown run')
    expect(() => h.events('owner', run.id, -1)).toThrow('cursor')
  } finally { h.close() }
}, 'xerxes-event-replay-'))

test('event conflicts and gaps cannot overwrite evidence or update its displayed tail', () => withMem(h => {
  const run = h.start({ ...input, kind: 'monitor' })
  h.appendEvent('owner', run.id, { sequence: 1, text: 'original', at: 1 }, 'original')
  expect(() => h.appendEvent('owner', run.id, { sequence: 1, text: 'conflict', at: 1 }, 'wrong')).toThrow('Conflicting')
  expect(() => h.appendEvent('owner', run.id, { sequence: 3, text: 'gap', at: 3 }, 'wrong')).toThrow('gap')
  expect(h.inspect('owner', run.id)?.output).toBe('original')
  h.finish('owner', run.id, 'cancelled')
  expect(() => h.appendEvent('owner', run.id, { sequence: 2, text: 'too late', at: 2 }, 'wrong')).toThrow('completed')
  expect(h.events('owner', run.id).events).toHaveLength(1); expect(h.inspect('owner', run.id)?.output).toBe('original')
}))

test('schedule history filters before limiting and keeps workspace isolation', () => {
  let t = 0
  withMem(h => {
    const wanted = h.start(input)
    for (let i = 0; i < 120; i++) h.start({ ...input, sourceId: `other-${i}` })
    h.start({ ...input, kind: 'agent' }); h.start({ ...input, workspace: '/foreign' })
    expect(h.listWorkspace('/repo', { sourceId: 'cron-1', kind: 'schedule', limit: 1 }).map(r => r.id)).toEqual([wanted.id])
    expect(h.list('stranger', { sourceId: 'cron-1', kind: 'schedule' })).toEqual([])
  }, { now: () => ++t })
})

test('run pages preserve timestamp ties and remain stable when newer results arrive', () => {
  let now = 100
  withMem(h => {
    for (let i = 0; i < 205; i++) h.start({ ...input, title: String(i) })
    const expected = h.list('owner', { limit: 500 }).map(r => r.id)
    const first = h.list('owner'); const last = first.at(-1)!; now = 200
    h.start({ ...input, title: 'New arrival' }); h.start({ ...input, ownerSessionId: 'other' })
    const second = h.list('owner', { before: { startedAt: last.startedAt, id: last.id } }); const next = second.at(-1)!
    const third = h.list('owner', { before: { startedAt: next.startedAt, id: next.id } })
    expect([...first, ...second, ...third].map(r => r.id)).toEqual(expected); expect(third).toHaveLength(5)
    expect(() => h.list('owner', { before: { startedAt: NaN, id: 'x' } })).toThrow('cursor')
  }, { now: () => now })
})

test('state and kind filters apply before paging and preserve owner isolation', () => {
  let now = 1
  withMem(h => {
    const failed = h.start({ ...input, kind: 'agent', title: 'Old failure' }); h.finish('owner', failed.id, 'failed')
    h.finish('other', h.start({ ...input, ownerSessionId: 'other', kind: 'agent' }).id, 'failed')
    for (let i = 0; i < 120; i++) h.start(input)
    expect(h.list('owner', { kind: 'agent', state: 'failed' }).map(r => r.id)).toEqual([failed.id])
    expect(h.listWorkspace('/repo', { state: 'failed' })).toHaveLength(2)
    expect(h.list('owner', { state: 'running', limit: 10 })).toHaveLength(10)
  }, { now: () => now++ })
})

test('attempt usage persists independently, is owner scoped, and finishes atomically with the outcome', () => withTempDir(dir => {
  const path = join(dir, 'runs.sqlite'); let h = new RunHistory(path)
  const usage = { input_tokens: 12, output_tokens: 4, measured_calls: 1, settled_calls: 2, pending_calls: 0, complete: false }
  try {
    const first = h.start(input); const observed: unknown[] = []; h.subscribe(r => observed.push(r.tokenUsage))
    expect(() => h.finish('other', first.id, 'succeeded', { tokenUsage: usage })).toThrow('Unknown run')
    expect(() => h.finish('owner', first.id, 'succeeded', { tokenUsage: { ...usage, complete: true } })).toThrow('completeness')
    expect(h.inspect('owner', first.id)?.state).toBe('running')
    h.finish('owner', first.id, 'failed', { tokenUsage: usage, error: 'provider failed', output: 'partial evidence' })
    expect(observed).toEqual([usage])
    const second = h.start(input); h.finish('owner', second.id, 'cancelled', { tokenUsage: { ...usage, input_tokens: 30 } })
    h.finish('owner', first.id, 'failed', { tokenUsage: { ...usage, input_tokens: 999 } })
    h.close(); h = new RunHistory(path)
    expect(h.inspect('owner', first.id)?.tokenUsage).toEqual(usage); expect(h.inspect('owner', first.id)?.output).toBe('partial evidence')
    expect(h.inspect('owner', second.id)?.tokenUsage?.input_tokens).toBe(30); expect(h.listWorkspace('/elsewhere')).toEqual([])
  } finally { h.close() }
}, 'xerxes-run-usage-'))

test('legacy run databases migrate without fabricating token usage', () => withTempDir(dir => {
  const path = join(dir, 'runs.sqlite'); const db = new Database(path)
  db.exec(`CREATE TABLE run_history (id TEXT PRIMARY KEY, owner TEXT NOT NULL, workspace TEXT NOT NULL, kind TEXT NOT NULL, source TEXT NOT NULL, title TEXT NOT NULL, state TEXT NOT NULL, started INTEGER NOT NULL, ended INTEGER, output TEXT NOT NULL DEFAULT '', truncated INTEGER NOT NULL DEFAULT 0, error TEXT, revision INTEGER NOT NULL DEFAULT 1, acknowledged INTEGER NOT NULL DEFAULT 1, pid INTEGER NOT NULL); INSERT INTO run_history(id,owner,workspace,kind,source,title,state,started,pid) VALUES('old','owner','/repo','schedule','cron-1','Old attempt','succeeded',1,1);`)
  db.close()
  const h = new RunHistory(path)
  try {
    expect(h.inspect('owner', 'old')?.tokenUsage).toBeNull(); expect(h.inspect('owner', 'old')?.state).toBe('succeeded')
    const usage = { input_tokens: 0, output_tokens: 0, measured_calls: 0, settled_calls: 1, pending_calls: 0, complete: false }
    expect(h.finish('owner', h.start(input).id, 'cancelled', { tokenUsage: usage }).tokenUsage).toEqual(usage)
  } finally { h.close() }
}, 'xerxes-run-migration-'))

test('abrupt owner death retains settled usage and the pending call on recovery', () => withTempDir(async dir => {
  const path = join(dir, 'runs.sqlite')
  const script = `import { RunHistory } from ${JSON.stringify(join(import.meta.dir, '../src/runtime/runHistory.ts'))}; import { ModelCallBudget } from ${JSON.stringify(join(import.meta.dir, '../src/llms/callBudget.ts'))}; const h = new RunHistory(${JSON.stringify(path)}); const r = h.start(${JSON.stringify(input)}); const b = new ModelCallBudget(undefined, u => h.checkpointUsage('owner', r.id, u)); b.charge()({inputTokens: 17, outputTokens: 3}); b.charge(); console.log(r.id); setInterval(() => {}, 1000);`
  const child = Bun.spawn([process.execPath, '-e', script], { stdout: 'pipe', stderr: 'pipe' })
  let h: RunHistory | undefined
  try {
    const reader = child.stdout.getReader(); const first = await reader.read(); reader.releaseLock()
    const id = new TextDecoder().decode(first.value).trim(); expect(id).toMatch(/^[a-f0-9-]{36}$/)
    child.kill(9); await child.exited
    h = new RunHistory(path); const rec = h.inspect('owner', id)
    expect(rec?.state).toBe('interrupted')
    expect(rec?.tokenUsage).toEqual({ input_tokens: 17, output_tokens: 3, measured_calls: 1, settled_calls: 1, pending_calls: 1, complete: false })
    expect(() => h!.checkpointUsage('owner', id, { input_tokens: 0, output_tokens: 0, measured_calls: 0, settled_calls: 0, pending_calls: 0, complete: true })).toThrow('completed')
  } finally { child.kill(9); await child.exited; h?.close() }
}, 'xerxes-usage-crash-'), 10_000)

test.each(['different-command', '', 'original-command'])('recovery checks live PID command identity: %s', observed => withTempDir(dir => {
  const path = join(dir, 'runs.sqlite'); let h = new RunHistory(path, { pid: 12345, isAlive: () => true, commandOf: () => 'original-command' })
  try {
    const run = h.start(input); h.checkpointOutput('owner', run.id, 'partial evidence'); h.close()
    h = new RunHistory(path, { isAlive: () => true, commandOf: pid => pid === 12345 ? observed : 'new-owner' })
    expect(h.inspect('owner', run.id)).toMatchObject({ state: observed === 'different-command' ? 'interrupted' : 'running', output: 'partial evidence' })
    if (observed === 'different-command') expect(h.inspect('owner', run.id)?.error).toContain('identity changed')
  } finally { h.close() }
}, 'xerxes-run-identity-'))

test.each(['start-one', 'start-two', ''])('recovery checks same-command process start identity: %s', observed => withTempDir(dir => {
  const path = join(dir, 'runs.sqlite'); let h = new RunHistory(path, { pid: 12345, isAlive: () => true, commandOf: () => 'same-daemon', startOf: () => 'start-one' })
  try {
    const run = h.start(input); h.checkpointOutput('owner', run.id, 'retained output'); h.close()
    h = new RunHistory(path, { isAlive: () => true, commandOf: () => 'same-daemon', startOf: () => observed })
    expect(h.inspect('owner', run.id)).toMatchObject({ state: observed === 'start-two' ? 'interrupted' : 'running', output: 'retained output' })
    if (observed === 'start-two') { expect(h.inspect('owner', run.id)?.error).toContain('different start time'); expect(h.inspect('owner', run.id)?.unread).toBe(true) }
  } finally { h.close() }
}, 'xerxes-run-birth-'))

test('latest outcome is scoped to owner, kind and source and survives restart without exposing output', () => withTempDir(dir => {
  const path = join(dir, 'runs.sqlite'); let now = 100; let h = new RunHistory(path, { now: () => now })
  try {
    h.finish('owner', h.start(input).id, 'failed', { output: 'private diagnostic output' }); now = 200
    const latest = h.start(input); h.finish('owner', latest.id, 'succeeded'); now = 300
    h.start({ ...input, ownerSessionId: 'other' }); h.start({ ...input, kind: 'terminal' }); h.start({ ...input, sourceId: 'other-source' })
    const expected = { id: latest.id, state: 'succeeded', startedAt: 200, endedAt: 200 } as const
    expect(h.latestOutcome('owner', 'cron-1', 'schedule')).toEqual(expected); expect(h.latestOutcome('unknown', 'cron-1', 'schedule')).toBeNull()
    h.close(); h = new RunHistory(path); expect(h.latestOutcome('owner', 'cron-1', 'schedule')).toEqual(expected)
  } finally { h.close() }
}, 'xerxes-latest-outcome-'))
