// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { utimes } from 'node:fs/promises'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { DAEMON_SESSION_FORMAT, DaemonTranscriptStore, journalContinuation, normalizeDaemonTranscript, repairToolPairs, transcriptHasHistory } from '../src/session/daemonTranscript.js'
import { interruptedToolResult } from '../src/session/resumeRepair.js'
import { createGoal } from '../src/runtime/goalDomain.js'
import { transcriptTurnStartedEvent } from '../src/session/transcriptEventLog.js'
import { encodeZstdTranscript, readZstdSkippableHeader, type ZstdTranscriptHeader } from '../src/session/zstdTranscriptCodec.js'
import { withTempDir } from './support/tempWorkspace.js'

const mkStore = (directory: string, extra: Partial<ConstructorParameters<typeof DaemonTranscriptStore>[0]> = {}) =>
  new DaemonTranscriptStore({ directory, currentProjectDirectory: '/project', ...extra })
const mkTranscript = (sessionId: string, fields: Record<string, unknown>, extra: Record<string, unknown> = {}) => {
  const t = normalizeDaemonTranscript({ session_id: sessionId, turn_count: 1, ...fields }, { requestedSessionKey: sessionId, currentProjectDirectory: '/project', ...extra })
  if (!t) throw new Error('expected transcript to normalize'); return t
}
const readJsonl = async (path: string) => (await Bun.file(path).text()).trim().split('\n').filter(Boolean).map(l => JSON.parse(l) as Record<string, unknown>)
const u = (content: string) => ({ role: 'user', content }), a = (content: string) => ({ role: 'assistant', content })

test('transcriptHasHistory counts only completed exchanges, not dangling prompts', () => {
  expect(transcriptHasHistory({ messages: [], turnCount: 0 })).toBeFalse()
  expect(transcriptHasHistory({ messages: [u('hello')], turnCount: 0 })).toBeFalse()
  expect(transcriptHasHistory({ messages: [u('hello'), a('hi')], turnCount: 0 })).toBeTrue()
  expect(transcriptHasHistory({ messages: [], turnCount: 3 })).toBeTrue()
})

test('daemon transcript normalizer repairs only orphaned contiguous tool calls', () => {
  expect(repairToolPairs([
    { role: 'assistant', content: '', tool_calls: [{ id: 'call-a', name: 'ReadFile' }, { id: 'call-b', function: { name: 'GrepTool' } }] },
    { role: 'tool', tool_call_id: 'call-a', name: 'ReadFile', content: 'ok' }, u('continue'),
  ])).toEqual([
    { role: 'assistant', content: '', tool_calls: [{ id: 'call-a', name: 'ReadFile' }, { id: 'call-b', function: { name: 'GrepTool' } }] },
    { role: 'tool', tool_call_id: 'call-a', name: 'ReadFile', content: 'ok' },
    { role: 'tool', tool_call_id: 'call-b', name: 'GrepTool', content: interruptedToolResult('GrepTool'), is_error: true }, u('continue'),
  ])
})

test('normalizer drops malformed messages instead of rejecting the whole transcript', async () => {
  const normalized = normalizeDaemonTranscript({ session_id: 'a1b2c3d4', turn_count: 2, messages: [u('kept'), 'garbage', null, 42, ['array-is-not-a-message'], a('also kept')] }, { currentProjectDirectory: '/project', requestedSessionKey: 'a1b2c3d4' })
  expect(normalized).toBeDefined(); expect(normalized?.messages).toEqual([u('kept'), a('also kept')])
  await withTempDir(async dir => {
    const sid = 'deadbeefdeadbeef', store = mkStore(dir)
    await Bun.write(store.pathFor(sid), JSON.stringify({ session_id: sid, messages: [u('survives'), 'corrupt-entry', 12345], turn_count: 1, updated_at: '2026-01-01T00:00:00.000Z' }))
    expect((await store.load(sid))?.messages).toEqual([u('survives')])
  })
})

test('store distinguishes a missing transcript from corrupt persisted bytes', () => withTempDir(async dir => {
  const store = mkStore(dir)
  expect(await store.loadResult('deadbeef')).toEqual({ kind: 'missing' })
  await Bun.write(store.pathFor('deadbeef'), '{corrupt bytes')
  expect(await store.loadResult('deadbeef')).toEqual({ kind: 'corrupt' })
}))

test('list sorts malformed updated_at timestamps as the epoch instead of NaN', () => withTempDir(async dir => {
  const store = mkStore(dir)
  for (const [id, ts] of [['aaaa1111', '2026-01-01T00:00:00.000Z'], ['bbbb2222', 'not-a-date'], ['cccc3333', '2026-06-01T00:00:00.000Z']] as const) await store.save(mkTranscript(id, { updated_at: ts, messages: [u('hi')] }))
  expect((await store.list()).map(t => t.sessionId)).toEqual(['cccc3333', 'aaaa1111', 'bbbb2222'])
}))

test('header reads answer a listing without parsing the message history', () => withTempDir(async dir => {
  const store = mkStore(dir), sid = 'aaaabbbbcccc'
  await store.save(mkTranscript(sid, { key: 'tui:slot', updated_at: '2026-02-02T00:00:00.000Z', messages: [u('measure me')], turn_count: 3, metadata: { title: 'header title', project_root: '/project' } }))
  const raw = await Bun.file(store.pathFor(sid)).text()
  for (const key of ['"turn_count"', '"message_count"', '"metadata"']) expect(raw.indexOf(key)).toBeLessThan(raw.indexOf('\n  "messages"'))
  const res = await store.readHeader(sid)
  expect(res.kind).toBe('header'); if (res.kind !== 'header') throw new Error('expected a header')
  expect(res.header).toMatchObject({ agentId: 'default', key: sid, messageCount: 1, sessionId: sid, turnCount: 3, updatedAt: '2026-02-02T00:00:00.000Z' })
  expect(res.header.metadata.title).toBe('header title')
  const brokenId = 'ddddeeeeffff', legacyId = 'a1a1b2b2c3c3', garbageId = 'b0b0b0b0b0b0'
  await Bun.write(store.pathFor(brokenId), '{\n  "session_id": "ddddeeeeffff",\n  "updated_at": "2026-03-03T00:00:00.000Z",\n  "turn_count": 1,\n  "message_count": 2,\n  "metadata": {"title": "head only"},\n  "messages": [ this is not json')
  expect((await store.readHeader(brokenId)).kind).toBe('header'); expect(await store.load(brokenId)).toBeUndefined()
  await Bun.write(store.pathFor(legacyId), JSON.stringify({ session_id: legacyId, messages: [u('legacy layout')], turn_count: 1, metadata: { title: 'legacy' } }, null, 2))
  expect((await store.readHeader(legacyId)).kind).toBe('truncated')
  await Bun.write(store.pathFor(garbageId), 'not a transcript at all')
  expect((await store.readHeader(garbageId)).kind).toBe('unreadable')
  const entries = await store.listEntries()
  expect(entries.map(e => e.sessionId).sort()).toEqual([sid, brokenId, legacyId, garbageId].sort())
  expect(entries.every(e => e.sizeBytes > 0)).toBeTrue()
}))

test('a journal append racing a save remains recoverable', () => withTempDir(async dir => {
  const sid = 'facefeedfacefeed', store = mkStore(dir), t = mkTranscript(sid, { messages: [u('saved turn')] })
  await store.save(t)
  await Promise.all([store.appendMessage(sid, a('raced answer'), 1), store.save(t)])
  expect((await store.load(sid))?.messages).toEqual([u('saved turn'), a('raced answer')])
}))

test('journal appends allocate stable IDs and monotonic per-session sequences', () => withTempDir(async dir => {
  const sid = 'abcddcbaabcddcba', store = mkStore(dir)
  await Promise.all([store.appendMessage(sid, u('first'), 0), store.appendMessage(sid, a('second'), 1)])
  const rows = await readJsonl(store.journalPathFor(sid))
  expect(rows.map(r => r.sequence)).toEqual([1, 2])
  expect(rows.every(r => typeof r.event_id === 'string' && r.event_id.length > 0)).toBeTrue()
  expect(new Set(rows.map(r => r.event_id)).size).toBe(2)
}))

test('generic lifecycle appends receive the store identity and reject forged identities', () => withTempDir(async dir => {
  const sid = 'deadbeefcafefeed', store = mkStore(dir)
  expect(await store.appendEvent(sid, id => transcriptTurnStartedEvent(sid, 'turn-1', { mode: 'code' }, id))).toMatchObject({ type: 'turn_started', sequence: 1 })
  await expect(store.appendEvent(sid, id => transcriptTurnStartedEvent(sid, 'turn-2', {}, { ...id, eventId: 'forged' }))).rejects.toThrow('event factory must preserve its allocated session identity')
}))

test('event sequences remain monotonic across store restarts', () => withTempDir(async dir => {
  const sid = '1234432112344321'
  await mkStore(dir).appendMessage(sid, u('first'), 0); await mkStore(dir).appendMessage(sid, a('second'), 1)
  expect((await readJsonl(`${join(dir, sid)}.jsonl`)).map(r => r.sequence)).toEqual([1, 2])
}))

test('a rewrite covers prior event rows so removed messages cannot resurrect', () => withTempDir(async dir => {
  const sid = 'aa11bb22cc33dd44', store = mkStore(dir), msgs = [u('keep'), a('kept answer'), u('undo me'), a('remove me')]
  for (const [i, m] of msgs.entries()) await store.appendMessage(sid, m, i)
  await store.save(mkTranscript(sid, { messages: msgs, turn_count: 2 }), { mode: 'rewrite', expectedGeneration: 0 })
  const loaded = (await store.load(sid))!
  await store.save({ ...loaded, messages: loaded.messages.slice(0, 2), turnCount: 1 }, { mode: 'rewrite', expectedGeneration: loaded.generation ?? 0 })
  expect((await mkStore(dir).load(sid))?.messages).toEqual(msgs.slice(0, 2))
}))

test('event watermark uses UTF-8 bytes and leaves a later multibyte event recoverable', () => withTempDir(async dir => {
  const sid = 'ee11ff22aa33bb44', store = mkStore(dir), base = u('héllo 👋')
  await store.appendMessage(sid, base, 0)
  await store.save(mkTranscript(sid, { messages: [base] }), { mode: 'rewrite', expectedGeneration: 0 })
  await store.appendMessage(sid, a('later ✓'), 1)
  expect((await store.load(sid))?.messages).toEqual([base, a('later ✓')])
}))

test('an authorized undo rewrite survives a store restart without resurrecting removed messages', () => withTempDir(async dir => {
  const sid = '0ddba1100ddba110', first = mkStore(dir), orig = mkTranscript(sid, { turn_count: 2, messages: [u('keep'), a('kept answer'), u('undo me'), a('remove me')] })
  let initial = 0
  await first.save(orig, { mode: 'rewrite', expectedGeneration: 0, onSavedGeneration: v => { initial = v } })
  const resumed = (await mkStore(dir).load(sid))!
  await first.save({ ...resumed, messages: resumed.messages.slice(0, 2), turnCount: 1 }, { mode: 'rewrite', expectedGeneration: initial })
  expect((await mkStore(dir).load(sid))?.messages).toEqual(orig.messages.slice(0, 2))
}))

test('an authorized compaction rewrite survives a store restart without merging old history', () => withTempDir(async dir => {
  const sid = 'c04fac7c04fac7', store = mkStore(dir), orig = mkTranscript(sid, { turn_count: 2, messages: [u('old request'), a('old answer'), u('latest request')] })
  let initial = 0
  await store.save(orig, { mode: 'rewrite', expectedGeneration: 0, onSavedGeneration: v => { initial = v } })
  const compacted = [{ role: 'system', content: 'summary of old history' }, orig.messages[2]!]
  await store.save({ ...orig, messages: compacted }, { mode: 'rewrite', expectedGeneration: initial })
  expect((await mkStore(dir).load(sid))?.messages).toEqual(compacted)
}))

test('transcript locks recover stale empty and PID-reused owners but preserve active owners with bounded waits', () => withTempDir(async dir => {
  const sid = '10cc10cc10cc10cc', store = mkStore(dir, { lockStaleMs: 100, lockWaitMs: 35 }), t = mkTranscript(sid, { messages: [u('locked write')] })
  const lockPath = `${store.pathFor(sid)}.lock`, staleTime = new Date(Date.now() - 60_000)
  await Bun.write(lockPath, ''); await utimes(lockPath, staleTime, staleTime); await store.save(t)
  expect(await Bun.file(lockPath).exists()).toBeFalse()
  await Bun.write(lockPath, JSON.stringify({ pid: process.pid, token: 'dead-owner-token', createdAt: Date.now() - 60_000 }))
  await utimes(lockPath, staleTime, staleTime); await store.save(t)
  expect(await Bun.file(lockPath).exists()).toBeFalse()
  const active = JSON.stringify({ pid: process.pid, token: 'active-owner-token', createdAt: Date.now() })
  await Bun.write(lockPath, active); const started = performance.now()
  await expect(store.save(t)).rejects.toThrow('Timed out waiting for transcript lock')
  expect(performance.now() - started).toBeLessThan(500); expect(await Bun.file(lockPath).text()).toBe(active)
}))

test('two processes merge distinct transcript messages instead of overwriting either write', () => withTempDir(async dir => {
  const sid = 'cabba9e0cabba9e0', sourceUrl = pathToFileURL(join(import.meta.dir, '../src/session/daemonTranscript.ts')).href, workerPath = join(dir, 'writer.ts')
  await Bun.write(workerPath, `const [src, dir, sid, label] = process.argv.slice(2); const { DaemonTranscriptStore, normalizeDaemonTranscript } = await import(src!); const store = new DaemonTranscriptStore({ directory: dir, currentProjectDirectory: '/project' }); const t = normalizeDaemonTranscript({ session_id: sid, messages: [{ role: 'user', content: 'shared' }, { role: 'assistant', content: label }], turn_count: 1 }, { requestedSessionKey: sid, currentProjectDirectory: '/project' })!; await Bun.write(dir + '/ready-' + label, ''); while (!(await Bun.file(dir + '/go').exists())) await Bun.sleep(1); await store.save(t, { mode: 'append', expectedGeneration: 0, expectedMessageCount: 1 })`)
  const workers = ['first', 'second'].map(l => Bun.spawn([process.execPath, workerPath, sourceUrl, dir, sid, l], { stdout: 'pipe', stderr: 'pipe' }))
  while (!(await Bun.file(join(dir, 'ready-first')).exists()) || !(await Bun.file(join(dir, 'ready-second')).exists())) await Bun.sleep(1)
  await Bun.write(join(dir, 'go'), '')
  expect(await Promise.all(workers.map(w => w.exited))).toEqual([0, 0])
  const contents = (await mkStore(dir).load(sid))?.messages.map(m => m.content)
  expect(contents?.[0]).toBe('shared'); expect(contents?.slice(1).sort()).toEqual(['first', 'second'])
}))

test('stale append writers preserve distinct suffixes while divergent and stale rewrite conflicts fail', () => withTempDir(async dir => {
  const sid = 'd1a7e6e0d1a7e6e0', store = mkStore(dir), base = mkTranscript(sid, { messages: [u('shared')] })
  let gen = 0
  await store.save(base, { mode: 'rewrite', expectedGeneration: 0, onSavedGeneration: v => { gen = v } })
  await store.save({ ...base, messages: [...base.messages, a('first')] }, { mode: 'append', expectedGeneration: gen, expectedMessageCount: 1 })
  await store.save({ ...base, messages: [...base.messages, a('second')] }, { mode: 'append', expectedGeneration: gen, expectedMessageCount: 1 })
  expect((await store.load(sid))?.messages.map(m => m.content)).toEqual(['shared', 'first', 'second'])
  await expect(store.save({ ...base, messages: [u('different'), a('bad')] }, { mode: 'append', expectedGeneration: gen, expectedMessageCount: 1 })).rejects.toThrow('divergent append conflicts')
  await expect(store.save({ ...base, messages: [{ role: 'system', content: 'stale summary' }] }, { mode: 'rewrite', expectedGeneration: gen })).rejects.toThrow('stale rewrite conflicts')
}))

test('journal entries covered by a repaired snapshot are not re-spliced as duplicates', () => withTempDir(async dir => {
  const sid = 'f00df00df00df00d', store = mkStore(dir)
  await Bun.write(store.pathFor(sid), JSON.stringify({ generation: 3, session_id: sid, turn_count: 1, messages: [u('saved turn'), { role: 'tool', tool_call_id: 'ghost-call', content: 'orphan reply' }] }))
  await store.appendMessage(sid, a('live answer'), 2)
  const recovered = await store.load(sid)
  expect(recovered?.messages).toEqual([u('saved turn'), a('live answer')])
  await store.save(recovered!); expect(await Bun.file(store.journalPathFor(sid)).exists()).toBeTrue()
  const log = await Bun.file(store.journalPathFor(sid)).text()
  expect(log).toContain('"type":"message_appended"')
  expect((JSON.parse(await Bun.file(store.pathFor(sid)).text()) as Record<string, unknown>).event_log_offset).toBe(new TextEncoder().encode(log).byteLength)
  expect((await store.load(sid))?.messages).toEqual([u('saved turn'), a('live answer')])
}))

test('failed rewrite serialization preserves crash-journal recovery', () => withTempDir(async dir => {
  const sid = 'abcdef1234567890', store = mkStore(dir)
  await Bun.write(store.pathFor(sid), JSON.stringify({ generation: 0, messages: [u('saved prompt')], session_id: sid, turn_count: 1 }))
  await store.appendMessage(sid, a('journalled answer'), 1)
  const recovered = (await store.load(sid))!, journal = await Bun.file(store.journalPathFor(sid)).text()
  await expect(store.save({ ...recovered, extra: { ...recovered.extra, invalid: 1n } }, { mode: 'rewrite', expectedGeneration: recovered.generation! })).rejects.toThrow()
  expect(await Bun.file(store.journalPathFor(sid)).text()).toBe(journal)
  expect((await store.load(sid))?.messages).toEqual(recovered.messages)
  await store.save(recovered, { mode: 'rewrite', expectedGeneration: recovered.generation! })
  expect((await store.load(sid))?.messages).toEqual(recovered.messages)
}))

test('new-era journal entries survive a shrink save and a stale follow-up save', () => withTempDir(async dir => {
  const sid = 'e12a34e12a34e12a', store = mkStore(dir)
  await Bun.write(store.pathFor(sid), JSON.stringify({ generation: 7, session_id: sid, turn_count: 1, messages: [u('turn zero'), { role: 'tool', tool_call_id: 'ghost-call', content: 'orphan reply' }] }))
  await store.appendMessage(sid, a('live answer'), 2)
  const recovered = await store.load(sid)
  expect(recovered).toMatchObject({ messages: [{ content: 'turn zero' }, { content: 'live answer' }] }); expect(recovered?.rawMessageCount).toBe(3)
  await store.save(recovered!); await store.appendMessage(sid, u('new-era message'), 2)
  const raw = JSON.parse(await Bun.file(store.pathFor(sid)).text()) as Record<string, unknown>
  raw.generation = typeof raw.generation === 'number' ? raw.generation + 1 : 1
  await Bun.write(store.pathFor(sid), JSON.stringify(raw))
  await store.save({ ...recovered!, generation: recovered!.generation ?? 0 }, { mode: 'append', expectedGeneration: recovered!.generation ?? 0, expectedMessageCount: recovered!.messages.length })
  expect((await store.load(sid))?.messages).toEqual([u('turn zero'), a('live answer'), u('new-era message')])
}))

test('marker-stripped resume appends do not fabricate divergent conflicts', () => withTempDir(async dir => {
  const sid = 'c1a5c1a5c1a5c1a5', store = mkStore(dir)
  await Bun.write(store.pathFor(sid), JSON.stringify({ generation: 4, session_id: sid, turn_count: 1, messages: [u('read it'), a('ASSISTANT_TOOL_CALLS: [{"id":"call-1","name":"ReadFile","input":{"path":"a.ts"}}]')] }))
  const resumed = (await store.load(sid))!
  expect(JSON.stringify(resumed.messages[1])).not.toContain('ASSISTANT_TOOL_CALLS')
  const raw = JSON.parse(await Bun.file(store.pathFor(sid)).text()) as Record<string, unknown>
  raw.generation = typeof raw.generation === 'number' ? raw.generation + 1 : 1
  await Bun.write(store.pathFor(sid), JSON.stringify(raw))
  await store.save({ ...resumed, messages: [...resumed.messages, u('follow-up question')] }, { mode: 'append', expectedGeneration: resumed.generation ?? 0, expectedMessageCount: resumed.messages.length })
  const merged = await store.load(sid); expect(merged?.messages).toHaveLength(3); expect(merged?.messages.at(-1)?.content).toBe('follow-up question')
}))

test('remove waits behind a journal append and cannot leave an orphaned sidecar', () => withTempDir(async dir => {
  const sid = 'deadc0dedeadc0de', first = mkStore(dir), second = mkStore(dir)
  await first.save(mkTranscript(sid, { messages: [u('saved turn')] }))
  await Promise.all([first.appendMessage(sid, a('raced answer'), 1), second.remove(sid)])
  expect(await Bun.file(first.pathFor(sid)).exists()).toBeFalse(); expect(await Bun.file(first.journalPathFor(sid)).exists()).toBeFalse()
}))

test('journalled messages survive a crash between the append and the next save', () => withTempDir(async dir => {
  const store = mkStore(dir), sid = 'c0ffee00c0ffee00'
  await store.save(mkTranscript(sid, { messages: [u('saved turn')], updated_at: '2026-04-04T00:00:00.000Z' }))
  await store.appendMessage(sid, u('saved turn'), 0); await store.appendMessage(sid, a('unsaved answer'), 1); await store.appendMessage(sid, u('unsaved follow-up'), 2)
  await Bun.write(store.journalPathFor(sid), `${await Bun.file(store.journalPathFor(sid)).text()}{"index":3,"message":{"role":"as`)
  const recovered = (await store.load(sid))!
  expect(recovered.messages).toEqual([u('saved turn'), a('unsaved answer'), u('unsaved follow-up')])
  await store.save(recovered); expect(await Bun.file(store.journalPathFor(sid)).exists()).toBeTrue()
  expect(typeof (JSON.parse(await Bun.file(store.pathFor(sid)).text()) as Record<string, unknown>).event_log_offset).toBe('number')
  expect((await store.load(sid))?.messages).toHaveLength(3)
  await store.appendMessage(sid, a('after a gap'), 7); expect((await store.load(sid))?.messages).toHaveLength(3)
  await store.remove(sid); expect(await Bun.file(store.journalPathFor(sid)).exists()).toBeFalse()
}))

test.skipIf(process.platform === 'win32')('store writes Python-readable v2 supersets and resumes only explicit IDs', () => withTempDir(async dir => {
  const sid = 'a1b2c3d4e5f6a7b8', opts = { currentProjectDirectory: '/projects/current', workspaceRoot: '/users/.xerxes/agents' }, store = mkStore(dir, opts)
  const norm = mkTranscript(sid, { key: 'old-slot-key', cwd: '/users/.xerxes/agents/default', messages: [u('hello')], mode: 'code', extra_future_field: { preserve: true } }, opts)
  expect(norm.totalApiCalls).toBeUndefined(); expect(norm.apiCallsComplete).toBeUndefined()
  await store.save(norm)
  expect(await store.load(sid)).toMatchObject({ format: 'bun-v2', key: sid, cwd: '/projects/current', extra: { extra_future_field: { preserve: true } } })
  expect(await store.load('tui:default')).toBeUndefined()
  const raw = JSON.parse(await Bun.file(store.pathFor(sid)).text()) as Record<string, unknown>
  expect(raw.format).toBe(DAEMON_SESSION_FORMAT); expect(raw.extra_future_field).toEqual({ preserve: true })
  expect(raw.total_api_calls).toBeUndefined(); expect(raw.api_calls_complete).toBeUndefined()
  expect(await store.remove(sid)).toBe(true); expect(await Bun.file(store.pathFor(sid)).exists()).toBe(false); expect(await store.remove(sid)).toBe(false)
}))

test('journal appends stay constant-time as the log grows', () => withTempDir(async dir => {
  const sid = 'abcdefabcdefabcd', store = mkStore(dir)
  const time = async (n: number) => { const start = Bun.nanoseconds(); for (let i = 0; i < n; i++) await store.appendMessage(sid, u(`m${i}`.padEnd(400, 'x')), i); return Bun.nanoseconds() - start }
  const first = await time(150), later = await time(150), rows = await readJsonl(store.journalPathFor(sid))
  expect(rows).toHaveLength(300); expect(rows.map(r => r.sequence)).toEqual([...Array(300).keys()].map(i => i + 1)); expect(later).toBeLessThan(first * 4)
}))

test('a compacted snapshot never absorbs journal entries from an older compaction generation', () => withTempDir(async dir => {
  const sid = 'c0ffeec0ffeec0ff', store = mkStore(dir)
  for (const [i, content] of ['old ask', 'old answer', 'old continue', 'old reply', 'old fix it', 'old result'].entries()) await store.appendMessage(sid, { role: i % 2 ? 'assistant' : 'user', content }, i)
  const compacted = [u('summary of the old turns'), a('old result'), u('latest ask'), a('latest answer')]
  await store.appendMessage(sid, compacted[2]!, 2); await store.appendMessage(sid, compacted[3]!, 3)
  await Bun.write(store.pathFor(sid), JSON.stringify({ generation: 9, event_log_offset: 0, messages: compacted, session_id: sid, turn_count: 2 }))
  expect((await store.load(sid))?.messages.map(m => m.content)).toEqual(compacted.map(m => m.content))
  await store.appendMessage(sid, u('unsaved follow-up'), 4); await store.appendMessage(sid, a('unsaved reply'), 5)
  expect((await store.load(sid))?.messages.map(m => m.content)).toEqual([...compacted.map(m => m.content), 'unsaved follow-up', 'unsaved reply'])
}))

test('journal continuation needs a run at the snapshot end or a matching anchor', () => {
  const snap = [u('a'), u('b')]
  expect(journalContinuation([{ index: 2, message: u('c') }], snap)).toBe(0)
  expect(journalContinuation([{ index: 1, message: u('b') }, { index: 2, message: u('stale') }, { index: 1, message: u('b') }, { index: 2, message: u('c') }], snap)).toBe(3)
  expect(journalContinuation([{ index: 1, message: u('other') }, { index: 2, message: u('stale') }], snap)).toBe(-1)
  expect(journalContinuation([{ index: 0, message: { role: 'tool', tool_call_id: 'call_1', content: 'pruned' } }, { index: 1, message: u('next') }], [{ role: 'tool', tool_call_id: 'call_1', content: 'full output' }])).toBe(1)
})

test('a crash journal recovers the running turn although the snapshot decorates the messages it anchors on', () => withTempDir(async dir => {
  const sid = 'abcdef0123456789', store = mkStore(dir)
  await store.appendMessage(sid, u('provider prompt'), 0); await store.appendMessage(sid, a('first answer'), 1)
  await Bun.write(store.pathFor(sid), JSON.stringify({
    session_id: sid, generation: 1, event_log_offset: 0, turn_count: 1,
    messages: [{ role: 'user', content: 'provider prompt', text: 'typed prompt', origin: { kind: 'goal' } }, { role: 'assistant', content: 'first answer', turn_outcome: { version: 1, reason: 'completed', turn_id: 'abcdef12' } }],
  }))
  await store.appendMessage(sid, { role: 'user', content: 'second prompt', displayText: 'typed second' }, 2)
  await store.appendMessage(sid, { role: 'assistant', content: '', tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'Read', arguments: '{}' } }] }, 3)
  await store.appendMessage(sid, { role: 'tool', tool_call_id: 'call_1', content: 'file body' }, 4)
  const recovered = await store.load(sid)
  expect(recovered?.messages.map(m => m.role)).toEqual(['user', 'assistant', 'user', 'assistant', 'tool'])
  expect(recovered?.messages[2]).toEqual({ role: 'user', content: 'second prompt', text: 'typed second' })
}))

test('a save that covers every journalled message advances the watermark so the next turn replays from it', () => withTempDir(async dir => {
  const sid = 'abcdef0123456780', store = mkStore(dir)
  await store.appendMessage(sid, u('ask'), 0); await store.appendMessage(sid, a('answer'), 1)
  await store.save(mkTranscript(sid, { messages: [u('ask'), a('answer'), u('[steer from user saved for next turn]\nlater')] }), { mode: 'append', expectedGeneration: 0, expectedMessageCount: 0, coversEventLog: true })
  await store.appendMessage(sid, u('next ask'), 3); await store.appendMessage(sid, a('next answer'), 4)
  expect((await store.load(sid))?.messages.map(m => m.content)).toEqual(['ask', 'answer', '[steer from user saved for next turn]\nlater', 'next ask', 'next answer'])
}))

test("a save made while a turn is in flight never covers that turn's journal, even as a rewrite", () => withTempDir(async dir => {
  const sid = 'abcdef0123456781', store = mkStore(dir), t = mkTranscript(sid, { messages: [u('ask'), a('answer')] })
  await store.save(t); await store.appendMessage(sid, u('running ask'), 2); await store.appendMessage(sid, a('running work'), 3)
  await store.save(t, { mode: 'rewrite', expectedGeneration: 1, expectedMessageCount: 2, coversEventLog: false })
  expect((await store.load(sid))?.messages.map(m => m.content)).toEqual(['ask', 'answer', 'running ask', 'running work'])
}))

test('a first turn that never reached a snapshot reopens from its orphaned journal', () => withTempDir(async dir => {
  const sid = 'abcdef0123456782', store = mkStore(dir)
  await store.appendMessage(sid, { role: 'user', content: 'first prompt', displayText: 'typed first' }, 0); await store.appendMessage(sid, a('first answer'), 1)
  expect(await Bun.file(store.pathFor(sid)).exists()).toBeFalse()
  const res = await store.loadResult(sid)
  expect(res.kind).toBe('loaded'); if (res.kind !== 'loaded') throw new Error('expected the orphaned journal to load')
  expect(res.transcript.sessionId).toBe(sid); expect(res.transcript.messages).toEqual([{ role: 'user', content: 'first prompt', text: 'typed first' }, a('first answer')])
  expect((await store.listEntries()).map(e => e.sessionId)).toEqual([sid]); expect((await store.readHeader(sid)).kind).toBe('truncated')
  expect((await store.list()).map(t => t.sessionId)).toEqual([sid]); await store.save(res.transcript); expect((await store.load(sid))?.messages).toHaveLength(2)
  const phantomId = 'abcdef0123456783'; await store.appendMessage(phantomId, u('never answered'), 0)
  expect((await store.list()).map(t => t.sessionId)).toEqual([sid]); expect(await store.remove(phantomId)).toBeTrue()
  expect((await store.loadResult(phantomId)).kind).toBe('missing')
}))

test('an oversized zstd header still lists the session, and goal history never enters the header', () => withTempDir(async dir => {
  const store = mkStore(dir, { compressSnapshots: true }), sid = 'aa11bb22cc33'
  const metadata: Record<string, unknown> = { title: 'goal session' }
  createGoal(metadata, sid, { objective: 'keep the header small' }, 1_000)
  expect(Array.isArray(metadata.goal_changes)).toBeTrue()
  await store.save(mkTranscript(sid, { messages: [u('hi'), a('hello')], metadata }))
  const written = await readZstdSkippableHeader(store.zstdPathFor(sid))
  expect(written?.metadata.title).toBe('goal session'); expect(Object.hasOwn(written?.metadata ?? {}, 'goal_changes')).toBeFalse()

  // A header past the 256 KiB read cap once hid an intact session as unreadable.
  const bigId = 'dd44ee55ff66'
  const header: ZstdTranscriptHeader = {
    v: 3, session_id: bigId, key: bigId, agent_id: 'default', cwd: '/project', workspace: '/project', updated_at: '2026-12-17T00:00:00.000Z',
    generation: 1, event_log_offset: 0, turn_count: 1, message_count: 2, metadata: { title: 'big header', padding: 'x'.repeat(300 * 1024) },
  }
  await Bun.write(store.zstdPathFor(bigId), encodeZstdTranscript({ session_id: bigId, key: bigId, cwd: '/project', turn_count: 1, metadata: { title: 'big header' }, messages: [u('still here'), a('yes')] }, header))
  expect(await readZstdSkippableHeader(store.zstdPathFor(bigId))).toBeUndefined()
  expect((await store.readHeader(bigId)).kind).toBe('truncated')
  const listed = await store.loadForListing(bigId)
  expect(listed?.metadata.title).toBe('big header'); expect(listed?.messages).toHaveLength(2)
}))
