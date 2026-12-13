// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, symlink } from 'node:fs/promises'
import { join } from 'node:path'

import { InMemoryDaemonRuntime, type TurnRunner } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { DaemonTranscriptStore, normalizeDaemonTranscript } from '../src/session/daemonTranscript.js'
import { InMemoryDaemonClient, withInMemoryDaemon } from './support/daemonHarness.js'
import { deferred, withTempDir } from './support/tempWorkspace.js'

const runtimeFor = (dir: string, model?: string) => new InMemoryDaemonRuntime(undefined, {
  currentProjectDirectory: dir, ...(model === undefined ? {} : { model }), sessionDirectory: join(dir, 'sessions'),
})
const submitTurnAndWait = async (client: InMemoryDaemonClient, text: string) => {
  client.frames.length = 0
  await client.call('turn.submit', { text })
  await client.nextEvent('turn_end')
  await Bun.sleep(0)
}
const listSavedIds = async (client: InMemoryDaemonClient): Promise<readonly string[]> => {
  const res = await client.call('session.list', {})
  const sessions = Array.isArray(res.sessions) ? res.sessions : []
  return sessions.map(s => String((s as Record<string, unknown>).session_id ?? ''))
}

test('transcript store never deletes persisted history as a side effect of an empty save', () => withTempDir(async dir => {
  const sid = 'abc123def456'
  const store = new DaemonTranscriptStore({ directory: dir, currentProjectDirectory: dir })
  const t = normalizeDaemonTranscript({ session_id: sid, messages: [{ role: 'user', content: 'keep me' }, { role: 'assistant', content: 'kept too' }], turn_count: 1 }, { currentProjectDirectory: dir, requestedSessionKey: sid })!
  await store.save(t)
  await store.save({ ...t, messages: [], turnCount: 0 })
  expect(await Bun.file(store.pathFor(sid)).exists()).toBe(true)
  const loaded = await store.load(sid)
  expect(loaded?.messages).toHaveLength(2)
  expect(loaded?.turnCount).toBe(1)
  expect((await store.list()).map(e => e.sessionId)).toEqual([sid])
  expect(await store.remove(sid)).toBe(true)
  expect(await Bun.file(store.pathFor(sid)).exists()).toBe(false)
}))

test('session history survives a full daemon restart through resume', () => withTempDir(async dir => {
  const first = runtimeFor(dir)
  const s = await first.openSession('tui:slot')
  await first.submitTurn('tui:slot', 'persist across restart', () => {})
  await first.flushSessions()
  const resumed = await runtimeFor(dir).openSession(s.id, undefined, { resume: true })
  expect(resumed.id).toBe(s.id)
  expect(resumed.messages.map(m => m.role)).toEqual(['user', 'assistant'])
  expect(resumed.turnCount).toBe(1)
}))

test('flushing a fresh empty session bound to a persisted id does not erase its history', () => withTempDir(async dir => {
  const first = runtimeFor(dir)
  const s = await first.openSession('tui:origin')
  await first.submitTurn('tui:origin', 'original history', () => {})
  await first.flushSessions()
  const second = runtimeFor(dir)
  const impostor = await second.openSession(s.id, undefined, { resume: false })
  expect(impostor.messages).toHaveLength(0)
  expect(impostor.turnCount).toBe(0)
  await second.flushSessions()
  const survived = await runtimeFor(dir).openSession(s.id, undefined, { resume: true })
  expect(survived.messages.map(m => m.role)).toEqual(['user', 'assistant'])
  expect(survived.turnCount).toBe(1)
}))

test('resume folds a live duplicate registered under a stale key instead of racing saves', () => withTempDir(async dir => {
  const rt = runtimeFor(dir)
  const orig = await rt.openSession('tui:slot')
  await rt.submitTurn('tui:slot', 'first turn', () => {})
  orig.messages.push({ role: 'user', content: 'unsaved edit' })
  const adopted = await rt.openSession(orig.id, undefined, { resume: true })
  expect(adopted.id).toBe(orig.id)
  expect(rt.listSessions().filter(s => s.id === orig.id)).toHaveLength(1)
  expect(adopted.messages.some(m => m.content === 'unsaved edit')).toBe(true)
  await rt.flushSessions()
  const resumed = await runtimeFor(dir).openSession(orig.id, undefined, { resume: true })
  expect(resumed.messages.some(m => m.content === 'unsaved edit')).toBe(true)
  expect(resumed.turnCount).toBe(1)
}))

test('resume rejects adopting a session that is running a turn under another connection', () => withTempDir(async dir => {
  const runner: TurnRunner = {
    managesSessionState: true,
    async *run(_s, _t, sig) { await new Promise<void>(r => { if (sig.aborted) r(); else sig.addEventListener('abort', () => r(), { once: true }) }) },
  }
  const rt = new InMemoryDaemonRuntime(runner, { currentProjectDirectory: dir, sessionDirectory: join(dir, 'sessions') })
  const s = await rt.openSession('tui:blocked')
  const pending = rt.submitTurn('tui:blocked', 'long work', () => {})
  await Bun.sleep(10)
  expect(s.activeTurnId).not.toBe('')
  await expect(rt.openSession(s.id, undefined, { resume: true })).rejects.toThrow(/still running a turn/)
  expect(rt.cancelTurn('tui:blocked')).toBe(true)
  await pending
}))

test('daemon undo of the last remaining turn removes the transcript explicitly but keeps the session usable', () => withInMemoryDaemon(async ({ client, dir }) => {
  const init = await client.init('tui:undo-all', { project_dir: dir })
  const sid = String(init.session_id ?? '')
  expect(sid).not.toBe('')
  await submitTurnAndWait(client, 'only turn')
  expect(await listSavedIds(client)).toContain(sid)
  expect(await client.call('session.undo', {})).toMatchObject({ ok: true, dropped: 2 })
  expect(await listSavedIds(client)).not.toContain(sid)
  await submitTurnAndWait(client, 'fresh start')
  expect(await listSavedIds(client)).toContain(sid)
}, { runtimeOptions: { model: 'history-test-model' } }))

test('daemon partial undo keeps the persisted transcript and its remaining history', () => withInMemoryDaemon(async ({ client, dir }) => {
  const sid = String((await client.init('tui:partial', { project_dir: dir })).session_id ?? '')
  await submitTurnAndWait(client, 'first turn')
  await submitTurnAndWait(client, 'second turn')
  expect(await client.call('session.undo', {})).toMatchObject({ ok: true, dropped: 2 })
  const listed = await client.call('session.list', {})
  const sessions = Array.isArray(listed.sessions) ? listed.sessions : []
  const row = sessions.find(s => String((s as Record<string, unknown>).session_id ?? '') === sid) as Record<string, unknown> | undefined
  expect(row).toBeDefined()
  expect(row?.turn_count).toBe(1)
  expect(row?.message_count).toBe(2)
}, { runtimeOptions: { model: 'history-test-model' } }))

test('GUI history pages restore archived turns after a daemon restart without expanding model context', () => withTempDir(async dir => {
  const first = runtimeFor(dir)
  const s = await first.openSession('original')
  const original = Array.from({ length: 240 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: `History ${i}` }))
  s.messages = [{ role: 'user', content: 'summary', xerxes_compaction_summary: true }, ...original.slice(-20)]
  await first.flushSessions()
  await Bun.write(join(dir, 'sessions', `${s.id}.precompact.jsonl`), JSON.stringify({ messages: original }) + '\n')
  await first.shutdown()
  for (let attempt = 0; attempt < 2; attempt++) {
    const rt = runtimeFor(dir)
    const server = new DaemonServer({ runtime: rt, socketPath: join(dir, 'rpc.sock'), sessionArchiveDirectory: join(dir, 'sessions'), cronLeasePath: join(dir, 'cron.lease') })
    const client = new InMemoryDaemonClient(server)
    try {
      const init = await client.call('initialize', { resume_session_id: s.id, project_dir: dir, history_limit: 100 })
      const history = (init.session as Record<string, unknown>).history as { actions: Array<{ messages: Array<{ content: string }> }>; before: string; total_actions: number }
      expect(history.total_actions).toBe(240)
      expect(history.actions[0]?.messages[0]?.content).toBe('History 140')
      const page = (await client.call('session.history', { before: history.before, history_limit: 100 })).history as typeof history
      expect(page.actions[0]?.messages[0]?.content).toBe('History 40')
      expect(rt.listSessions().find(r => r.id === s.id)?.messages).toHaveLength(21)
      expect((await Bun.file(join(dir, 'sessions', `${s.id}.json`)).json()).messages).toHaveLength(21)
    } finally { client.close(); await server.stop(); await rt.shutdown() }
  }
}))

test('an unloadable conversation archive still lets the session open and the active list load', () => withTempDir(async dir => {
  const rt = runtimeFor(dir, 'history-test-model')
  const server = new DaemonServer({ autoTitle: false, runtime: rt, socketPath: join(dir, 'rpc.sock'), sessionArchiveDirectory: join(dir, 'sessions'), cronLeasePath: join(dir, 'cron.lease') })
  const client = new InMemoryDaemonClient(server)
  const errors: string[] = []
  const origErr = console.error
  console.error = (...v: unknown[]) => { errors.push(v.map(String).join(' ')) }
  try {
    const sid = String((await client.init('tui:bad-archive', { project_dir: dir })).session_id ?? '')
    const s = rt.listSessions().find(r => r.id === sid)!
    s.messages = [{ role: 'user', content: 'kept question' }, { role: 'assistant', content: 'kept answer' }]
    s.turnCount = 1
    await mkdir(join(dir, 'sessions'), { recursive: true })
    await symlink(join(dir, 'elsewhere.jsonl'), join(dir, 'sessions', `${sid}.precompact.jsonl`))
    const history = (await client.call('session.history', { history_limit: 100 })).history as { actions: Array<{ messages: Array<{ content: string }> }> }
    expect(history.actions.flatMap(a => a.messages.map(m => m.content))).toEqual(['kept question', 'kept answer'])
    expect((await client.call('session.active_list', {})).ok).toBe(true)
    expect(errors.some(l => l.includes(sid) && l.includes('regular file'))).toBe(true)
  } finally { console.error = origErr; client.close(); await server.stop(); await rt.shutdown() }
}))

test("history read during a turn that compacted mid-way shows the turn's work, not just its prompt", () => withTempDir(async dir => {
  const before = [{ role: 'user', content: 'q0' }, { role: 'assistant', content: 'r0' }, { role: 'user', content: 'q1' }, { role: 'assistant', content: 'r1' }, { role: 'user', content: 'goal' }]
  const work = [{ role: 'assistant', content: 'step1' }, { role: 'assistant', content: 'step2' }, { role: 'assistant', content: 'step3' }]
  const paused = deferred<void>()
  const release = deferred<void>()
  let active = false
  const runner: TurnRunner = {
    managesSessionState: true,
    liveMessages: () => active ? [{ role: 'user', content: '[CONTEXT COMPACTION — REFERENCE ONLY] s', xerxes_compaction_summary: true }, work[2]!, { role: 'assistant', content: 'step4' }] : undefined,
    async *run() { active = true; paused.resolve(); await release.promise; active = false },
  }
  const rt = new InMemoryDaemonRuntime(runner, { currentProjectDirectory: dir, model: 'history-test-model', sessionDirectory: join(dir, 'sessions') })
  const server = new DaemonServer({ autoTitle: false, runtime: rt, socketPath: join(dir, 'rpc.sock'), sessionArchiveDirectory: join(dir, 'sessions'), cronLeasePath: join(dir, 'cron.lease') })
  const client = new InMemoryDaemonClient(server)
  try {
    const sid = String((await client.init('tui:live-compacted', { project_dir: dir })).session_id ?? '')
    const s = rt.listSessions().find(r => r.id === sid)!
    s.messages = before.slice(0, 4); s.turnCount = 2
    await Bun.write(join(dir, 'sessions', `${sid}.precompact.jsonl`), JSON.stringify({ messages: [...before, ...work] }) + '\n')
    await client.call('turn.submit', { text: 'goal' })
    await paused.promise
    const history = (await client.call('session.history', { history_limit: 100 })).history as { actions: Array<{ messages: Array<{ content: string }> }> }
    expect(history.actions.flatMap(a => a.messages.map(m => m.content))).toEqual(['q0', 'r0', 'q1', 'r1', 'goal', 'step1', 'step2', 'step3', 'step4'])
  } finally { release.resolve(); client.close(); await server.stop(); await rt.shutdown() }
}))

test('undo and retry after a mid-turn compaction never take the compaction summary for the user turn', () => withInMemoryDaemon(async ({ client, dir, runtime }) => {
  const sid = String((await client.init('tui:undo-compacted', { project_dir: dir })).session_id ?? '')
  const s = runtime.listSessions().find(r => r.id === sid)!
  const compacted = [
    { role: 'user', content: '[CONTEXT COMPACTION — REFERENCE ONLY] earlier work', xerxes_compaction_summary: true },
    { role: 'assistant', content: '', tool_calls: [{ id: 'call-1', type: 'function', function: { name: 'ReadFile', arguments: '{}' } }] },
    { role: 'tool', tool_call_id: 'call-1', content: 'file body' },
    { role: 'user', content: 'Output limit reached; resume.', origin: 'harness' },
    { role: 'assistant', content: 'finished' },
  ]
  s.messages = structuredClone(compacted)
  s.turnCount = 3
  await runtime.flushSessions('rewrite')
  expect(await client.call('session.undo', {})).toMatchObject({ ok: true, dropped: 0 })
  expect(s.messages).toEqual(compacted)
  expect(s.turnCount).toBe(3)
  expect((await Bun.file(join(dir, 'sessions', `${sid}.json`)).json()).messages).toHaveLength(compacted.length)
  expect(await client.call('slash', { command: '/retry' })).toMatchObject({ ok: true, retried: false })
  expect(s.messages).toEqual(compacted)
  s.messages.push({ role: 'user', content: 'next question' }, { role: 'assistant', content: 'next answer' })
  s.turnCount = 4
  expect(await client.call('session.undo', {})).toMatchObject({ ok: true, dropped: 2 })
  expect(s.messages).toEqual(compacted)
}, { runtimeOptions: { model: 'history-test-model' } }))
