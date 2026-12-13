// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { HookRunner } from '../src/extensions/hooks.js'
import { HashEmbedder, LongTermMemory, SimpleStorage, makeMemoryProvider, makeTurnIndexerHook, type Memory } from '../src/memory/index.js'
import {
  AgentTransitionRecord,
  CURRENT_SESSION_SCHEMA_VERSION,
  FileSessionStore,
  InMemorySessionStore,
  SessionFTSIndex,
  SessionIndex,
  SessionManager,
  SessionRecord,
  SessionSummarizer,
  SnapshotManager,
  ToolCallRecord,
  TurnRecord,
  migrateSessionRecord,
  registerMigration,
  unregisterMigration,
} from '../src/session/index.js'
import { SearchHistoryTool } from '../src/tools/history.js'
import { withTempDir } from './support/tempWorkspace.js'

const tc = (callId: string, toolName = 'search') => new ToolCallRecord({ callId, toolName, arguments: { query: 'hello' }, result: 'found it', durationMs: 42.5 })
const turn = (turnId: string, o: { agentId?: string; endedAt?: string; prompt?: string; responseContent?: string; status?: string; toolCalls?: readonly ToolCallRecord[] } = {}) => new TurnRecord({
  turnId, agentId: o.agentId ?? 'agent-a', prompt: o.prompt ?? `prompt ${turnId}`, responseContent: o.responseContent ?? `response ${turnId}`,
  startedAt: `2026-01-01T00:00:0${turnId.at(-1) ?? '0'}.000Z`, endedAt: o.endedAt ?? `2026-01-01T00:01:0${turnId.at(-1) ?? '0'}.000Z`,
  status: o.status ?? 'success', toolCalls: o.toolCalls ?? [],
})

test('session models, stores, and manager retain the Python persistence lifecycle contracts', async () => {
  const defaults = ToolCallRecord.fromRecord({ call_id: 'call', tool_name: 'search', arguments: {} })
  expect(defaults).toMatchObject({ status: 'success', error: null })
  expect(defaults.toRecord()).toEqual({ call_id: 'call', tool_name: 'search', arguments: {}, result: null, status: 'success', error: null, duration_ms: null, sandbox_context: null, metadata: {} })

  const emptyRec = new SessionRecord({ sessionId: 'empty' })
  expect(emptyRec.toRecord().schema_version).toBe(CURRENT_SESSION_SCHEMA_VERSION)
  expect(SessionRecord.fromRecord(emptyRec.toRecord())).toMatchObject({ schemaVersion: CURRENT_SESSION_SCHEMA_VERSION, turns: [], agentTransitions: [] })
  expect(SessionRecord.fromRecord({ session_id: 'legacy' }).schemaVersion).toBe(CURRENT_SESSION_SCHEMA_VERSION)
  expect(SessionRecord.fromRecord(new SessionRecord({ sessionId: 'child', parentSessionId: 'parent' }).toRecord()).parentSessionId).toBe('parent')

  const mem = new InMemorySessionStore()
  mem.saveSession(new SessionRecord({ sessionId: 's1', workspaceId: 'w1', metadata: { version: 1 } }))
  mem.saveSession(new SessionRecord({ sessionId: 's2', workspaceId: 'w2' }))
  mem.saveSession(new SessionRecord({ sessionId: 's3', workspaceId: 'w1' }))
  mem.saveSession(new SessionRecord({ sessionId: 's1', workspaceId: 'w1', metadata: { version: 2 } }))
  expect(new Set(mem.listSessions())).toEqual(new Set(['s1', 's2', 's3']))
  expect(new Set(mem.listSessions('w1'))).toEqual(new Set(['s1', 's3']))
  expect(mem.loadSession('s1')?.metadata.version).toBe(2)
  expect(mem.loadSession('missing')).toBeUndefined()
  expect(mem.deleteSession('s2')).toBeTrue()
  expect(mem.deleteSession('missing')).toBeFalse()

  const mgr = new SessionManager(mem)
  const s = mgr.startSession({ sessionId: 'explicit', workspaceId: 'workspace', agentId: 'agent-a' })
  await mgr.recordTurn(s.sessionId, turn('t1'))
  await mgr.recordAgentTransition(s.sessionId, new AgentTransitionRecord({ fromAgent: 'agent-a', toAgent: 'agent-b', turnId: 't1', timestamp: '2026-01-01T00:00:05.000Z' }))
  await mgr.endSession(s.sessionId)
  expect(mgr.getSession(s.sessionId)).toMatchObject({ workspaceId: 'workspace', agentId: 'agent-a', metadata: { ended: true } })
  expect(mgr.getSession(s.sessionId)?.turns).toHaveLength(1)
  expect(mgr.getSession(s.sessionId)?.agentTransitions).toHaveLength(1)
  await expect(mgr.recordTurn('missing', turn('missing'))).rejects.toThrow('Session not found')
  await expect(mgr.recordAgentTransition('missing', new AgentTransitionRecord({ toAgent: 'agent-b' }))).rejects.toThrow('Session not found')
  await expect(mgr.endSession('missing')).rejects.toThrow('Session not found')
})

test('file sessions retain flat and workspace layouts while applying forward migrations atomically', () => withTempDir(dir => {
  const target = 831
  try {
    const store = new FileSessionStore(dir)
    store.saveSession(new SessionRecord({ sessionId: 'flat' }))
    store.saveSession(new SessionRecord({ sessionId: 'nested', workspaceId: 'workspace', turns: [turn('t1')] }))
    expect(existsSync(join(dir, 'flat.json'))).toBeTrue()
    expect(existsSync(join(dir, 'workspace', 'nested.json'))).toBeTrue()
    expect(store.loadSession('missing')).toBeUndefined()
    expect(new Set(store.listSessions())).toEqual(new Set(['flat', 'nested']))
    expect(store.listSessions('workspace')).toEqual(['nested'])
    expect(store.deleteSession('flat')).toBeTrue()
    expect(store.deleteSession('flat')).toBeFalse()

    writeFileSync(join(dir, 'legacy.json'), JSON.stringify({ session_id: 'legacy', schema_version: target - 1 }))
    registerMigration(target, r => ({ ...r, migrated_by_native_bun: true }))
    const legacy = new FileSessionStore({ baseDirectory: dir, schemaVersion: target }).loadSession('legacy')
    expect(legacy).toMatchObject({ schemaVersion: target, extra: { migrated_by_native_bun: true } })
    expect(JSON.parse(readFileSync(join(dir, 'legacy.json'), 'utf8'))).toMatchObject({ schema_version: target, migrated_by_native_bun: true })
    expect(readdirSync(dir).filter(n => n.endsWith('.tmp'))).toEqual([])
  } finally { unregisterMigration(target) }
}))

test('the migration registry chains upgrades, rejects duplicate and missing steps, and never downgrades', () => {
  const [first, second, dup] = [841, 842, 843]
  try {
    registerMigration(first, r => ({ ...r, first: true }))
    registerMigration(second, r => ({ ...r, second: r.first === true }))
    expect(migrateSessionRecord({ session_id: 'legacy', schema_version: first - 1 }, second)).toMatchObject({ schema_version: second, first: true, second: true })
    const future = { session_id: 'future', schema_version: second + 1 }
    expect(migrateSessionRecord(future, second)).toBe(future)
    registerMigration(dup, r => r)
    expect(() => registerMigration(dup, r => r)).toThrow('Duplicate migration')
    expect(() => migrateSessionRecord({ session_id: 'missing', schema_version: dup + 1 }, dup + 2)).toThrow('No migration registered')
  } finally { unregisterMigration(first); unregisterMigration(second); unregisterMigration(dup) }
})

test('native FTS, indexed history, and session search retain filters, replacement, and deletion semantics', () => {
  const fts = new SessionFTSIndex(':memory:')
  const index = new SessionIndex({ embedder: new HashEmbedder(64) })
  try {
    if (fts.ftsAvailable) {
      fts.indexSession(new SessionRecord({ sessionId: 'fts-1', turns: [turn('t1', { prompt: 'How do I deploy to Kubernetes?' })] }))
      fts.indexSession(new SessionRecord({ sessionId: 'fts-2', turns: [turn('t2', { prompt: 'What about Kubernetes networking?' })] }))
      expect(new Set(fts.search('Kubernetes').map(h => h.sessionId))).toEqual(new Set(['fts-1', 'fts-2']))
      expect(fts.search('Kubernetes', { sessionId: 'fts-1' }).map(h => h.sessionId)).toEqual(['fts-1'])
      fts.deleteSession('fts-1')
      expect(fts.search('deploy')).toEqual([])
      expect(fts.search('   ')).toEqual([])
    }
    const indexed = new SessionRecord({ sessionId: 'indexed', turns: [turn('t1', { agentId: 'coder', prompt: 'set up continuous integration with github actions' }), turn('t2', { agentId: 'reviewer', prompt: 'make me a sandwich' })] })
    index.indexSession(indexed)
    expect(index.search('github actions', { k: 2 }).at(0)?.turnId).toBe('t1')
    expect(index.search('github actions', { k: 2 }).at(0)?.score).toBeGreaterThan(0)
    expect(index.search('continuous', { agentId: 'coder' }).map(h => h.turnId)).toEqual(['t1'])
    expect(index.search('continuous', { agentId: 'reviewer' })).toEqual([])
    expect(index.search('continuous', { sessionId: 'indexed' }).map(h => h.sessionId)).toEqual(['indexed'])
    indexed.turns[0]!.prompt = 'second version'
    index.indexSession(indexed)
    expect(index.search('second').map(h => h.turnId)).toEqual(['t1'])
    expect(index.search('continuous')).toEqual([])
    expect(new SearchHistoryTool({ index }).search('second')).toMatchObject({ count: 1, hits: [{ session_id: 'indexed', turn_id: 't1' }] })
    expect(index.removeSession('indexed')).toBe(2)
    expect(index.search('second')).toEqual([])
    expect(index.search('')).toEqual([])

    const store = new InMemorySessionStore()
    store.saveSession(new SessionRecord({ sessionId: 'history', turns: [turn('history-turn', { agentId: 'coder', prompt: 'set up CI with github actions' })] }))
    const history = new SearchHistoryTool({ store })
    expect(history.search('CI', { agentId: 'coder' })).toMatchObject({ count: 1, hits: [{ session_id: 'history', turn_id: 'history-turn', agent_id: 'coder' }] })
    expect(history.search('')).toEqual({ query: '', count: 0, hits: [] })
  } finally { fts.close(); index.close() }
})

test('summaries and snapshots preserve deterministic history inspection behavior', async () => {
  const sum = new SessionSummarizer()
  const empty = sum.summarize(new SessionRecord({ sessionId: 'empty' }))
  expect(empty.title).toStartWith('Session '); expect(empty.synopsis).toContain('Empty'); expect(empty.outcome).toBe('unknown')
  const summary = sum.summarize(new SessionRecord({
    sessionId: 'summary',
    turns: [
      turn('t1', { prompt: Array.from({ length: 50 }, () => 'word').join(' '), agentId: 'coder', toolCalls: [tc('read', 'Read'), tc('bash', 'Bash')] }),
      turn('t2', { agentId: 'reviewer', status: 'error', toolCalls: [tc('bash-2', 'Bash'), tc('edit', 'Edit')] }),
    ],
  }))
  expect(summary.title).toContain('…')
  expect(summary).toMatchObject({ outcome: 'mixed', keyActions: ['Read', 'Bash', 'Edit'], agentIds: ['coder', 'reviewer'] })
  expect(sum.summarize(new SessionRecord({ sessionId: 'title', turns: [turn('t1', { prompt: 'configure github actions for my project' })] })).title.toLowerCase()).toContain('github actions')
  expect(sum.summarize(new SessionRecord({ sessionId: 'ok', turns: [turn('t1')] })).outcome).toBe('success')
  expect(sum.summarize(new SessionRecord({ sessionId: 'bad', turns: [turn('t1', { status: 'error' })] })).outcome).toBe('failure')

  let refinements = 0
  expect(new SessionSummarizer({ llmClient: () => { refinements += 1; return 'Refined native synopsis.' } }).summarize(new SessionRecord({ sessionId: 'refined', turns: [turn('t1')] })).synopsis).toBe('Refined native synopsis.')
  expect(refinements).toBe(1)
  expect(new SessionSummarizer({ llmClient: () => { throw new Error('unavailable') } }).summarize(new SessionRecord({ sessionId: 'fallback', turns: [turn('t1')] })).synopsis).toContain('User asked')

  if (!Bun.which('git')) return
  await withTempDir(async dir => {
    const ws = join(dir, 'workspace'); mkdirSync(ws)
    const mgr = new SnapshotManager(ws, { shadowRoot: join(dir, 'shadow') })
    writeFileSync(join(ws, 'note.txt'), 'version one', 'utf8')
    const [first, second] = [await mgr.snapshot('first'), await mgr.snapshot('second')]
    expect(mgr.get(first.id)).toEqual(first)
    expect(mgr.get('second')).toEqual(second)
    expect(mgr.get(first.commitSha.slice(0, 7))).toEqual(first)
    await expect(mgr.rollback('missing')).rejects.toThrow('snapshot not found')
    for (const l of ['third', 'fourth', 'fifth']) await mgr.snapshot(l)
    expect(await mgr.prune({ keep: 2 })).toBe(3)
    expect(mgr.list()).toHaveLength(2)
    await mgr.reset()
    expect(mgr.list()).toEqual([])
  })
})

test('turn indexing normalizes responses, participates in hooks, and cannot abort a turn on storage failure', () => {
  class ContentResponse { content = 'A useful attribute response' }
  const mem = new LongTermMemory({ storage: new SimpleStorage(), enableEmbeddings: false })
  const hook = makeTurnIndexerHook(mem, { minChars: 1 })
  for (const response of ['A useful string response', { content: 'A useful object response' }, { content: [{ text: 'A useful block response' }] }, new ContentResponse(), undefined]) {
    hook({ agentId: 'agent-a', response })
  }
  expect(mem.size).toBe(4)
  expect(mem.search('attribute', 1).at(0)?.metadata).toMatchObject({ source: 'turn_indexer' })
  expect(mem.search('attribute', 1).at(0)?.agentId).toBe('agent-a')
  expect(makeMemoryProvider(mem, false)('useful', 5)).toEqual(expect.arrayContaining(['A useful string response', 'A useful attribute response']))
  makeTurnIndexerHook(mem, { minChars: 20 })({ response: 'short' })
  expect(mem.size).toBe(4)
  const runner = new HookRunner()
  runner.register('on_turn_end', hook)
  runner.run('on_turn_end', { agentId: 'agent-b', response: 'A useful hook response' })
  expect(mem.size).toBe(5)
  expect(() => makeTurnIndexerHook({ save() { throw new Error('disk full') } } as unknown as Memory, { minChars: 1 })({ response: 'A useful broken response' })).not.toThrow()
  expect(makeMemoryProvider({ search() { throw new Error('search unavailable') } } as unknown as Memory)('agent-a', 5)).toEqual([])
})
