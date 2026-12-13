// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { expect, test } from 'bun:test'
import { existsSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import type { Embedder } from '../src/memory/index.js'
import {
  AgentTransitionRecord, FileSessionStore, InMemorySessionStore, SessionFTSIndex, SessionIndex, SessionManager,
  SessionRecord, SessionSummarizer, SnapshotManager, SQLITE_SESSION_SCHEMA_VERSION, SQLiteSessionStore,
  ToolCallRecord, TurnRecord, cloneSessionRecord, diffAgainstSnapshot, migrateSessionRecord, registerMigration, unregisterMigration,
} from '../src/session/index.js'
import { withTempDir } from './support/tempWorkspace.js'

const turn = (turnId = 'turn-1', prompt = 'How do I deploy to Kubernetes?'): TurnRecord => new TurnRecord({
  turnId, agentId: 'coder', prompt, responseContent: 'Use kubectl apply -f deployment.yaml',
  startedAt: '2026-01-01T00:00:00.000Z', endedAt: '2026-01-01T00:00:01.000Z',
  toolCalls: [new ToolCallRecord({ callId: `${turnId}-tool`, toolName: 'exec_command', arguments: { cmd: 'kubectl apply -f deployment.yaml' }, durationMs: 42 })],
})
const holdStoreLock = (database: string): string => {
  const lockPath = `${database}.lock`
  writeFileSync(lockPath, `${JSON.stringify({ pid: process.pid, token: 'external-owner', createdAt: Date.now() })}\n`, 'utf8')
  return lockPath
}
const withStore = <T>(fn: (store: SQLiteSessionStore, dbPath: string, dir: string) => Promise<T> | T, opts: Omit<ConstructorParameters<typeof SQLiteSessionStore>[0], 'dbPath'> = {}) =>
  withTempDir(async dir => { const dbPath = join(dir, 'sessions.db'), store = new SQLiteSessionStore({ dbPath, ...opts }); try { return await fn(store, dbPath, dir) } finally { store.close() } })
const withDb = <T>(dbPath: string, fn: (db: Database) => T, opts?: { readonly?: boolean }): T => { const db = new Database(dbPath, opts); try { return fn(db) } finally { db.close() } }
const userVersion = (dbPath: string) => withDb(dbPath, db => (db.query('PRAGMA user_version').get() as { user_version: number }).user_version, { readonly: true })

test('session records round-trip their nested shape and unknown fields', () => {
  const record = new SessionRecord({
    sessionId: 'session-1', workspaceId: 'workspace-1', agentId: 'coder', turns: [turn()],
    agentTransitions: [new AgentTransitionRecord({ fromAgent: 'coder', toAgent: 'reviewer', timestamp: 'now' })],
    metadata: { title: 'Deploy' }, extra: { future_field: true },
  })
  const restored = SessionRecord.fromRecord(record.toRecord())
  expect(restored.sessionId).toBe('session-1'); expect(restored.turns[0]?.toolCalls[0]?.toolName).toBe('exec_command')
  expect(restored.agentTransitions[0]?.toAgent).toBe('reviewer'); expect(restored.toRecord().future_field).toBe(true)
})

test('migration registry upgrades only in the forward direction', () => {
  try {
    registerMigration(2, r => ({ ...r, migrated: true }))
    const migrated = migrateSessionRecord({ session_id: 'legacy', schema_version: 1 }, 2)
    expect(migrated.schema_version).toBe(2); expect(migrated.migrated).toBe(true)
    const future = { session_id: 'future', schema_version: 3 }
    expect(migrateSessionRecord(future, 2)).toBe(future)
  } finally { unregisterMigration(2) }
})

test('SQLite store migrates old records once and preserves migration fields', () => withTempDir(dir => {
  const database = join(dir, 'sessions.db')
  try {
    const first = new SQLiteSessionStore({ dbPath: database, schemaVersion: 1 })
    first.saveSession(new SessionRecord({ sessionId: 'legacy', schemaVersion: 1 })); first.close()
    registerMigration(2, r => { r.migration_marker = 'kept'; return r })
    const upgraded = new SQLiteSessionStore({ dbPath: database, schemaVersion: 2 })
    try { const s = upgraded.loadSession('legacy'); expect(s?.schemaVersion).toBe(2); expect(s?.extra.migration_marker).toBe('kept') } finally { upgraded.close() }
  } finally { unregisterMigration(2) }
}))

test('SQLite session store persists and indexes turns', () => withTempDir(async dir => {
  const database = join(dir, 'sessions.db'), store = new SQLiteSessionStore({ dbPath: database })
  try {
    const manager = new SessionManager(store), s = manager.startSession({ sessionId: 'root', workspaceId: 'workspace', agentId: 'coder' })
    await manager.recordTurn(s.sessionId, turn())
    await manager.recordAgentTransition(s.sessionId, new AgentTransitionRecord({ fromAgent: 'coder', toAgent: 'reviewer', turnId: 'turn-1', timestamp: '2026-01-01T00:00:01.000Z' }))
    expect(store.search('Kubernetes').map(h => h.turnId)).toEqual(['turn-1'])
    expect(store.loadSession('root')?.turns[0]?.prompt).toContain('Kubernetes')
  } finally { store.close() }
  const restored = new SQLiteSessionStore({ dbPath: database })
  try { expect(restored.loadSession('root')?.turns).toHaveLength(1); expect(restored.listSessions('workspace')).toContain('root') } finally { restored.close() }
}))

test('file and in-memory session stores retain the shared SessionStore behavior', () => withTempDir(dir => {
  const fileStore = new FileSessionStore(dir), session = new SessionRecord({ sessionId: 'file-session', workspaceId: 'workspace', turns: [turn()] })
  fileStore.saveSession(session)
  expect(existsSync(join(dir, 'workspace', 'file-session.json'))).toBe(true)
  expect(fileStore.loadSession('file-session')?.turns[0]?.turnId).toBe('turn-1')
  const mem = new InMemorySessionStore(); mem.saveSession(session)
  expect(mem.search('Kubernetes')).toHaveLength(1); expect(mem.deleteSession('file-session')).toBe(true)
}))

test('file session store removes stale copies when a session moves workspaces', () => withTempDir(dir => {
  const store = new FileSessionStore(dir)
  store.saveSession(new SessionRecord({ sessionId: 'moving', workspaceId: 'old-workspace', metadata: { revision: 'old' } }))
  store.saveSession(new SessionRecord({ sessionId: 'moving', workspaceId: 'new-workspace', metadata: { revision: 'new' } }))
  expect(existsSync(join(dir, 'old-workspace', 'moving.json'))).toBe(false); expect(store.listSessions()).toEqual(['moving'])
  expect(store.loadSession('moving')?.workspaceId).toBe('new-workspace'); expect(store.loadSession('moving')?.metadata.revision).toBe('new')
}))

test('file session store deduplicates legacy duplicate IDs across workspace directories', () => withTempDir(dir => {
  const store = new FileSessionStore(dir)
  store.saveSession(new SessionRecord({ sessionId: 'duplicate', workspaceId: 'workspace-a' }))
  mkdirSync(join(dir, 'workspace-b'), { recursive: true })
  writeFileSync(join(dir, 'workspace-b', 'duplicate.json'), JSON.stringify(new SessionRecord({ sessionId: 'duplicate', workspaceId: 'workspace-b' }).toRecord()), 'utf8')
  expect(store.listSessions()).toEqual(['duplicate']); expect(store.listSessionRecords()).toHaveLength(1)
  expect(store.loadSession('duplicate')?.workspaceId).toBe('workspace-b')
}))

test('cloneSessionRecord deep-copies nested metadata, arguments, and results', () => {
  const source = new SessionRecord({
    sessionId: 'source', metadata: { nested: { count: 1 } },
    turns: [new TurnRecord({ turnId: 'turn-1', prompt: 'deploy', metadata: { tags: ['one'] }, toolCalls: [new ToolCallRecord({ callId: 'call-1', toolName: 'exec_command', arguments: { options: { flags: ['--force'] } }, result: { data: { ids: [1, 2] } } })] })],
  })
  const clone = cloneSessionRecord(source)
  ;(clone.metadata.nested as { count: number }).count = 99
  ;(clone.turns[0]!.metadata.tags as string[]).push('two')
  ;(clone.turns[0]!.toolCalls[0]!.arguments.options as { flags: string[] }).flags.push('--dry-run')
  ;(clone.turns[0]!.toolCalls[0]!.result as { data: { ids: number[] } }).data.ids.push(3)
  expect((source.metadata.nested as { count: number }).count).toBe(1); expect(source.turns[0]!.metadata.tags).toEqual(['one'])
  expect((source.turns[0]!.toolCalls[0]!.arguments.options as { flags: string[] }).flags).toEqual(['--force'])
  expect((source.turns[0]!.toolCalls[0]!.result as { data: { ids: number[] } }).data.ids).toEqual([1, 2])
})

test('SQLite store saves rows and turn index on one connection and indexes appended turns incrementally', async () => {
  let embeddings = 0
  const embedder: Embedder = { dimension: 4, name: 'counting', embed: () => { embeddings += 1; return [1, 0, 0, 0] }, embedBatch: ts => ts.map(() => [1, 0, 0, 0]) }
  await withStore(async (store, dbPath) => {
    const manager = new SessionManager(store), s = manager.startSession({ sessionId: 'incremental' })
    await manager.recordTurn(s.sessionId, turn('turn-1')); expect(embeddings).toBe(1)
    await manager.recordTurn(s.sessionId, turn('turn-2', 'Second prompt')); expect(embeddings).toBe(2)
    store.saveSession(manager.getSession('incremental')!); expect(embeddings).toBe(2)
    expect(store.search('Kubernetes').map(h => h.turnId)).toEqual(['turn-1'])
    const before = embeddings, updated = manager.getSession('incremental')!, t0 = updated.turns[0]!
    t0.agentId = 'reviewer'; t0.startedAt = '2026-02-03T04:05:06.000Z'; t0.metadata = { revision: 2 }
    store.saveSession(updated); expect(embeddings).toBe(before)
    expect(store.search('Kubernetes', { agentId: 'coder' })).toEqual([])
    expect(store.search('Kubernetes', { agentId: 'reviewer' }).at(0)).toMatchObject({ agentId: 'reviewer', metadata: { revision: 2 }, timestamp: '2026-02-03T04:05:06.000Z', turnId: 'turn-1' })
    withDb(dbPath, raw => {
      expect((raw.query('SELECT COUNT(*) AS count FROM sessions').get() as { count: number }).count).toBe(1)
      expect((raw.query('SELECT COUNT(*) AS count FROM session_turns WHERE session_id = ?').get('incremental') as { count: number }).count).toBe(2)
    }, { readonly: true })
  }, { embedder })
})

test('SQLite session writers wait for a concurrent connection to release its lock', () => withTempDir(async dir => {
  const database = join(dir, 'sessions.db'); new SQLiteSessionStore({ dbPath: database }).close()
  let blocker: Database | undefined = new Database(database)
  try {
    blocker.run('BEGIN IMMEDIATE')
    const writer = Bun.spawn([
      process.execPath, '-e',
      `import { SQLiteSessionStore } from './src/session/store.ts'; import { SessionRecord } from './src/session/models.ts'; const s = new SQLiteSessionStore({ dbPath: process.env.XERXES_CONTENTION_DB }); try { s.saveSession(new SessionRecord({ sessionId: 'concurrent-writer' })) } finally { s.close() }`,
    ], { cwd: join(import.meta.dir, '..'), env: { ...process.env, XERXES_CONTENTION_DB: database }, stdin: 'ignore', stdout: 'ignore', stderr: 'pipe' })
    await Bun.sleep(80); expect(writer.exitCode).toBeNull()
    blocker.run('COMMIT'); blocker.close(); blocker = undefined
    expect(await writer.exited, await new Response(writer.stderr).text()).toBe(0)
    const restored = new SQLiteSessionStore({ dbPath: database })
    try { expect(restored.loadSession('concurrent-writer')?.sessionId).toBe('concurrent-writer') } finally { restored.close() }
  } finally { if (blocker) { try { blocker.run('ROLLBACK') } finally { blocker.close() } } }
}))

test('SQLite session store surfaces locks that outlast its configured busy timeout', () => withTempDir(dir => {
  const database = join(dir, 'sessions.db'); new SQLiteSessionStore({ dbPath: database }).close()
  const blocker = new Database(database)
  try {
    blocker.run('BEGIN IMMEDIATE')
    expect(() => { const w = new SQLiteSessionStore({ dbPath: database, busyTimeoutMs: 25 }); try { w.saveSession(new SessionRecord({ sessionId: 'must-time-out' })) } finally { w.close() } }).toThrow(/locked|busy/i)
  } finally { try { blocker.run('ROLLBACK') } finally { blocker.close() } }
}))

test('SessionManager serializes concurrent mutations so no turn or transition is lost', () => withStore(async store => {
  const manager = new SessionManager(store), s = manager.startSession({ sessionId: 'race', workspaceId: 'workspace' })
  await Promise.all([
    manager.recordTurn(s.sessionId, turn('turn-a')), manager.recordTurn(s.sessionId, turn('turn-b')),
    manager.recordAgentTransition(s.sessionId, new AgentTransitionRecord({ fromAgent: 'coder', toAgent: 'reviewer', turnId: 'turn-a', timestamp: '2026-01-01T00:00:02.000Z' })),
    manager.endSession(s.sessionId),
  ])
  const saved = store.loadSession('race')!
  expect(saved.turns.map(e => e.turnId).sort()).toEqual(['turn-a', 'turn-b'])
  expect(saved.agentTransitions.map(e => e.toAgent)).toEqual(['reviewer']); expect(saved.metadata.ended).toBe(true)
}))

test('SessionManager serializes mutations across instances sharing one store', async () => {
  const store = new InMemorySessionStore(), first = new SessionManager(store), second = new SessionManager(store)
  const s = first.startSession({ sessionId: 'shared-manager' })
  await Promise.all([first.recordTurn(s.sessionId, turn('from-first')), second.recordTurn(s.sessionId, turn('from-second')), second.endSession(s.sessionId)])
  expect(store.loadSession(s.sessionId)?.turns.map(e => e.turnId).sort()).toEqual(['from-first', 'from-second'])
  expect(store.loadSession(s.sessionId)?.metadata.ended).toBe(true)
})

test('SessionManager mutations wait behind a cross-process store lock holder', () => withStore(async (store, dbPath) => {
  const manager = new SessionManager(store), s = manager.startSession({ sessionId: 'locked' }), lockPath = holdStoreLock(dbPath)
  let settled = false; const pending = manager.recordTurn(s.sessionId, turn('from-waiter')).then(() => { settled = true })
  await Bun.sleep(100); expect(settled).toBeFalse()
  rmSync(lockPath, { force: true }); await pending
  expect(store.loadSession('locked')?.turns.map(e => e.turnId)).toEqual(['from-waiter'])
}))

test('two processes racing through their managers over one database keep every turn', () => withStore(async (store, dbPath, dir) => {
  new SessionManager(store).startSession({ sessionId: 'raced' })
  const barrier = join(dir, 'go'), workerPath = join(dir, 'turn-writer.ts')
  writeFileSync(workerPath, `import { SessionManager, SQLiteSessionStore } from ${JSON.stringify(pathToFileURL(join(import.meta.dir, '../src/session/store.ts')).href)}
import { TurnRecord } from ${JSON.stringify(pathToFileURL(join(import.meta.dir, '../src/session/models.ts')).href)}
const [dbPath, label] = process.argv.slice(2), w = new SQLiteSessionStore({ dbPath })
try { const m = new SessionManager(w); while (!(await Bun.file(${JSON.stringify(barrier)}).exists())) await Bun.sleep(1); for (let i = 0; i < 12; i++) await m.recordTurn('raced', new TurnRecord({ prompt: label + ' turn ' + i, turnId: label + '-' + i })) } finally { w.close() }`, 'utf8')
  const workers = ['alpha', 'beta'].map(l => Bun.spawn({ cmd: [process.execPath, workerPath, dbPath, l], stdout: 'pipe', stderr: 'pipe' }))
  writeFileSync(barrier, 'go', 'utf8')
  expect(await Promise.all(workers.map(async w => ({ exitCode: await w.exited, stderr: await new Response(w.stderr).text() })))).toEqual([{ exitCode: 0, stderr: '' }, { exitCode: 0, stderr: '' }])
  const expected = [...Array.from({ length: 12 }, (_, i) => `alpha-${i}`), ...Array.from({ length: 12 }, (_, i) => `beta-${i}`)].sort()
  expect((store.loadSession('raced')?.turns ?? []).map(e => e.turnId).sort()).toEqual(expected)
}))

test('loadSessionExclusive holds the cross-process lock across a schema-skew write-back', () => withTempDir(async dir => {
  const dbPath = join(dir, 'sessions.db'), v1 = new SQLiteSessionStore({ dbPath, schemaVersion: 1 })
  v1.saveSession(new SessionRecord({ sessionId: 'skewed', schemaVersion: 1 })); v1.close()
  registerMigration(2, r => { r.migration_marker = 'kept'; return r })
  const store = new SQLiteSessionStore({ dbPath, schemaVersion: 2 })
  try {
    const lockPath = holdStoreLock(dbPath); let settled = false
    const pending = store.loadSessionExclusive('skewed').then(s => { settled = true; return s })
    await Bun.sleep(100); expect(settled).toBeFalse(); rmSync(lockPath, { force: true })
    expect((await pending)?.schemaVersion).toBe(2); expect(store.loadSession('skewed')?.extra.migration_marker).toBe('kept')
  } finally { store.close(); unregisterMigration(2) }
}))

test('SessionManager drains the per-session lock map after mutations settle, including failures', async () => {
  const manager = new SessionManager(new InMemorySessionStore())
  const locks = (manager as unknown as { sessionLocks: Map<string, Promise<void>> }).sessionLocks
  const s = manager.startSession({ sessionId: 'drain' })
  const pending = Promise.all([manager.recordTurn(s.sessionId, turn('one')), manager.recordTurn(s.sessionId, turn('two')), manager.endSession(s.sessionId)])
  expect(locks.size).toBeGreaterThan(0); await pending; expect(locks.size).toBe(0)
  await expect(manager.recordTurn('missing', turn('missing'))).rejects.toThrow('Session not found'); expect(locks.size).toBe(0)
  await manager.recordTurn(s.sessionId, turn('three'))
  expect(manager.getSession('drain')?.turns.map(e => e.turnId)).toEqual(['one', 'two', 'three']); expect(locks.size).toBe(0)
})

test('SQLite session store applies user_version migrations once and idempotently', () => withTempDir(dir => {
  const dbPath = join(dir, 'sessions.db')
  withDb(dbPath, legacy => {
    legacy.run('CREATE TABLE IF NOT EXISTS sessions (session_id TEXT PRIMARY KEY, workspace_id TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, agent_id TEXT, parent_session_id TEXT, schema_version INTEGER NOT NULL, metadata TEXT NOT NULL, record TEXT NOT NULL)')
    legacy.query("INSERT INTO sessions (session_id, workspace_id, created_at, updated_at, agent_id, parent_session_id, schema_version, metadata, record) VALUES ('legacy-row', NULL, 'now', 'now', NULL, NULL, 1, '{}', '{\"session_id\":\"legacy-row\"}')").run()
    expect((legacy.query('PRAGMA user_version').get() as { user_version: number }).user_version).toBe(0)
  })
  const store = new SQLiteSessionStore({ dbPath })
  try { expect(userVersion(dbPath)).toBe(SQLITE_SESSION_SCHEMA_VERSION); expect(store.loadSession('legacy-row')?.sessionId).toBe('legacy-row'); store.saveSession(new SessionRecord({ sessionId: 'fresh', turns: [turn()] })) } finally { store.close() }
  const reopened = new SQLiteSessionStore({ dbPath })
  try { expect(userVersion(dbPath)).toBe(SQLITE_SESSION_SCHEMA_VERSION); expect(reopened.loadSession('legacy-row')?.sessionId).toBe('legacy-row'); expect(reopened.loadSession('fresh')?.turns).toHaveLength(1) } finally { reopened.close() }
}))

test('SQLite store skips corrupt records in list, search, and rebuild paths', () => withTempDir(dir => {
  const dbPath = join(dir, 'sessions.db'), store = new SQLiteSessionStore({ dbPath })
  try {
    store.saveSession(new SessionRecord({ sessionId: 'good', turns: [turn()] }))
    withDb(dbPath, raw => raw.query("INSERT INTO sessions (session_id, workspace_id, created_at, updated_at, agent_id, parent_session_id, schema_version, metadata, record) VALUES ('corrupt', NULL, 'now', 'now', NULL, NULL, 1, '{}', 'this is not json')").run())
    expect(store.listSessionRecords().map(s => s.sessionId)).toEqual(['good'])
    expect(store.search('no-such-term-anywhere')).toEqual([])
    expect(store.search('Kubernetes').map(h => h.sessionId)).toEqual(['good'])
    expect(store.rebuildSearchIndex()).toBe(1); expect(() => store.loadSession('corrupt')).toThrow()
  } finally { store.close() }
  const fileStore = new FileSessionStore(join(dir, 'files'))
  fileStore.saveSession(new SessionRecord({ sessionId: 'fine', turns: [turn()] })); writeFileSync(join(dir, 'files', 'broken.json'), 'not json', 'utf8')
  expect(fileStore.listSessionRecords().map(s => s.sessionId)).toEqual(['fine']); expect(fileStore.search('no-such-term-anywhere')).toEqual([])
}))

test('session search escapes LIKE wildcards in fallback queries', () => {
  const index = new SessionIndex({ dbPath: ':memory:' })
  try {
    index.indexSession(new SessionRecord({ sessionId: 'percent', turns: [turn('one', 'progress reached 100% today')] }))
    index.indexSession(new SessionRecord({ sessionId: 'wildcard', turns: [turn('two', 'progress reached 100x today')] }))
    expect(index.search('100%').map(h => h.sessionId)).toEqual(['percent'])
  } finally { index.close() }
  const fts = new SessionFTSIndex(':memory:')
  try {
    if (!fts.ftsAvailable) return
    fts.indexSession(new SessionRecord({ sessionId: 'percent', turns: [turn('one', 'deploy at 100% capacity')] }))
    fts.indexSession(new SessionRecord({ sessionId: 'wildcard', turns: [turn('two', 'deploy at 100x capacity')] }))
    expect(fts.search('100%').map(h => h.sessionId)).toEqual(['percent'])
  } finally { fts.close() }
})

test('FTS search only falls back to LIKE on query syntax errors', () => {
  const index = new SessionFTSIndex(':memory:')
  index.indexSession(new SessionRecord({ sessionId: 'fts', turns: [turn()] })); index.close()
  expect(() => index.search('Kubernetes')).toThrow()
})

test('standalone FTS index replaces stale session rows', () => {
  const index = new SessionFTSIndex(':memory:')
  try {
    if (!index.ftsAvailable) return
    const s = new SessionRecord({ sessionId: 'fts', turns: [turn('one', 'first version')] })
    index.indexSession(s); s.turns[0]!.prompt = 'second version'; index.indexSession(s)
    expect(index.search('second')).toHaveLength(1); expect(index.search('first')).toEqual([])
  } finally { index.close() }
})

test('summaries derive actions and safely use the heuristic fallback', () => {
  const summary = new SessionSummarizer().summarize(new SessionRecord({ sessionId: 'summary', turns: [turn('one'), new TurnRecord({ turnId: 'two', agentId: 'reviewer', prompt: 'review', status: 'error' })] }))
  expect(summary.outcome).toBe('mixed'); expect(summary.keyActions).toEqual(['exec_command']); expect(summary.agentIds).toEqual(['coder', 'reviewer'])
})

const withShadow = (fn: (workspace: string, snapshots: SnapshotManager) => Promise<void>) => withTempDir(async dir => {
  if (!Bun.which('git')) return
  const ws = join(dir, 'workspace'); mkdirSync(ws)
  await fn(ws, new SnapshotManager(ws, { shadowRoot: join(dir, 'shadow') }))
})

test('shadow git snapshots restore files and produce a textual diff', () => withShadow(async (ws, snaps) => {
  writeFileSync(join(ws, 'a.txt'), 'first version', 'utf8'); const snap = await snaps.snapshot('first')
  writeFileSync(join(ws, 'a.txt'), 'changed version', 'utf8'); const diff = await diffAgainstSnapshot(snaps, snap.id)
  expect(diff.fileCount).toBe(1); expect(diff.added).toBeGreaterThan(0)
  await snaps.rollback(snap.id); expect(readFileSync(join(ws, 'a.txt'), 'utf8')).toBe('first version')
  await snaps.reset(); expect(snaps.list()).toEqual([])
}))

test('shadow git snapshots exclude secrets, stay private, and rollback removes post-snapshot files', () => withShadow(async (ws, snaps) => {
  for (const [f, c] of [['a.txt', 'first version'], ['.env', 'TOKEN=secret'], ['id_rsa', 'private-key'], ['service.key', 'key-material']] as const) writeFileSync(join(ws, f), c, 'utf8')
  const snap = await snaps.snapshot('base'), tracked = await snaps.runGit(['ls-files'])
  expect(tracked).toContain('a.txt')
  for (const secret of ['.env', 'id_rsa', 'service.key']) expect(tracked).not.toContain(secret)
  expect(statSync(snaps.shadowDirectory).mode & 0o777).toBe(0o700)
  writeFileSync(join(ws, 'a.txt'), 'changed version', 'utf8'); writeFileSync(join(ws, 'created-later.txt'), 'new file', 'utf8')
  await snaps.rollback(snap.id)
  expect(readFileSync(join(ws, 'a.txt'), 'utf8')).toBe('first version'); expect(existsSync(join(ws, 'created-later.txt'))).toBe(false)
  expect(readFileSync(join(ws, '.env'), 'utf8')).toBe('TOKEN=secret'); expect(existsSync(join(ws, 'id_rsa'))).toBe(true)
}))

test('shadow git prune rewrites retained history and collects pruned commits', () => withShadow(async (ws, snaps) => {
  writeFileSync(join(ws, 'a.txt'), 'one', 'utf8'); const first = await snaps.snapshot('first')
  writeFileSync(join(ws, 'a.txt'), 'two', 'utf8'); await snaps.snapshot('second')
  writeFileSync(join(ws, 'a.txt'), 'three', 'utf8'); const third = await snaps.snapshot('third')
  expect(await snaps.prune({ keep: 1 })).toBe(2)
  const retained = snaps.list(); expect(retained).toHaveLength(1); expect(retained[0]?.id).toBe(third.id)
  await expect(snaps.runGit(['cat-file', '-e', first.commitSha])).rejects.toThrow()
  writeFileSync(join(ws, 'a.txt'), 'dirty', 'utf8'); await snaps.rollback(third.id)
  expect(readFileSync(join(ws, 'a.txt'), 'utf8')).toBe('three')
}))

test('deleteSessionExclusive serializes against locked mutators and leaves nothing to resurrect', () => withStore(async (store, dbPath) => {
  const manager = new SessionManager(store); manager.startSession({ sessionId: 'doomed' })
  const lockPath = holdStoreLock(dbPath); let turnSettled = false, deleteSettled = false
  const pendingTurn = manager.recordTurn('doomed', turn('last-turn')).then(() => { turnSettled = true })
  const pendingDelete = store.deleteSessionExclusive('doomed').then(d => { deleteSettled = d })
  await Bun.sleep(100); expect(turnSettled).toBeFalse(); expect(deleteSettled).toBeFalse()
  rmSync(lockPath, { force: true })
  const [turnOutcome, deleteOutcome] = await Promise.allSettled([pendingTurn, pendingDelete])
  expect(deleteOutcome.status).toBe('fulfilled'); expect(store.loadSession('doomed')).toBeUndefined()
  if (turnOutcome.status === 'rejected') expect(String((turnOutcome.reason as Error)?.message ?? turnOutcome.reason)).toContain('Session not found')
  await expect(manager.recordTurn('doomed', turn('zombie'))).rejects.toThrow('Session not found')
  expect(store.loadSession('doomed')).toBeUndefined()
}))

test('startSessionExclusive waits behind a held cross-process lock', () => withStore(async (store, dbPath) => {
  const manager = new SessionManager(store), lockPath = holdStoreLock(dbPath); let settled = false
  const pending = manager.startSessionExclusive({ sessionId: 'fresh' }).then(s => { settled = true; return s })
  await Bun.sleep(100); expect(settled).toBeFalse(); rmSync(lockPath, { force: true })
  expect((await pending).sessionId).toBe('fresh'); expect(store.loadSession('fresh')?.sessionId).toBe('fresh')
}))
