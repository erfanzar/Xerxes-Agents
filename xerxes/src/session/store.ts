// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { randomUUID } from 'node:crypto'
import { mkdirSync, readFileSync, readdirSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve, sep } from 'node:path'

import { xerxesHome } from '../daemon/paths.js'
import { withFileLock } from './daemonTranscript.js'
import { migrateSessionRecord } from './migrations.js'
import {
  CURRENT_SESSION_SCHEMA_VERSION, SessionRecord,
  type AgentTransitionRecord, type SessionRecordData, type TurnRecord,
} from './models.js'
import {
  configureSqliteDatabase, linearSessionSearch, PreparedStatementCache, SessionIndex,
  type SearchHit, type SearchOptions,
} from './search.js'
import type { Embedder } from '../memory/embedders.js'

export interface SessionStore {
  deleteSession(sessionId: string): boolean
  listSessions(workspaceId?: string): string[]
  loadSession(sessionId: string): SessionRecord | undefined
  saveSession(session: SessionRecord): void
  search(query: string, options?: SearchOptions): SearchHit[]
}
export interface FileSessionStoreOptions { readonly baseDirectory: string; readonly schemaVersion?: number }
export interface SQLiteSessionStoreOptions {
  readonly busyTimeoutMs?: number; readonly dbPath?: string; readonly embedder?: Embedder
  readonly lockStaleMs?: number; readonly lockWaitMs?: number; readonly schemaVersion?: number
}
export interface LockableSessionStore extends SessionStore { withWriteLock<T>(operation: () => Promise<T> | T): Promise<T> }
export interface StartSessionOptions { readonly agentId?: string | null; readonly metadata?: Record<string, unknown>; readonly sessionId?: string; readonly workspaceId?: string | null }

export class InMemorySessionStore implements SessionStore {
  private readonly sessions = new Map<string, SessionRecord>()
  deleteSession(sessionId: string): boolean { return this.sessions.delete(sessionId) }
  listSessions(workspaceId?: string): string[] { return [...this.sessions.values()].filter(s => workspaceId === undefined || s.workspaceId === workspaceId).map(s => s.sessionId) }
  loadSession(sessionId: string): SessionRecord | undefined { return this.sessions.get(sessionId) }
  saveSession(session: SessionRecord): void { this.sessions.set(session.sessionId, session) }
  search(query: string, options: SearchOptions = {}): SearchHit[] { return linearSessionSearch(this.sessions.values(), query, options) }
}

const MAX_FILE_RECORD_CACHE = 512
const MAX_STORE_ENSURED_DIRS = 256
const DEFAULT_SQLITE_BUSY_TIMEOUT_MS = 5_000
const DEFAULT_SESSION_LOCK_STALE_MS = 30_000
const DEFAULT_SESSION_LOCK_WAIT_MS = 10_000

export class FileSessionStore implements SessionStore {
  readonly baseDirectory: string
  readonly schemaVersion: number
  private readonly ensuredDirs = new Set<string>()
  private readonly recordCache = new Map<string, { readonly mtimeMs: number; readonly size: number; readonly ino: number; readonly data: SessionRecordData }>()
  private dirListCache: { readonly mtimeMs: number; readonly subdirs: readonly string[] } | undefined

  constructor(baseDirectoryOrOptions: string | FileSessionStoreOptions) {
    const opts = typeof baseDirectoryOrOptions === 'string' ? { baseDirectory: baseDirectoryOrOptions } : baseDirectoryOrOptions
    this.baseDirectory = resolve(opts.baseDirectory)
    this.schemaVersion = opts.schemaVersion ?? CURRENT_SESSION_SCHEMA_VERSION
    this.ensureDir(this.baseDirectory)
  }

  deleteSession(sessionId: string): boolean {
    const paths = this.findSessionPaths(sessionId)
    for (const p of paths) { this.recordCache.delete(p); rmSync(p, { force: true }) }
    return paths.length > 0
  }

  listSessions(workspaceId?: string): string[] {
    if (workspaceId !== undefined) return sessionIdsInDirectory(join(this.baseDirectory, safeSegment(workspaceId, 'workspace_id')))
    const ids = new Set(sessionIdsInDirectory(this.baseDirectory))
    for (const sub of this.workspaceSubdirs()) for (const id of sessionIdsInDirectory(join(this.baseDirectory, sub))) ids.add(id)
    return [...ids]
  }

  loadSession(sessionId: string): SessionRecord | undefined {
    const path = this.findSessionPaths(sessionId)[0]
    if (!path) return undefined
    const info = statSync(path, { throwIfNoEntry: false })
    if (!info) return undefined
    const cached = this.recordCache.get(path)
    let raw: SessionRecordData
    if (cached && cached.mtimeMs === info.mtimeMs && cached.size === info.size && cached.ino === info.ino) raw = cached.data
    else {
      raw = parseSessionRecordText(readFileSync(path, 'utf8'))
      this.cacheRecord(path, { mtimeMs: info.mtimeMs, size: info.size, ino: info.ino, data: raw })
    }
    const needsMigration = recordVersion(raw) < this.schemaVersion
    const record = needsMigration ? migrateSessionRecord(raw, this.schemaVersion) : raw
    const session = SessionRecord.fromRecord(record)
    if (needsMigration) this.writeRecord(this.pathFor(session), record)
    return session
  }

  saveSession(session: SessionRecord): void {
    const path = this.pathFor(session)
    this.writeRecord(path, session.toRecord())
    for (const stale of this.findSessionPaths(session.sessionId)) if (stale !== path) { this.recordCache.delete(stale); rmSync(stale, { force: true }) }
  }

  search(query: string, options: SearchOptions = {}): SearchHit[] { return linearSessionSearch(this.listSessionRecords(), query, options) }
  listSessionRecords(workspaceId?: string): SessionRecord[] { return loadAllSafe(this.listSessions(workspaceId), id => this.loadSession(id)) }

  private workspaceSubdirs(): readonly string[] {
    const info = statSync(this.baseDirectory, { throwIfNoEntry: false })
    if (!info) return []
    if (this.dirListCache && this.dirListCache.mtimeMs === info.mtimeMs) return this.dirListCache.subdirs
    const subdirs = readdirSync(this.baseDirectory, { withFileTypes: true }).filter(e => e.isDirectory()).map(e => e.name)
    this.dirListCache = { mtimeMs: info.mtimeMs, subdirs }
    return subdirs
  }

  private findSessionPaths(sessionId: string): string[] {
    const safeId = safeSegment(sessionId, 'session_id')
    const found: Array<{ path: string; mtimeMs: number }> = []
    const check = (p: string): void => { const info = statSync(p, { throwIfNoEntry: false }); if (info) found.push({ path: p, mtimeMs: info.mtimeMs }) }
    check(join(this.baseDirectory, `${safeId}.json`))
    for (const sub of this.workspaceSubdirs()) check(join(this.baseDirectory, sub, `${safeId}.json`))
    if (found.length > 1) found.sort((a, b) => (b.mtimeMs - a.mtimeMs) || b.path.localeCompare(a.path))
    return found.map(e => e.path)
  }

  private pathFor(session: SessionRecord): string {
    const id = safeSegment(session.sessionId, 'session_id')
    return session.workspaceId === null ? join(this.baseDirectory, `${id}.json`) : join(this.baseDirectory, safeSegment(session.workspaceId, 'workspace_id'), `${id}.json`)
  }

  private ensureDir(dir: string): void {
    if (this.ensuredDirs.has(dir)) return
    mkdirSync(dir, { recursive: true })
    if (this.ensuredDirs.size >= MAX_STORE_ENSURED_DIRS) { const oldest = this.ensuredDirs.keys().next().value; if (oldest !== undefined) this.ensuredDirs.delete(oldest) }
    this.ensuredDirs.add(dir); this.dirListCache = undefined
  }

  private cacheRecord(path: string, entry: { readonly mtimeMs: number; readonly size: number; readonly ino: number; readonly data: SessionRecordData }): void {
    this.recordCache.delete(path); this.recordCache.set(path, entry)
    if (this.recordCache.size > MAX_FILE_RECORD_CACHE) { const oldest = this.recordCache.keys().next().value; if (oldest !== undefined) this.recordCache.delete(oldest) }
  }

  private writeRecord(path: string, record: SessionRecordData): void {
    const dir = dirname(path), tmp = `${path}.${process.pid}.${randomUUID()}.tmp`
    this.ensureDir(dir)
    try { writeFileSync(tmp, JSON.stringify(record, null, 2), 'utf8'); renameSync(tmp, path) }
    catch (e) { rmSync(tmp, { force: true }); if ((e as NodeJS.ErrnoException)?.code === 'ENOENT') this.ensuredDirs.delete(dir); throw e }
    const info = statSync(path, { throwIfNoEntry: false })
    if (info) this.cacheRecord(path, { mtimeMs: info.mtimeMs, size: info.size, ino: info.ino, data: record })
  }
}

const SQLITE_SESSION_SCHEMA_MIGRATIONS: ReadonlyArray<(db: Database) => void> = [
  db => {
    db.run(`CREATE TABLE IF NOT EXISTS sessions (
      session_id TEXT PRIMARY KEY, workspace_id TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
      agent_id TEXT, parent_session_id TEXT, schema_version INTEGER NOT NULL, metadata TEXT NOT NULL, record TEXT NOT NULL)`)
    db.run('CREATE INDEX IF NOT EXISTS sessions_workspace_updated ON sessions(workspace_id, updated_at DESC)')
    db.run('CREATE INDEX IF NOT EXISTS sessions_updated ON sessions(updated_at DESC)')
  },
]
export const SQLITE_SESSION_SCHEMA_VERSION = SQLITE_SESSION_SCHEMA_MIGRATIONS.length

export class SQLiteSessionStore implements SessionStore {
  readonly dbPath: string
  readonly schemaVersion: number
  private readonly database: Database
  private readonly stmts: PreparedStatementCache
  private readonly index: SessionIndex
  private readonly lockPath: string | undefined
  private readonly lockStaleMs: number
  private readonly lockWaitMs: number

  constructor(options: SQLiteSessionStoreOptions = {}) {
    this.dbPath = options.dbPath ?? join(xerxesHome(), 'sessions', 'sessions.db')
    this.schemaVersion = options.schemaVersion ?? CURRENT_SESSION_SCHEMA_VERSION
    if (this.dbPath !== ':memory:') mkdirSync(dirname(this.dbPath), { recursive: true })
    this.lockPath = this.dbPath === ':memory:' ? undefined : `${this.dbPath}.lock`
    this.lockStaleMs = lockDuration(options.lockStaleMs, DEFAULT_SESSION_LOCK_STALE_MS)
    this.lockWaitMs = lockDuration(options.lockWaitMs, DEFAULT_SESSION_LOCK_WAIT_MS)
    const timeout = options.busyTimeoutMs ?? DEFAULT_SQLITE_BUSY_TIMEOUT_MS
    if (!Number.isSafeInteger(timeout) || timeout < 0) throw new RangeError('busyTimeoutMs must be a non-negative safe integer')
    this.database = new Database(this.dbPath)
    this.stmts = new PreparedStatementCache(this.database)
    try {
      configureSqliteDatabase(this.database, timeout)
      const row = this.database.query('PRAGMA user_version').get() as { user_version?: unknown } | null
      const current = typeof row?.user_version === 'number' && Number.isInteger(row.user_version) ? row.user_version : 0
      for (let v = current + 1; v <= SQLITE_SESSION_SCHEMA_MIGRATIONS.length; v += 1) {
        const migrate = SQLITE_SESSION_SCHEMA_MIGRATIONS[v - 1]
        if (!migrate) continue
        this.database.transaction(() => migrate(this.database))()
        this.database.run(`PRAGMA user_version = ${v}`)
      }
      this.index = new SessionIndex({ database: this.database, ...(options.embedder === undefined ? {} : { embedder: options.embedder }) })
    } catch (error) { this.stmts.clear(); this.database.close(); throw error }
  }

  close(): void { this.stmts.clear(); this.index.close(); this.database.close() }

  async withWriteLock<T>(operation: () => Promise<T> | T): Promise<T> {
    if (this.lockPath === undefined) return await operation()
    return withFileLock(this.lockPath, async () => await operation(), { label: 'session store', staleMs: this.lockStaleMs, waitMs: this.lockWaitMs })
  }

  loadSessionExclusive(sessionId: string): Promise<SessionRecord | undefined> { return this.withWriteLock(() => this.loadSession(sessionId)) }
  deleteSessionExclusive(sessionId: string): Promise<boolean> { return this.withWriteLock(() => this.deleteSession(sessionId)) }

  deleteSession(sessionId: string): boolean {
    let deleted = 0
    this.index.transaction(() => {
      deleted = this.stmts.get('DELETE FROM sessions WHERE session_id = ?').run(sessionId).changes
      this.index.removeSession(sessionId)
    })
    return deleted > 0
  }

  listSessions(workspaceId?: string): string[] {
    const rows = (workspaceId === undefined
      ? this.stmts.get('SELECT session_id FROM sessions ORDER BY updated_at DESC, session_id ASC').all()
      : this.stmts.get('SELECT session_id FROM sessions WHERE workspace_id = ? ORDER BY updated_at DESC, session_id ASC').all(workspaceId)
    ) as Array<{ session_id?: unknown }>
    return rows.flatMap(r => typeof r.session_id === 'string' ? [r.session_id] : [])
  }

  loadSession(sessionId: string): SessionRecord | undefined {
    const row = this.stmts.get('SELECT record FROM sessions WHERE session_id = ?').get(sessionId) as { record?: unknown } | null
    if (!row || typeof row.record !== 'string') return undefined
    const raw = parseSessionRecordText(row.record)
    const needsMigration = recordVersion(raw) < this.schemaVersion
    const session = SessionRecord.fromRecord(needsMigration ? migrateSessionRecord(raw, this.schemaVersion) : raw)
    if (needsMigration) this.saveSession(session)
    return session
  }

  saveSession(session: SessionRecord): void {
    const record = session.toRecord()
    this.index.transaction(() => {
      this.stmts.get(`INSERT INTO sessions (session_id, workspace_id, created_at, updated_at, agent_id, parent_session_id, schema_version, metadata, record)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(session_id) DO UPDATE SET
        workspace_id = excluded.workspace_id, created_at = excluded.created_at, updated_at = excluded.updated_at,
        agent_id = excluded.agent_id, parent_session_id = excluded.parent_session_id, schema_version = excluded.schema_version,
        metadata = excluded.metadata, record = excluded.record`).run(
        session.sessionId, session.workspaceId, session.createdAt, session.updatedAt, session.agentId,
        session.parentSessionId, session.schemaVersion, JSON.stringify(session.metadata), JSON.stringify(record),
      )
      this.index.indexSessionIncremental(session)
    })
  }

  search(query: string, options: SearchOptions = {}): SearchHit[] {
    const indexed = this.index.search(query, options)
    return indexed.length > 0 || query.trim().length === 0 ? indexed : linearSessionSearch(this.listSessionRecords(), query, options)
  }

  listSessionRecords(workspaceId?: string): SessionRecord[] { return loadAllSafe(this.listSessions(workspaceId), id => this.loadSession(id)) }
  rebuildSearchIndex(): number { return this.listSessionRecords().reduce((n, s) => n + this.index.indexSession(s), 0) }
}

const storeSessionLocks = new WeakMap<SessionStore, Map<string, Promise<void>>>()
export const isLockableSessionStore = (store: SessionStore): store is LockableSessionStore =>
  typeof (store as Partial<LockableSessionStore>).withWriteLock === 'function'

export class SessionManager {
  private readonly sessionLocks: Map<string, Promise<void>>
  constructor(readonly store: SessionStore) {
    this.sessionLocks = storeSessionLocks.get(store) ?? new Map<string, Promise<void>>()
    storeSessionLocks.set(store, this.sessionLocks)
  }

  endSession(sessionId: string): Promise<void> { return this.mutateSession(sessionId, s => { s.updatedAt = nowIso(); s.metadata.ended = true }) }
  getSession(sessionId: string): SessionRecord | undefined { return this.store.loadSession(sessionId) }
  async getSessionExclusive(sessionId: string): Promise<SessionRecord | undefined> {
    return isLockableSessionStore(this.store) ? this.store.withWriteLock(() => this.store.loadSession(sessionId)) : this.store.loadSession(sessionId)
  }
  listSessions(workspaceId?: string): string[] { return this.store.listSessions(workspaceId) }
  recordAgentTransition(sessionId: string, transition: AgentTransitionRecord): Promise<void> {
    return this.mutateSession(sessionId, s => { s.agentTransitions.push(transition); s.updatedAt = nowIso() })
  }
  recordTurn(sessionId: string, turn: TurnRecord): Promise<void> {
    return this.mutateSession(sessionId, s => { s.turns.push(turn); s.updatedAt = nowIso() })
  }
  startSession(options: StartSessionOptions = {}): SessionRecord {
    const now = nowIso()
    const session = new SessionRecord({
      sessionId: options.sessionId ?? randomUUID().replaceAll('-', ''),
      ...(options.workspaceId === undefined ? {} : { workspaceId: options.workspaceId }),
      ...(options.agentId === undefined ? {} : { agentId: options.agentId }),
      createdAt: now, updatedAt: now, metadata: { ...options.metadata },
    })
    this.store.saveSession(session)
    return session
  }
  async startSessionExclusive(options: StartSessionOptions = {}): Promise<SessionRecord> {
    return isLockableSessionStore(this.store) ? this.store.withWriteLock(() => this.startSession(options)) : this.startSession(options)
  }

  private mutateSession(sessionId: string, mutate: (session: SessionRecord) => void): Promise<void> {
    const previous = this.sessionLocks.get(sessionId) ?? Promise.resolve()
    let release = (): void => {}
    const current = new Promise<void>(r => { release = r })
    this.sessionLocks.set(sessionId, current)
    return previous.then(async () => {
      try {
        const cycle = (): void => {
          const s = this.store.loadSession(sessionId)
          if (!s) throw new Error(`Session not found: ${sessionId}`)
          mutate(s); this.store.saveSession(s)
        }
        if (isLockableSessionStore(this.store)) await this.store.withWriteLock(cycle)
        else cycle()
      } finally {
        if (this.sessionLocks.get(sessionId) === current) this.sessionLocks.delete(sessionId)
        release()
      }
    })
  }
}

const lockDuration = (v: number | undefined, fb: number): number => typeof v === 'number' && Number.isFinite(v) && v > 0 ? Math.trunc(v) : fb
const nowIso = (): string => new Date().toISOString()
const recordVersion = (r: SessionRecordData): number => typeof r.schema_version === 'number' && Number.isInteger(r.schema_version) && r.schema_version >= 1 ? r.schema_version : 1

function loadAllSafe(ids: readonly string[], load: (id: string) => SessionRecord | undefined): SessionRecord[] {
  return ids.flatMap(id => {
    try { const s = load(id); return s ? [s] : [] }
    catch (e) { console.warn(`Skipping corrupt session record ${id}:`, e); return [] }
  })
}

function parseSessionRecordText(text: string): SessionRecordData {
  const parsed = JSON.parse(text) as unknown
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) throw new Error('Stored session record must be a JSON object')
  return parsed as SessionRecordData
}

function safeSegment(value: string, field: string): string {
  if (!value || value === '.' || value === '..' || value.includes('/') || value.includes('\\') || value.includes(sep)) {
    throw new Error(`${field} must be a single path segment`)
  }
  return value
}

function sessionIdsInDirectory(directory: string): string[] {
  if (!statSync(directory, { throwIfNoEntry: false })?.isDirectory()) return []
  return readdirSync(directory, { withFileTypes: true }).filter(e => e.isFile() && e.name.endsWith('.json')).map(e => e.name.slice(0, -5))
}
