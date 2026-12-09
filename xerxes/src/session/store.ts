// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { randomUUID } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, readdirSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve, sep } from 'node:path'

import { xerxesHome } from '../daemon/paths.js'
import { withFileLock } from './daemonTranscript.js'
import { migrateSessionRecord } from './migrations.js'
import {
  CURRENT_SESSION_SCHEMA_VERSION,
  SessionRecord,
  type AgentTransitionRecord,
  type SessionRecordData,
  type TurnRecord,
} from './models.js'
import { linearSessionSearch, SessionIndex, type SearchHit, type SearchOptions } from './search.js'
import type { Embedder } from '../memory/embedders.js'

/** Common synchronous persistence API for durable and in-memory session collections. */
export interface SessionStore {
  deleteSession(sessionId: string): boolean
  listSessions(workspaceId?: string): string[]
  loadSession(sessionId: string): SessionRecord | undefined
  saveSession(session: SessionRecord): void
  search(query: string, options?: SearchOptions): SearchHit[]
}

/** Process-local session store for tests and ephemeral runs. */
export class InMemorySessionStore implements SessionStore {
  private readonly sessions = new Map<string, SessionRecord>()

  deleteSession(sessionId: string): boolean {
    return this.sessions.delete(sessionId)
  }

  listSessions(workspaceId?: string): string[] {
    return [...this.sessions.values()]
      .filter(session => workspaceId === undefined || session.workspaceId === workspaceId)
      .map(session => session.sessionId)
  }

  loadSession(sessionId: string): SessionRecord | undefined {
    return this.sessions.get(sessionId)
  }

  saveSession(session: SessionRecord): void {
    this.sessions.set(session.sessionId, session)
  }

  search(query: string, options: SearchOptions = {}): SearchHit[] {
    return linearSessionSearch(this.sessions.values(), query, options)
  }
}

export interface FileSessionStoreOptions {
  readonly baseDirectory: string
  readonly schemaVersion?: number
}

/**
 * JSON session store retained for transparent on-disk records and simple
 * migrations. New runtimes should prefer {@link SQLiteSessionStore} for
 * atomic indexed persistence.
 */
export class FileSessionStore implements SessionStore {
  readonly baseDirectory: string
  readonly schemaVersion: number

  constructor(baseDirectoryOrOptions: string | FileSessionStoreOptions) {
    const options = typeof baseDirectoryOrOptions === 'string'
      ? { baseDirectory: baseDirectoryOrOptions }
      : baseDirectoryOrOptions
    this.baseDirectory = resolve(options.baseDirectory)
    this.schemaVersion = options.schemaVersion ?? CURRENT_SESSION_SCHEMA_VERSION
    mkdirSync(this.baseDirectory, { recursive: true })
  }

  deleteSession(sessionId: string): boolean {
    const paths = this.findSessionPaths(sessionId)
    for (const path of paths) rmSync(path, { force: true })
    return paths.length > 0
  }

  listSessions(workspaceId?: string): string[] {
    const directory = workspaceId === undefined ? undefined : this.workspaceDirectory(workspaceId)
    if (directory !== undefined) return sessionIdsInDirectory(directory)

    const ids = new Set(sessionIdsInDirectory(this.baseDirectory))
    for (const entry of readdirSync(this.baseDirectory, { withFileTypes: true })) {
      if (!entry.isDirectory()) continue
      for (const sessionId of sessionIdsInDirectory(join(this.baseDirectory, entry.name))) ids.add(sessionId)
    }
    return [...ids]
  }

  loadSession(sessionId: string): SessionRecord | undefined {
    const path = this.findSessionPath(sessionId)
    if (!path) return undefined
    const raw = parseSessionRecordText(readFileSync(path, 'utf8'))
    const needsMigration = recordVersion(raw) < this.schemaVersion
    const record = this.migrateIfNeeded(raw)
    const session = SessionRecord.fromRecord(record)
    if (needsMigration) this.writeRecord(this.pathFor(session), record)
    return session
  }

  saveSession(session: SessionRecord): void {
    const path = this.pathFor(session)
    this.writeRecord(path, session.toRecord())
    for (const stalePath of this.findSessionPaths(session.sessionId)) {
      if (stalePath !== path) rmSync(stalePath, { force: true })
    }
  }

  search(query: string, options: SearchOptions = {}): SearchHit[] {
    return linearSessionSearch(this.listSessionRecords(), query, options)
  }

  listSessionRecords(workspaceId?: string): SessionRecord[] {
    return this.listSessions(workspaceId).flatMap(sessionId => {
      const session = this.tryLoadSession(sessionId)
      return session ? [session] : []
    })
  }

  /** Bulk-path load that skips (and reports) corrupt records instead of poisoning the whole batch. */
  private tryLoadSession(sessionId: string): SessionRecord | undefined {
    try {
      return this.loadSession(sessionId)
    } catch (error) {
      console.warn(`Skipping corrupt session record ${sessionId}:`, error)
      return undefined
    }
  }

  private findSessionPath(sessionId: string): string | undefined {
    return this.findSessionPaths(sessionId)[0]
  }

  private findSessionPaths(sessionId: string): string[] {
    const safeId = safeSegment(sessionId, 'session_id')
    const paths: string[] = []
    const flat = join(this.baseDirectory, `${safeId}.json`)
    if (existsSync(flat)) paths.push(flat)
    for (const entry of readdirSync(this.baseDirectory, { withFileTypes: true })) {
      if (!entry.isDirectory()) continue
      const candidate = join(this.baseDirectory, entry.name, `${safeId}.json`)
      if (existsSync(candidate)) paths.push(candidate)
    }
    if (paths.length <= 1) return paths
    const statted = paths.map(path => ({ path, mtimeMs: statSync(path).mtimeMs }))
    statted.sort((left, right) => {
      const modified = right.mtimeMs - left.mtimeMs
      return modified === 0 ? right.path.localeCompare(left.path) : modified
    })
    return statted.map(entry => entry.path)
  }

  private migrateIfNeeded(record: SessionRecordData): SessionRecordData {
    const version = recordVersion(record)
    if (version >= this.schemaVersion) return record
    return migrateSessionRecord(record, this.schemaVersion)
  }

  private pathFor(session: SessionRecord): string {
    const sessionId = safeSegment(session.sessionId, 'session_id')
    return session.workspaceId === null
      ? join(this.baseDirectory, `${sessionId}.json`)
      : join(this.workspaceDirectory(session.workspaceId), `${sessionId}.json`)
  }

  private workspaceDirectory(workspaceId: string): string {
    return join(this.baseDirectory, safeSegment(workspaceId, 'workspace_id'))
  }

  private writeRecord(path: string, record: SessionRecordData): void {
    mkdirSync(dirname(path), { recursive: true })
    const temporary = `${path}.${process.pid}.${randomUUID()}.tmp`
    try {
      writeFileSync(temporary, JSON.stringify(record, null, 2), 'utf8')
      renameSync(temporary, path)
    } catch (error) {
      rmSync(temporary, { force: true })
      throw error
    }
  }
}

export interface SQLiteSessionStoreOptions {
  /** Maximum time SQLite waits for another connection's write lock. */
  readonly busyTimeoutMs?: number
  readonly dbPath?: string
  readonly embedder?: Embedder
  /** Maximum age before an unverifiable mutation lock may be recovered. */
  readonly lockStaleMs?: number
  /** Maximum time a mutator waits for an active cross-process owner. */
  readonly lockWaitMs?: number
  readonly schemaVersion?: number
}

const DEFAULT_SQLITE_BUSY_TIMEOUT_MS = 5_000
const DEFAULT_SESSION_LOCK_STALE_MS = 30_000
const DEFAULT_SESSION_LOCK_WAIT_MS = 10_000

function sqliteBusyTimeout(value: number | undefined): number {
  const timeout = value ?? DEFAULT_SQLITE_BUSY_TIMEOUT_MS
  if (!Number.isSafeInteger(timeout) || timeout < 0) {
    throw new RangeError('busyTimeoutMs must be a non-negative safe integer')
  }
  return timeout
}

function lockDuration(value: number | undefined, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? Math.trunc(value) : fallback
}

/**
 * Ordered, additive SQLite schema migrations for the sessions database.
 * Entry `i` upgrades the database from user_version `i` to `i + 1`; entry 0
 * therefore creates the v1 baseline schema. Never edit an applied entry —
 * append a new migration instead so existing databases upgrade in place.
 */
const SQLITE_SESSION_SCHEMA_MIGRATIONS: ReadonlyArray<(database: Database) => void> = [
  database => {
    database.run(`
      CREATE TABLE IF NOT EXISTS sessions (
        session_id TEXT PRIMARY KEY,
        workspace_id TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        agent_id TEXT,
        parent_session_id TEXT,
        schema_version INTEGER NOT NULL,
        metadata TEXT NOT NULL,
        record TEXT NOT NULL
      )
    `)
    database.run('CREATE INDEX IF NOT EXISTS sessions_workspace_updated ON sessions(workspace_id, updated_at DESC)')
    database.run('CREATE INDEX IF NOT EXISTS sessions_updated ON sessions(updated_at DESC)')
  },
]

/** Latest SQLite `user_version` applied to the sessions database on open. */
export const SQLITE_SESSION_SCHEMA_VERSION = SQLITE_SESSION_SCHEMA_MIGRATIONS.length

/**
 * Bun-native durable session store backed by SQLite and a coupled FTS index.
 *
 * Every row retains the full JSON-compatible session record so unknown fields
 * survive migrations, while indexed columns make listing and workspace scopes
 * inexpensive. Turns are indexed immediately on save for history search.
 */
export class SQLiteSessionStore implements SessionStore {
  readonly dbPath: string
  readonly schemaVersion: number
  private readonly database: Database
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
    this.database = new Database(this.dbPath)
    try {
      // Install the handler before WAL/schema initialization: opening another
      // store can itself require a write lock. SQLite still surfaces the error
      // once this bounded wait expires, so persistent lock failures stay visible.
      this.database.run(`PRAGMA busy_timeout = ${sqliteBusyTimeout(options.busyTimeoutMs)}`)
      this.database.run('PRAGMA journal_mode = WAL')
      this.applySchemaMigrations()
      // The index shares this connection so session row writes and turn
      // re-indexing commit inside one transaction.
      this.index = new SessionIndex({
        database: this.database,
        ...(options.embedder === undefined ? {} : { embedder: options.embedder }),
      })
    } catch (error) {
      this.database.close()
      throw error
    }
  }

  close(): void {
    this.index.close()
    this.database.close()
  }

  /**
   * Hold the cross-process store lock (`${dbPath}.lock`) while running one
   * read-modify-write cycle.
   *
   * `saveSession` is a whole-blob upsert, so SQLite locking alone only makes
   * it last-writer-wins: two processes interleaving load→mutate→save cycles
   * overwrite each other's turns with stale snapshots. The file lock
   * serializes the entire critical section across processes; `busy_timeout`
   * stays as the inner defense for raw statement contention.
   */
  async withWriteLock<T>(operation: () => Promise<T> | T): Promise<T> {
    if (this.lockPath === undefined) return await operation()
    return withFileLock(this.lockPath, async () => await operation(), {
      label: 'session store',
      staleMs: this.lockStaleMs,
      waitMs: this.lockWaitMs,
    })
  }

  /**
   * Load one session with any schema-skew write-back performed under the
   * cross-process store lock, so a migrating reader cannot interleave its
   * rewrite with another process's mutation cycle. Plain {@link loadSession}
   * keeps its synchronous contract for read-only callers.
   */
  async loadSessionExclusive(sessionId: string): Promise<SessionRecord | undefined> {
    return this.withWriteLock(() => this.loadSession(sessionId))
  }

  /**
   * Delete one session under the cross-process store lock. An unlocked delete
   * racing a mutator's whole-blob save resurrects the row the moment that
   * stale snapshot lands; under the shared lock the delete either precedes
   * the cycle (which then fails with "Session not found") or follows it.
   */
  async deleteSessionExclusive(sessionId: string): Promise<boolean> {
    return this.withWriteLock(() => this.deleteSession(sessionId))
  }

  deleteSession(sessionId: string): boolean {
    let deleted = 0
    this.index.transaction(() => {
      deleted = this.database.query('DELETE FROM sessions WHERE session_id = ?').run(sessionId).changes
      this.index.removeSession(sessionId)
    })
    return deleted > 0
  }

  listSessions(workspaceId?: string): string[] {
    const statement = workspaceId === undefined
      ? this.database.query('SELECT session_id FROM sessions ORDER BY updated_at DESC, session_id ASC')
      : this.database.query('SELECT session_id FROM sessions WHERE workspace_id = ? ORDER BY updated_at DESC, session_id ASC')
    const rows = (workspaceId === undefined ? statement.all() : statement.all(workspaceId)) as unknown as Array<{ session_id?: unknown }>
    return rows.flatMap(row => typeof row.session_id === 'string' ? [row.session_id] : [])
  }

  loadSession(sessionId: string): SessionRecord | undefined {
    const row = this.database.query('SELECT record FROM sessions WHERE session_id = ?').get(sessionId) as { record?: unknown } | null
    if (!row || typeof row.record !== 'string') return undefined
    const raw = parseSessionRecordText(row.record)
    const needsMigration = recordVersion(raw) < this.schemaVersion
    const record = this.migrateIfNeeded(raw)
    const session = SessionRecord.fromRecord(record)
    if (needsMigration) this.saveSession(session)
    return session
  }

  saveSession(session: SessionRecord): void {
    const record = session.toRecord()
    this.index.transaction(() => {
      this.database.query(`
        INSERT INTO sessions
          (session_id, workspace_id, created_at, updated_at, agent_id, parent_session_id, schema_version, metadata, record)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(session_id) DO UPDATE SET
          workspace_id = excluded.workspace_id,
          created_at = excluded.created_at,
          updated_at = excluded.updated_at,
          agent_id = excluded.agent_id,
          parent_session_id = excluded.parent_session_id,
          schema_version = excluded.schema_version,
          metadata = excluded.metadata,
          record = excluded.record
      `).run(
        session.sessionId,
        session.workspaceId,
        session.createdAt,
        session.updatedAt,
        session.agentId,
        session.parentSessionId,
        session.schemaVersion,
        JSON.stringify(session.metadata),
        JSON.stringify(record),
      )
      this.index.indexSessionIncremental(session)
    })
  }

  search(query: string, options: SearchOptions = {}): SearchHit[] {
    const indexed = this.index.search(query, options)
    if (indexed.length > 0 || query.trim().length === 0) return indexed
    return linearSessionSearch(this.listSessionRecords(), query, options)
  }

  listSessionRecords(workspaceId?: string): SessionRecord[] {
    return this.listSessions(workspaceId).flatMap(sessionId => {
      const session = this.tryLoadSession(sessionId)
      return session ? [session] : []
    })
  }

  rebuildSearchIndex(): number {
    let turns = 0
    for (const session of this.listSessionRecords()) turns += this.index.indexSession(session)
    return turns
  }

  /** Bulk-path load that skips (and reports) corrupt records instead of poisoning the whole batch. */
  private tryLoadSession(sessionId: string): SessionRecord | undefined {
    try {
      return this.loadSession(sessionId)
    } catch (error) {
      console.warn(`Skipping corrupt session record ${sessionId}:`, error)
      return undefined
    }
  }

  private migrateIfNeeded(record: SessionRecordData): SessionRecordData {
    const version = recordVersion(record)
    if (version >= this.schemaVersion) return record
    return migrateSessionRecord(record, this.schemaVersion)
  }

  /**
   * Bring the database up to {@link SQLITE_SESSION_SCHEMA_VERSION} by running
   * every migration newer than the stored `PRAGMA user_version`. Each applied
   * step is recorded so reopening the store is idempotent.
   */
  private applySchemaMigrations(): void {
    const row = this.database.query('PRAGMA user_version').get() as { user_version?: unknown } | null
    const current = typeof row?.user_version === 'number' && Number.isInteger(row.user_version) ? row.user_version : 0
    for (let version = current + 1; version <= SQLITE_SESSION_SCHEMA_MIGRATIONS.length; version += 1) {
      const migrate = SQLITE_SESSION_SCHEMA_MIGRATIONS[version - 1]
      if (migrate === undefined) continue
      this.database.transaction(() => migrate(this.database))()
      // PRAGMA assignments cannot be parameterized; the version is an
      // internal loop counter, never external input.
      this.database.run(`PRAGMA user_version = ${version}`)
    }
  }
}

const storeSessionLocks = new WeakMap<SessionStore, Map<string, Promise<void>>>()

/**
 * Durable stores that serialize whole read-modify-write cycles behind the
 * cross-process store lock. Structural rather than nominal so test doubles
 * and future stores can opt in without inheriting SQLite internals.
 */
export interface LockableSessionStore extends SessionStore {
  withWriteLock<T>(operation: () => Promise<T> | T): Promise<T>
}

export function isLockableSessionStore(store: SessionStore): store is LockableSessionStore {
  return typeof (store as Partial<LockableSessionStore>).withWriteLock === 'function'
}

/** Lifecycle helper that owns timestamps, identifiers, and durable mutations. */
export class SessionManager {
  /**
   * Per-store, per-session async mutex serializing load→mutate→save cycles.
   * Managers sharing a store also share this lock map, preventing one manager
   * from overwriting another manager's mutation from a stale snapshot.
   */
  private readonly sessionLocks: Map<string, Promise<void>>

  constructor(readonly store: SessionStore) {
    this.sessionLocks = storeSessionLocks.get(store) ?? new Map<string, Promise<void>>()
    storeSessionLocks.set(store, this.sessionLocks)
  }

  endSession(sessionId: string): Promise<void> {
    return this.mutateSession(sessionId, session => {
      session.updatedAt = timestamp()
      session.metadata.ended = true
    })
  }

  getSession(sessionId: string): SessionRecord | undefined {
    return this.store.loadSession(sessionId)
  }

  /**
   * Load through the cross-process store lock when the store supports it, so
   * a schema-skew write-back cannot interleave with another process's
   * mutation cycle. Intended caller wrapper for store.loadSessionExclusive.
   */
  async getSessionExclusive(sessionId: string): Promise<SessionRecord | undefined> {
    if (isLockableSessionStore(this.store)) return this.store.withWriteLock(() => this.store.loadSession(sessionId))
    return this.store.loadSession(sessionId)
  }

  listSessions(workspaceId?: string): string[] {
    return this.store.listSessions(workspaceId)
  }

  recordAgentTransition(sessionId: string, transition: AgentTransitionRecord): Promise<void> {
    return this.mutateSession(sessionId, session => {
      session.agentTransitions.push(transition)
      session.updatedAt = timestamp()
    })
  }

  recordTurn(sessionId: string, turn: TurnRecord): Promise<void> {
    return this.mutateSession(sessionId, session => {
      session.turns.push(turn)
      session.updatedAt = timestamp()
    })
  }

  startSession(options: StartSessionOptions = {}): SessionRecord {
    const now = timestamp()
    const session = new SessionRecord({
      sessionId: options.sessionId ?? compactUuid(),
      ...(options.workspaceId === undefined ? {} : { workspaceId: options.workspaceId }),
      ...(options.agentId === undefined ? {} : { agentId: options.agentId }),
      createdAt: now,
      updatedAt: now,
      metadata: { ...options.metadata },
    })
    this.store.saveSession(session)
    return session
  }

  /**
   * Create (or explicitly replace) a session under the cross-process store
   * lock, so an explicit-id start cannot interleave with another process's
   * mutation cycle or delete of the same id. The synchronous
   * {@link startSession} keeps its contract for callers that already hold the
   * lock or run against ephemeral stores.
   */
  async startSessionExclusive(options: StartSessionOptions = {}): Promise<SessionRecord> {
    if (!isLockableSessionStore(this.store)) return this.startSession(options)
    return this.store.withWriteLock(() => this.startSession(options))
  }

  private requiredSession(sessionId: string): SessionRecord {
    const session = this.store.loadSession(sessionId)
    if (!session) throw new Error(`Session not found: ${sessionId}`)
    return session
  }

  /**
   * Run one load→mutate→save cycle after every previously queued mutation
   * for the same session settles. The returned promise rejects when the
   * mutation fails, but the lock chain itself always releases so one failure
   * cannot block later writers.
   *
   * The per-store promise chain serializes managers sharing one store
   * instance; a durable store additionally holds an OS-level lock across the
   * whole critical section so separate processes cannot overwrite each
   * other's turns with stale whole-blob snapshots.
   */
  private mutateSession(sessionId: string, mutate: (session: SessionRecord) => void): Promise<void> {
    const previous = this.sessionLocks.get(sessionId) ?? Promise.resolve()
    let release = (): void => {}
    const current = new Promise<void>(resolve => {
      release = resolve
    })
    this.sessionLocks.set(sessionId, current)
    return previous.then(async () => {
      try {
        const cycle = (): void => {
          const session = this.requiredSession(sessionId)
          mutate(session)
          this.store.saveSession(session)
        }
        if (isLockableSessionStore(this.store)) await this.store.withWriteLock(cycle)
        else cycle()
      } finally {
        // Drain: only the chain tail removes the entry; a queued successor
        // that already replaced it keeps the lock alive.
        if (this.sessionLocks.get(sessionId) === current) this.sessionLocks.delete(sessionId)
        release()
      }
    })
  }
}

export interface StartSessionOptions {
  readonly agentId?: string | null
  readonly metadata?: Record<string, unknown>
  readonly sessionId?: string
  readonly workspaceId?: string | null
}

function compactUuid(): string {
  return randomUUID().replaceAll('-', '')
}

function parseSessionRecordText(text: string): SessionRecordData {
  const parsed = JSON.parse(text) as unknown
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    throw new Error('Stored session record must be a JSON object')
  }
  return parsed as SessionRecordData
}

function recordVersion(record: SessionRecordData): number {
  return typeof record.schema_version === 'number' && Number.isInteger(record.schema_version) && record.schema_version >= 1
    ? record.schema_version
    : 1
}

function safeSegment(value: string, field: string): string {
  if (value.length === 0 || value === '.' || value === '..' || value.includes('/') || value.includes('\\') || value.includes(sep)) {
    throw new Error(`${field} must be a single path segment`)
  }
  return value
}

function sessionIdsInDirectory(directory: string): string[] {
  if (!existsSync(directory) || !statSync(directory).isDirectory()) return []
  return readdirSync(directory, { withFileTypes: true }).flatMap(entry => {
    if (!entry.isFile() || !entry.name.endsWith('.json')) return []
    return [entry.name.slice(0, -'.json'.length)]
  })
}

function timestamp(): string {
  return new Date().toISOString()
}
