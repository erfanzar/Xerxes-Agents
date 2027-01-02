// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database, SQLQueryBindings, Statement } from 'bun:sqlite'
import { cursorScopeKey, encodeCursor, resolveClientCursor, type CursorScope } from './cursor.js'
import { HUB_LIMITS, HubProtocolError, isRecord, readId, readIdList, type HubActor, type HubEvent } from './protocol.js'
import { openHubDatabase } from './sqlite.js'

export type StoredHubEvent = Omit<HubEvent, 'cursor'>
export interface UpstreamEvent {
  readonly event_id: string; readonly sequence: number; readonly cursor: string; readonly type: string
  readonly payload: Readonly<Record<string, unknown>>; readonly session_id?: string; readonly occurred_at?: string; readonly actor?: HubActor
}
export interface UpstreamEventBatch {
  readonly stream_id: string; readonly events: readonly UpstreamEvent[]; readonly through_cursor: string; readonly through_sequence?: number
}
export interface UpstreamCursor { readonly runtime_id: string; readonly stream_id: string; readonly last_sequence: number; readonly last_cursor: string }
export interface HubEventInput {
  readonly event_id?: string; readonly workspace_id: string; readonly session_id?: string; readonly type: string
  readonly payload: Readonly<Record<string, unknown>>; readonly occurred_at?: string; readonly actor?: HubActor
}
export interface HubEventStoreOptions {
  readonly clock?: () => number
  readonly retention?: { readonly maxBytes: number; readonly maxAgeMs: number }
  readonly onObserverError?: (error: unknown) => void
}
export interface HubEventRead {
  readonly events: readonly HubEvent[]; readonly throughSequence: number; readonly watermark: number; readonly oldestSequence: number
  readonly bytes: number; readonly hasMore: boolean; readonly gap?: 'retention'
}
export interface HubEventReadWithJson extends HubEventRead { readonly eventJsons: readonly string[] }
export interface HubEventReverseRead {
  readonly events: readonly HubEvent[]; readonly before?: string; readonly hasMore: boolean; readonly retentionGap: boolean; readonly bytes: number
}
export class HubEventStoreError extends Error {
  readonly code = 'HUB_EVENT_STORE_UNAVAILABLE' as const
  constructor(operation: string, cause: unknown) { super(`Hub event store ${operation} failed`, { cause }); this.name = 'HubEventStoreError' }
}

interface EventRow {
  sequence: number; event_id: string; workspace_id: string; session_id: string | null
  type: string; payload: string; occurred_at: string; actor: string | null; bytes: number
}
interface TailEntry {
  readonly event: StoredHubEvent; readonly jsonPrefix: string | undefined; readonly bytes: number
  lastScopeKey?: string; lastCursor?: string; lastEvent?: HubEvent; lastEventJson?: string
}
interface PruneResult {
  readonly retainedBytes: number; readonly retainedAfter: number; readonly prunedThrough: number
  readonly retiredKeys: readonly [string, number][]; readonly minOccurredAt: string | null
}

const DEFAULT_RETENTION = { maxBytes: 256 * 1024 * 1024, maxAgeMs: 7 * 24 * 60 * 60 * 1000 }
const RETENTION_LOW_WATER = 0.9, TAIL_CAP = 2048, TAIL_TRIM_BATCH = 256, TAIL_MAX_JSON_BYTES = 65_536, CURSOR_OVERHEAD_BYTES = 12
/** Earlier versions copied the owner's private chat into this log. Those rows are never returned, and expire with the rest. */
const NOT_PRIVATE_CHAT = " AND type <> 'superagent_event'"
const STUB_ID_FIELDS = ['id', 'request_id', 'tool_call_id', 'session_id', 'job_id', 'event_type'] as const
const STUB_REQUEST_TYPES: ReadonlySet<string> = new Set(['approval_request', 'permission_request', 'question_request'])

export class HubEventStore {
  readonly streamId: string
  private readonly db: Database
  private readonly clock: () => number
  private readonly retention: { readonly maxBytes: number; readonly maxAgeMs: number }
  private readonly observers = new Set<(events: readonly StoredHubEvent[]) => void>()
  private readonly s: {
    getMeta: Statement<{ value: string }, [string]>
    setMeta: Statement<unknown, [string, string]>
    upsertMetaMax: Statement<unknown, [string, string]>
    insertEvent: Statement<unknown, (string | number | null)[]>
    getCursor: Statement<UpstreamCursor, [string]>
    upsertCursor: Statement<unknown, [string, string, number, string]>
    minSeq: Statement<{ sequence: number | null }, []>
    minOccurredAt: Statement<{ occurred_at: string | null }, []>
    expiredProbe: Statement<{ hit: number }, [string]>
    expiredMax: Statement<{ sequence: number | null }, [string]>
    retired: Statement<{ runtime_id: string; upstream_stream_id: string; sequence: number }, [number]>
    removedBytes: Statement<{ bytes: number }, [number]>
    deleteThrough: Statement<unknown, [number]>
    sizePage: Statement<{ sequence: number; bytes: number }, [number, number]>
    getBySeq: Statement<EventRow, [number]>
  }
  private readonly readStmtCache = new Map<string, Statement<EventRow, (string | number)[]>>()
  private readonly prunedByStream = new Map<string, number>()
  private readonly cursorsByRuntime = new Map<string, UpstreamCursor | null>()
  private tail: TailEntry[] = []
  private tailStartSeq: number
  private cachedWatermark: number
  private cachedRetainedAfter: number
  private cachedRetainedBytes: number
  private cachedOldest: number
  private oldestOccurredAt: string | null
  private closed = false

  constructor(path: string, private readonly options: HubEventStoreOptions = {}) {
    this.clock = options.clock ?? Date.now
    this.retention = options.retention ?? DEFAULT_RETENTION
    if (!Number.isFinite(this.retention.maxBytes) || this.retention.maxBytes < 0 || !Number.isFinite(this.retention.maxAgeMs) || this.retention.maxAgeMs < 0) {
      throw new RangeError('retention quotas must be finite non-negative numbers')
    }
    let database: Database | undefined
    try {
      database = openHubDatabase(path)
      this.db = database
      this.db.exec(`
        CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS upstream_cursors (runtime_id TEXT PRIMARY KEY, stream_id TEXT NOT NULL, last_sequence INTEGER NOT NULL, last_cursor TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS events (
          sequence INTEGER PRIMARY KEY, event_id TEXT NOT NULL UNIQUE, runtime_id TEXT, upstream_stream_id TEXT, upstream_sequence INTEGER,
          workspace_id TEXT NOT NULL, session_id TEXT, type TEXT NOT NULL, payload TEXT NOT NULL, occurred_at TEXT NOT NULL, actor TEXT, bytes INTEGER NOT NULL,
          UNIQUE(runtime_id, upstream_stream_id, upstream_sequence)
        );
        CREATE INDEX IF NOT EXISTS events_workspace_sequence ON events(workspace_id, sequence);
        CREATE INDEX IF NOT EXISTS events_workspace_session_metadata ON events(workspace_id, session_id, sequence, event_id, type, occurred_at, bytes);
        CREATE INDEX IF NOT EXISTS events_occurred_at ON events(occurred_at);
      `)
      this.db.transaction(() => {
        const init = this.db.query('INSERT OR IGNORE INTO meta (key, value) VALUES (?, ?)')
        init.run('stream_id', crypto.randomUUID()); init.run('watermark', '0'); init.run('retained_after', '0')
        this.db.query("INSERT OR IGNORE INTO meta (key, value) SELECT 'retained_bytes', CAST(COALESCE(SUM(bytes), 0) AS TEXT) FROM events").run()
      })()
      const q = <R, P extends SQLQueryBindings[]>(sql: string) => this.db.query<R, P>(sql)
      this.s = {
        getMeta: q('SELECT value FROM meta WHERE key = ?'),
        setMeta: q('UPDATE meta SET value = ? WHERE key = ?'),
        upsertMetaMax: q('INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = CAST(MAX(CAST(value AS INTEGER), CAST(excluded.value AS INTEGER)) AS TEXT)'),
        insertEvent: q('INSERT INTO events (sequence, event_id, runtime_id, upstream_stream_id, upstream_sequence, workspace_id, session_id, type, payload, occurred_at, actor, bytes) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(event_id) DO NOTHING ON CONFLICT(runtime_id, upstream_stream_id, upstream_sequence) DO NOTHING'),
        getCursor: q('SELECT * FROM upstream_cursors WHERE runtime_id = ?'),
        upsertCursor: q('INSERT INTO upstream_cursors (runtime_id, stream_id, last_sequence, last_cursor) VALUES (?, ?, ?, ?) ON CONFLICT(runtime_id) DO UPDATE SET stream_id = excluded.stream_id, last_sequence = excluded.last_sequence, last_cursor = excluded.last_cursor'),
        minSeq: q('SELECT MIN(sequence) AS sequence FROM events'),
        minOccurredAt: q('SELECT MIN(occurred_at) AS occurred_at FROM events'),
        expiredProbe: q('SELECT 1 AS hit FROM events INDEXED BY events_occurred_at WHERE occurred_at < ? LIMIT 1'),
        expiredMax: q('SELECT MAX(sequence) AS sequence FROM events INDEXED BY events_occurred_at WHERE occurred_at < ?'),
        retired: q('SELECT runtime_id, upstream_stream_id, MAX(upstream_sequence) AS sequence FROM events WHERE sequence <= ? AND runtime_id IS NOT NULL GROUP BY runtime_id, upstream_stream_id'),
        removedBytes: q('SELECT COALESCE(SUM(bytes), 0) AS bytes FROM events WHERE sequence <= ?'),
        deleteThrough: q('DELETE FROM events WHERE sequence <= ?'),
        sizePage: q('SELECT sequence, bytes FROM events WHERE sequence > ? ORDER BY sequence LIMIT ?'),
        getBySeq: q('SELECT * FROM events WHERE sequence = ?'),
      }
      this.streamId = this.meta('stream_id')
      this.cachedWatermark = Number(this.meta('watermark'))
      this.cachedRetainedAfter = Number(this.meta('retained_after'))
      this.cachedRetainedBytes = Number(this.meta('retained_bytes'))
      this.cachedOldest = this.s.minSeq.get()?.sequence ?? this.cachedWatermark + 1
      this.oldestOccurredAt = this.s.minOccurredAt.get()?.occurred_at ?? null
      this.tailStartSeq = this.cachedWatermark + 1
    } catch (cause) { database?.close(); throw new HubEventStoreError('open', cause) }
  }

  ingest(runtimeId: string, workspaceId: string, batch: UpstreamEventBatch): { readonly events: readonly StoredHubEvent[]; readonly duplicates: number } {
    readId(runtimeId, 'runtimeId'); readId(workspaceId, 'workspaceId'); readId(batch.stream_id, 'stream_id')
    if (typeof batch.through_cursor !== 'string' || !batch.through_cursor) throw new HubProtocolError('invalid_request', 'through_cursor is required')
    let prevSeq = -1
    for (const ev of batch.events) {
      nonnegativeSequence(ev.sequence)
      if (ev.sequence < prevSeq) throw new HubProtocolError('invalid_request', 'upstream events must be non-decreasing')
      prevSeq = ev.sequence
    }
    if (batch.through_sequence !== undefined) {
      nonnegativeSequence(batch.through_sequence)
      if (batch.through_sequence < prevSeq) throw new HubProtocolError('invalid_request', 'through_sequence precedes the batch')
    }
    const staged = this.persist('ingest', () => this.db.transaction(() => {
      const prev = this.cursorRow(runtimeId), sameStream = prev?.stream_id === batch.stream_id
      const prunedThrough = this.prunedThroughFor(runtimeId, batch.stream_id)
      const entries: TailEntry[] = [], events: StoredHubEvent[] = []
      let duplicates = 0, nextWatermark = this.cachedWatermark, nextBytes = this.cachedRetainedBytes, minOccurred = this.oldestOccurredAt
      for (const up of batch.events) {
        if (up.sequence <= prunedThrough) { duplicates += 1; continue }
        const ins = this.insertRow({ ...up, workspace_id: workspaceId }, nextWatermark + 1, runtimeId, batch.stream_id, up.sequence)
        if (ins) {
          nextWatermark = ins.event.sequence; nextBytes += ins.bytes
          if (minOccurred === null || ins.event.occurred_at < minOccurred) minOccurred = ins.event.occurred_at
          entries.push(ins); events.push(ins.event)
        } else duplicates += 1
      }
      if (entries.length > 0) { this.s.setMeta.run(String(nextWatermark), 'watermark'); this.s.setMeta.run(String(nextBytes), 'retained_bytes') }
      const lastSeq = batch.through_sequence ?? batch.events.at(-1)?.sequence ?? (sameStream ? prev.last_sequence : 0)
      let nextCursor: UpstreamCursor | undefined
      if (!sameStream || lastSeq >= prev.last_sequence) {
        this.s.upsertCursor.run(runtimeId, batch.stream_id, lastSeq, batch.through_cursor)
        nextCursor = { runtime_id: runtimeId, stream_id: batch.stream_id, last_sequence: lastSeq, last_cursor: batch.through_cursor }
      }
      return { entries, events, duplicates, nextWatermark, nextCursor, pruned: this.pruneRowsTx(nextBytes, this.cachedRetainedAfter, minOccurred) }
    })())
    this.commitMemory(staged.entries, staged.nextWatermark, staged.pruned, runtimeId, staged.nextCursor)
    this.notify(staged.events)
    return { events: staged.events, duplicates: staged.duplicates }
  }

  append(input: HubEventInput): StoredHubEvent {
    if (input.type === 'hub.presence') throw new HubProtocolError('invalid_request', 'presence is ephemeral and must not be journaled')
    const staged = this.persist('append', () => this.db.transaction(() => {
      const nextWatermark = this.cachedWatermark + 1
      const ins = this.insertRow(input, nextWatermark, null, null, null)
      if (!ins) throw new HubProtocolError('conflict', 'event_id is already stored')
      const nextBytes = this.cachedRetainedBytes + ins.bytes
      const minOccurred = this.oldestOccurredAt === null || ins.event.occurred_at < this.oldestOccurredAt ? ins.event.occurred_at : this.oldestOccurredAt
      this.s.setMeta.run(String(nextWatermark), 'watermark'); this.s.setMeta.run(String(nextBytes), 'retained_bytes')
      return { ins, nextWatermark, pruned: this.pruneRowsTx(nextBytes, this.cachedRetainedAfter, minOccurred) }
    })())
    this.commitMemory([staged.ins], staged.nextWatermark, staged.pruned)
    this.notify([staged.ins.event])
    return staged.ins.event
  }

  read(afterSequence: number, filter: CursorScope, limit: number = HUB_LIMITS.maxBatchEvents, maxBytes: number = HUB_LIMITS.normalFrameBytes, throughSequence?: number): HubEventRead {
    return this.readInternal(afterSequence, filter, limit, maxBytes, throughSequence, false)
  }

  readWithJson(afterSequence: number, filter: CursorScope, limit: number = HUB_LIMITS.maxBatchEvents, maxBytes: number = HUB_LIMITS.normalFrameBytes, throughSequence?: number, knownScopeKey?: string): HubEventReadWithJson {
    return this.readInternal(afterSequence, filter, limit, maxBytes, throughSequence, true, knownScopeKey) as HubEventReadWithJson
  }

  private readInternal(
    afterSequence: number, filter: CursorScope, limit: number, maxBytes: number,
    throughSequence: number | undefined, includeJson: boolean, knownScopeKey?: string,
  ): HubEventRead | HubEventReadWithJson {
    nonnegativeSequence(afterSequence)
    const workspaceIds = knownScopeKey !== undefined ? filter.workspaceIds : readIdList(filter.workspaceIds, 'workspaceIds', { required: true })
    const sessionIds = knownScopeKey !== undefined ? filter.sessionIds : (filter.sessionIds === undefined ? undefined : readIdList(filter.sessionIds, 'sessionIds'))
    if (!Number.isSafeInteger(limit) || limit < 1 || limit > HUB_LIMITS.maxBatchEvents) throw new HubProtocolError('invalid_request', 'invalid event limit')
    if (!Number.isSafeInteger(maxBytes) || maxBytes < 2 || maxBytes > HUB_LIMITS.maxFrameBytes) throw new HubProtocolError('invalid_request', 'invalid event byte limit')
    if (throughSequence !== undefined) nonnegativeSequence(throughSequence)
    return this.persist('read', () => {
      const watermark = Math.min(this.cachedWatermark, throughSequence ?? Number.MAX_SAFE_INTEGER), oldestSequence = this.cachedOldest
      const finish = (events: HubEvent[], eventJsons: string[], throughSeq: number, bytes: number, hasMore: boolean, gap?: 'retention'): HubEventRead | HubEventReadWithJson => {
        const res: HubEventRead = { events, throughSequence: throughSeq, watermark, oldestSequence, bytes, hasMore, ...(gap ? { gap } : {}) }
        return includeJson ? { ...res, eventJsons } : res
      }
      if (afterSequence < oldestSequence - 1) return finish([], [], afterSequence, 2, false, 'retention')
      const scopeKey = knownScopeKey ?? cursorScopeKey(filter)
      if (workspaceIds.length === 0 || sessionIds?.length === 0 || afterSequence >= watermark) return finish([], [], Math.max(afterSequence, watermark), 2, false)
      const events: HubEvent[] = [], eventJsons: string[] = []
      let bytes = 2, hasMore = false
      const pushEvent = (event: HubEvent, eventBytes: number, jsonText: string | undefined): boolean => {
        if (eventBytes + 2 > maxBytes) throw new HubProtocolError('frame_too_large', 'event metadata cannot fit the requested byte limit')
        const nextBytes = bytes + eventBytes + (events.length === 0 ? 0 : 1)
        if (nextBytes > maxBytes) return false
        events.push(event); if (includeJson) eventJsons.push(jsonText!); bytes = nextBytes; return true
      }
      if (afterSequence >= this.tailStartSeq - 1) {
        const onlyWs = workspaceIds.length === 1 ? workspaceIds[0]! : undefined, wsSet = onlyWs === undefined ? new Set(workspaceIds) : undefined
        const onlySess = sessionIds !== undefined && sessionIds.length === 1 ? sessionIds[0]! : undefined
        const sessSet = sessionIds !== undefined && onlySess === undefined ? new Set(sessionIds) : undefined
        for (let idx = this.lowerBoundTail(afterSequence + 1); idx < this.tail.length; idx += 1) {
          const e = this.tail[idx]!, seq = e.event.sequence
          if (seq > watermark) break
          if (onlyWs !== undefined ? e.event.workspace_id !== onlyWs : !wsSet!.has(e.event.workspace_id)) continue
          if (onlySess !== undefined ? e.event.session_id !== onlySess : sessSet !== undefined && (e.event.session_id === undefined || !sessSet.has(e.event.session_id))) continue
          if (events.length === limit) { hasMore = true; break }
          const hit = e.lastScopeKey === scopeKey && e.lastCursor !== undefined
          const cursor = hit ? e.lastCursor! : encodeCursor({ streamId: this.streamId, sequence: seq, scopeKey })
          const origBytes = e.bytes + CURSOR_OVERHEAD_BYTES + cursor.length
          let event: HubEvent, evBytes: number, jsonText: string | undefined
          if (origBytes + 2 > maxBytes || origBytes > HUB_LIMITS.maxFrameBytes) {
            event = { ...e.event, payload: truncatedPayload(e.event.type, e.event.payload, origBytes), cursor }
            jsonText = JSON.stringify(event); evBytes = Buffer.byteLength(jsonText)
          } else {
            evBytes = origBytes
            if (hit && e.lastEvent !== undefined) {
              event = e.lastEvent
              if (includeJson) jsonText = e.lastEventJson ?? (e.lastEventJson = e.jsonPrefix !== undefined ? `${e.jsonPrefix},"cursor":"${cursor}"}` : JSON.stringify(event))
            } else {
              event = { ...e.event, cursor }; e.lastScopeKey = scopeKey; e.lastCursor = cursor; e.lastEvent = event
              if (includeJson) e.lastEventJson = jsonText = e.jsonPrefix !== undefined ? `${e.jsonPrefix},"cursor":"${cursor}"}` : JSON.stringify(event)
              else delete e.lastEventJson
            }
          }
          if (!pushEvent(event, evBytes, jsonText)) { hasMore = true; break }
        }
      } else {
        const rows = this.cachedReadStatement(workspaceIds.length, sessionIds?.length ?? -1).all(afterSequence, watermark, ...workspaceIds, ...(sessionIds ?? []), limit + 1)
        let consumed = 0
        for (const row of rows.slice(0, limit)) {
          const cursor = encodeCursor({ streamId: this.streamId, sequence: row.sequence, scopeKey }), stored = fromRow(row)
          const origBytes = row.bytes + CURSOR_OVERHEAD_BYTES + cursor.length
          let event: HubEvent, evBytes: number, jsonText: string | undefined
          if (origBytes + 2 > maxBytes || origBytes > HUB_LIMITS.maxFrameBytes) {
            event = { ...stored, payload: truncatedPayload(stored.type, stored.payload, origBytes), cursor }
            jsonText = JSON.stringify(event); evBytes = Buffer.byteLength(jsonText)
          } else {
            event = { ...stored, cursor }; evBytes = origBytes
            if (includeJson) jsonText = `${buildStoredJsonPrefix(stored.event_id, stored.sequence, stored.workspace_id, stored.type, row.payload, stored.occurred_at, stored.session_id, row.actor)},"cursor":"${cursor}"}`
          }
          if (!pushEvent(event, evBytes, jsonText)) break
          consumed += 1
        }
        hasMore = rows.length > consumed
      }
      return finish(events, eventJsons, hasMore ? events.at(-1)!.sequence : Math.max(afterSequence, watermark), bytes, hasMore)
    })
  }

  readLatest(before: string | undefined, filter: CursorScope, limit = 100, maxBytes = 48 * 1024): HubEventReverseRead {
    const workspaceIds = readIdList(filter.workspaceIds, 'workspaceIds', { required: true })
    const sessionIds = filter.sessionIds === undefined ? undefined : readIdList(filter.sessionIds, 'sessionIds')
    if (!Number.isSafeInteger(limit) || limit < 1 || limit > 100) throw new HubProtocolError('invalid_request', 'invalid reverse event limit')
    if (!Number.isSafeInteger(maxBytes) || maxBytes < 2 || maxBytes > HUB_LIMITS.normalFrameBytes) throw new HubProtocolError('invalid_request', 'invalid reverse event byte limit')
    return this.persist('read latest', () => {
      const scopeKey = `reverse:${cursorScopeKey(filter)}`
      const cursor = resolveClientCursor(before, { streamId: this.streamId, scopeKey })
      if (cursor.kind === 'stream_replaced') throw new HubProtocolError('invalid_request', 'journal cursor stream was replaced; restart without before')
      const watermark = this.cachedWatermark, position = cursor.kind === 'start' ? watermark + 1 : cursor.sequence
      if (position > watermark + 1) throw new HubProtocolError('invalid_request', 'journal cursor exceeds the stream')
      const retentionGap = this.cachedRetainedAfter > 0
      if (cursor.kind === 'after' && retentionGap && position <= this.cachedOldest) throw new HubProtocolError('invalid_request', 'journal cursor is outside retained history (retention)')
      const events: HubEvent[] = []
      let bytes = 2, hasMore = false
      if (workspaceIds.length !== 0 && sessionIds?.length !== 0) {
        const wsSql = workspaceIds.map(() => '?').join(','), sessSql = sessionIds === undefined ? '' : ` AND session_id IN (${sessionIds.map(() => '?').join(',')})`
        const stmt = this.db.prepare<Omit<EventRow, 'payload' | 'actor'>, (string | number)[]>(
          `SELECT sequence, event_id, workspace_id, session_id, type, occurred_at, bytes FROM events INDEXED BY events_workspace_session_metadata WHERE sequence < ? AND workspace_id IN (${wsSql})${sessSql}${NOT_PRIVATE_CHAT} ORDER BY sequence DESC LIMIT ?`,
        )
        try {
          for (const meta of stmt.iterate(position, ...workspaceIds, ...(sessionIds ?? []), limit + 1)) {
            if (events.length === limit) { hasMore = true; break }
            const row = meta.bytes > maxBytes ? { ...meta, payload: '{}', actor: null } : this.s.getBySeq.get(meta.sequence)
            if (row === null) throw new HubEventStoreError('read latest record disappeared', undefined)
            const encCursor = encodeCursor({ streamId: this.streamId, sequence: row.sequence, scopeKey })
            let event: HubEvent = { ...fromRow(row), cursor: encCursor }, evBytes = row.bytes + CURSOR_OVERHEAD_BYTES + encCursor.length
            if (row.bytes > maxBytes || evBytes + 2 > maxBytes) { event = { ...event, payload: { truncated: true, original_bytes: row.bytes } }; evBytes = Buffer.byteLength(JSON.stringify(event)) }
            if (evBytes + 2 > maxBytes) throw new HubProtocolError('frame_too_large', 'event metadata cannot fit the requested byte limit')
            const nextBytes = bytes + evBytes + (events.length === 0 ? 0 : 1)
            if (nextBytes > maxBytes) { hasMore = true; break }
            events.push(event); bytes = nextBytes
          }
        } finally { stmt.finalize() }
      }
      const next = events.at(-1)?.sequence
      return { events: events.reverse(), hasMore, retentionGap, bytes, ...(hasMore && next !== undefined ? { before: encodeCursor({ streamId: this.streamId, sequence: next, scopeKey }) } : {}) }
    })
  }

  watermark(): number { return this.persist('watermark', () => this.cachedWatermark) }
  oldestSequence(): number { return this.persist('oldest sequence', () => this.cachedOldest) }
  upstreamCursor(runtimeId: string): UpstreamCursor | undefined { return this.persist('upstream cursor', () => this.cursorRow(runtimeId) ?? undefined) }
  prune(): void { this.commitMemory([], this.cachedWatermark, this.persist('prune', () => this.db.transaction(() => this.pruneRowsTx(this.cachedRetainedBytes, this.cachedRetainedAfter, this.oldestOccurredAt))())) }
  onEvents(observer: (events: readonly StoredHubEvent[]) => void): () => void { this.observers.add(observer); return () => { this.observers.delete(observer) } }

  close(): void {
    if (this.closed) return
    this.db.close(); this.closed = true; this.observers.clear(); this.tail.length = 0
    this.readStmtCache.clear(); this.prunedByStream.clear(); this.cursorsByRuntime.clear()
  }

  private meta(key: string): string {
    const row = this.s.getMeta.get(key)
    if (!row) throw new Error(`missing Hub event-store metadata: ${key}`)
    return row.value
  }

  private cursorRow(runtimeId: string): UpstreamCursor | null {
    const cached = this.cursorsByRuntime.get(runtimeId)
    if (cached !== undefined) return cached
    const row = this.s.getCursor.get(runtimeId)
    this.cursorsByRuntime.set(runtimeId, row); return row
  }

  private prunedThroughFor(runtimeId: string, streamId: string): number {
    const key = prunedKey(runtimeId, streamId), cached = this.prunedByStream.get(key)
    if (cached !== undefined) return cached
    const row = this.s.getMeta.get(key), value = row === null ? -1 : Number(row.value)
    this.prunedByStream.set(key, value); return value
  }

  private cachedReadStatement(wsCount: number, sessCount: number): Statement<EventRow, (string | number)[]> {
    const key = `${wsCount}:${sessCount}`
    let stmt = this.readStmtCache.get(key)
    if (stmt !== undefined) return stmt
    const wsSql = Array.from({ length: wsCount }, () => '?').join(',')
    const sessSql = sessCount < 0 ? '' : ` AND session_id IN (${Array.from({ length: sessCount }, () => '?').join(',')})`
    stmt = this.db.query<EventRow, (string | number)[]>(`SELECT * FROM events WHERE sequence > ? AND sequence <= ? AND workspace_id IN (${wsSql})${sessSql}${NOT_PRIVATE_CHAT} ORDER BY sequence LIMIT ?`)
    if (this.readStmtCache.size >= 32) this.readStmtCache.delete(this.readStmtCache.keys().next().value!)
    this.readStmtCache.set(key, stmt); return stmt
  }

  private lowerBoundTail(targetSeq: number): number {
    let lo = 0, hi = this.tail.length
    while (lo < hi) { const mid = (lo + hi) >>> 1; if (this.tail[mid]!.event.sequence < targetSeq) lo = mid + 1; else hi = mid }
    return lo
  }

  private insertRow(input: HubEventInput, sequence: number, runtimeId: string | null, streamId: string | null, upstreamSequence: number | null): TailEntry | undefined {
    const eventId = readId(input.event_id ?? crypto.randomUUID(), 'event_id')
    readId(input.workspace_id, 'workspace_id')
    if (input.session_id !== undefined) readId(input.session_id, 'session_id')
    readId(input.type, 'type')
    if (input.type === 'hub.presence') throw new HubProtocolError('invalid_request', 'presence is ephemeral and must not be journaled')
    if (!isRecord(input.payload)) throw new HubProtocolError('invalid_request', 'event payload must be an object')
    const time = input.occurred_at === undefined ? this.clock() : Date.parse(input.occurred_at)
    if (!Number.isFinite(time)) throw new HubProtocolError('invalid_request', 'event occurred_at must be a timestamp')
    nonnegativeSequence(sequence)
    const occurredAt = new Date(time).toISOString(), payloadJson = JSON.stringify(input.payload)
    const actorJson = input.actor === undefined ? null : JSON.stringify(input.actor)
    const prefix = buildStoredJsonPrefix(eventId, sequence, input.workspace_id, input.type, payloadJson, occurredAt, input.session_id, actorJson)
    const bytes = Buffer.byteLength(prefix) + 1
    if (this.s.insertEvent.run(sequence, eventId, runtimeId, streamId, upstreamSequence, input.workspace_id, input.session_id ?? null, input.type, payloadJson, occurredAt, actorJson, bytes).changes === 0) return undefined
    const event: StoredHubEvent = {
      event_id: eventId, sequence, workspace_id: input.workspace_id, type: input.type,
      payload: JSON.parse(payloadJson) as Record<string, unknown>, occurred_at: occurredAt,
      ...(input.session_id === undefined ? {} : { session_id: input.session_id }),
      ...(actorJson === null ? {} : { actor: JSON.parse(actorJson) as HubActor }),
    }
    return { event, jsonPrefix: bytes <= TAIL_MAX_JSON_BYTES ? prefix : undefined, bytes }
  }

  private pruneRowsTx(retainedBytes: number, retainedAfter: number, minOccurredAt: string | null): PruneResult {
    const cutoff = new Date(this.clock() - this.retention.maxAgeMs).toISOString()
    const age = minOccurredAt !== null && minOccurredAt < cutoff && this.s.expiredProbe.get(cutoff) !== null ? (this.s.expiredMax.get(cutoff)?.sequence ?? 0) : 0
    const size = retainedBytes <= this.retention.maxBytes ? 0 : this.sizeFloor(retainedBytes - Math.floor(this.retention.maxBytes * RETENTION_LOW_WATER))
    const through = Math.max(age, size)
    if (through === 0) return { retainedBytes, retainedAfter, prunedThrough: 0, retiredKeys: [], minOccurredAt }
    const retiredKeys: [string, number][] = []
    for (const row of this.s.retired.all(through)) {
      const key = prunedKey(row.runtime_id, row.upstream_stream_id)
      this.s.upsertMetaMax.run(key, String(row.sequence)); retiredKeys.push([key, row.sequence])
    }
    const removedBytes = this.s.removedBytes.get(through)!.bytes
    this.s.deleteThrough.run(through)
    const nextRetainedAfter = Math.max(through, retainedAfter), nextRetainedBytes = retainedBytes - removedBytes
    this.s.setMeta.run(String(nextRetainedAfter), 'retained_after'); this.s.setMeta.run(String(nextRetainedBytes), 'retained_bytes')
    return { retainedBytes: nextRetainedBytes, retainedAfter: nextRetainedAfter, prunedThrough: through, retiredKeys, minOccurredAt: this.s.minOccurredAt.get()?.occurred_at ?? null }
  }

  private commitMemory(entries: readonly TailEntry[], nextWatermark: number, pruned: PruneResult, runtimeId?: string, nextCursor?: UpstreamCursor): void {
    this.cachedWatermark = nextWatermark; this.cachedRetainedBytes = pruned.retainedBytes
    this.cachedRetainedAfter = pruned.retainedAfter; this.oldestOccurredAt = pruned.minOccurredAt
    if (runtimeId !== undefined && nextCursor !== undefined) this.cursorsByRuntime.set(runtimeId, nextCursor)
    for (const [key, seq] of pruned.retiredKeys) this.prunedByStream.set(key, Math.max(seq, this.prunedByStream.get(key) ?? -1))
    for (const entry of entries) this.tail.push(entry)
    if (pruned.prunedThrough > 0) {
      let drop = 0
      while (drop < this.tail.length && this.tail[drop]!.event.sequence <= pruned.prunedThrough) drop += 1
      if (drop > 0) this.tail.splice(0, drop)
      this.cachedOldest = this.s.minSeq.get()?.sequence ?? this.cachedWatermark + 1
      if (this.tail.length === 0) this.tailStartSeq = this.cachedWatermark + 1
      else if (this.tailStartSeq <= pruned.prunedThrough) this.tailStartSeq = this.tail[0]!.event.sequence
    } else if (entries.length > 0 && this.cachedOldest > this.cachedWatermark) {
      this.cachedOldest = entries[0]!.event.sequence
    }
    if (this.tail.length > TAIL_CAP + TAIL_TRIM_BATCH) {
      this.tail.splice(0, this.tail.length - TAIL_CAP)
      this.tailStartSeq = this.tail[0]!.event.sequence
    }
  }

  private sizeFloor(excess: number): number {
    let through = 0, freed = 0
    for (;;) {
      const rows = this.s.sizePage.all(through, 1024)
      if (rows.length === 0) return through
      for (const row of rows) { freed += row.bytes; through = row.sequence; if (freed >= excess) return through }
    }
  }

  private persist<T>(operation: string, run: () => T): T {
    try { if (this.closed) throw new Error('store is closed'); return run() }
    catch (cause) { if (cause instanceof HubProtocolError || cause instanceof HubEventStoreError) throw cause; throw new HubEventStoreError(operation, cause) }
  }

  private notify(events: readonly StoredHubEvent[]): void {
    if (events.length === 0) return
    for (const observer of this.observers) {
      try { observer(events) } catch (error) {
        try { if (this.options.onObserverError) this.options.onObserverError(error); else console.error('Hub event-store observer failed after commit', error) }
        catch (reportError) { console.error('Hub event-store observer error reporter failed', reportError) }
      }
    }
  }
}

function buildStoredJsonPrefix(
  eventId: string, sequence: number, workspaceId: string, type: string, payloadJson: string,
  occurredAt: string, sessionId: string | undefined, actorJson: string | null,
): string {
  return `{"event_id":${JSON.stringify(eventId)},"sequence":${sequence},"workspace_id":${JSON.stringify(workspaceId)},"type":${JSON.stringify(type)},"payload":${payloadJson},"occurred_at":${JSON.stringify(occurredAt)}`
    + (sessionId === undefined ? '' : `,"session_id":${JSON.stringify(sessionId)}`) + (actorJson === null ? '' : `,"actor":${actorJson}`)
}

const prunedKey = (runtimeId: string, streamId: string): string => `pruned_upstream:${JSON.stringify([runtimeId, streamId])}`
function nonnegativeSequence(value: number): void {
  if (!Number.isSafeInteger(value) || value < 0) throw new HubProtocolError('invalid_request', 'sequence must be a non-negative safe integer')
}

function stubFields(type: string, payload: Readonly<Record<string, unknown>>): Record<string, unknown> {
  const stub: Record<string, unknown> = {}
  for (const field of STUB_ID_FIELDS) {
    const v = payload[field]
    if (typeof v === 'string' && v !== '' && v.length <= HUB_LIMITS.maxIdLength) stub[field] = v
  }
  if (STUB_REQUEST_TYPES.has(type)) { stub.redacted = true; stub.details_hidden = true; if (type === 'question_request') stub.questions = [] }
  return stub
}

export function truncatedPayload(type: string, payload: Readonly<Record<string, unknown>>, originalBytes: number): Record<string, unknown> {
  const stub: Record<string, unknown> = { ...stubFields(type, payload), truncated: true, original_bytes: originalBytes }
  if (type === 'cron_event' && typeof payload.event_type === 'string' && isRecord(payload.payload)) stub.payload = { ...stubFields(payload.event_type, payload.payload), truncated: true }
  return stub
}

const fromRow = (row: EventRow): StoredHubEvent => ({
  event_id: row.event_id, sequence: row.sequence, workspace_id: row.workspace_id, type: row.type,
  payload: JSON.parse(row.payload) as Record<string, unknown>, occurred_at: row.occurred_at,
  ...(row.session_id === null ? {} : { session_id: row.session_id }),
  ...(row.actor === null ? {} : { actor: JSON.parse(row.actor) as HubActor }),
})
