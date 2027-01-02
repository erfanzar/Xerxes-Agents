// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto'
import type { Database, Statement } from 'bun:sqlite'

import { AGENT_SCOPE_CEILING, effectiveScopes, type AccessTarget, type HubGrant, type HubPrincipal, type HubScope } from '../../security/principal.js'
import type { HubIdentityPort } from '../identityPort.js'
import { HubProtocolError } from '../protocol.js'
import type { SupervisorReply } from '../voice/supervisorBridge.js'
import { SUPERVISOR_DISPLAY_NAME, SUPERVISOR_PRINCIPAL_ID } from './audit.js'

export type UserPrincipal = Extract<HubPrincipal, { readonly kind: 'user' }>
export type ThreadKind = 'shared' | 'private'
export type MessageRole = 'user' | 'xerxes' | 'system'
export type MessageSource = 'text' | 'voice'

export const SHARED_THREAD_ID = 'shared'
export const MAX_MESSAGE_CHARS = 32_000
export const AUTOPILOT_THREAD_PREFIX = 'autopilot-'
export const DOT_THREAD_PREFIX = 'dot:'

export const autopilotThreadId = (ownerId: string): string => `${AUTOPILOT_THREAD_PREFIX}${ownerId}`
export const isSupervisorThreadId = (id: string): boolean =>
  id === SHARED_THREAD_ID || id.startsWith('private-') || id.startsWith(AUTOPILOT_THREAD_PREFIX) || id.startsWith(DOT_THREAD_PREFIX)

export function delegatedScopes(principal: UserPrincipal, grants: readonly HubGrant[], target: AccessTarget, now: number): ReadonlySet<HubScope> {
  const scopes = new Set<HubScope>()
  for (const scope of effectiveScopes(principal, grants, target, now)) if (AGENT_SCOPE_CEILING.has(scope)) scopes.add(scope)
  return scopes
}

export interface ThreadRecord { readonly id: string; readonly kind: ThreadKind; readonly ownerId?: string; readonly title: string; readonly createdAt: number }
export interface ThreadMessage {
  readonly seq: number; readonly id: string; readonly threadId: string; readonly role: MessageRole; readonly text: string; readonly at: string
  readonly authorId?: string; readonly authorName?: string; readonly deviceId?: string; readonly source: MessageSource
  readonly clientMessageId?: string; readonly causalMessageId?: string; readonly audience?: readonly string[]; readonly origin?: 'wake'
}
export interface ThreadParticipant { readonly id: string; readonly displayName: string; readonly hubOwner: boolean; readonly lastSeenAt: number }
export interface SupervisorStepRecord {
  readonly id: string; readonly turnId: string; readonly kind: 'say' | 'tool'; readonly text: string
  readonly tool?: string; readonly state: 'running' | 'done' | 'error'; readonly at: string
}
export type SupervisorStepDraft = Omit<SupervisorStepRecord, 'turnId' | 'at'>
export type SupervisorEventType = 'supervisor.thread_event' | 'supervisor.confirmation'
export interface SupervisorEventSink { send(principalIds: readonly string[], type: SupervisorEventType, payload: Readonly<Record<string, unknown>>): void }
export interface ScopeReader { scopes(target: AccessTarget): ReadonlySet<HubScope>; canRead(target: AccessTarget): boolean }

export interface SupervisorThreadsOptions {
  readonly db: Database
  readonly identity: Pick<HubIdentityPort, 'grantsFor'> & Partial<Pick<HubIdentityPort, 'onRevoked'>>
  readonly clock?: () => number
  readonly isHubOwner?: (userId: string) => boolean
  readonly eligible?: (principal: UserPrincipal, grants: readonly HubGrant[]) => boolean
  readonly activeWindowMs?: number
  readonly onError?: (error: unknown, context: string) => void
}

interface ThreadRow { id: string; kind: string; owner_id: string | null; title: string; created_at: number }
interface ParticipantRow { thread_id: string; principal_id: string; display_name: string; hub_owner: number; joined_at: number; last_seen_at: number }
interface MessageRow {
  seq: number; id: string; thread_id: string; role: string; text: string; author_id: string | null; author_name: string | null
  device_id: string | null; source: string; client_message_id: string | null; causal_message_id: string | null
  audience: string | null; created_at: number; origin?: string | null
}
interface StepRow { seq: number; id: string; thread_id: string; turn_id: string; kind: string; tool: string | null; text: string; state: string; audience: string; created_at: number }

const toThread = (r: ThreadRow): ThreadRecord => ({
  id: r.id, kind: r.kind === 'private' ? 'private' : 'shared', ...(r.owner_id === null ? {} : { ownerId: r.owner_id }), title: r.title, createdAt: r.created_at,
})

const toStep = (r: StepRow): SupervisorStepRecord & { readonly threadId: string; readonly audience: readonly string[] } => ({
  id: r.id, threadId: r.thread_id, turnId: r.turn_id, kind: r.kind === 'say' ? 'say' : 'tool', text: r.text,
  ...(r.tool === null ? {} : { tool: r.tool }), state: r.state === 'running' || r.state === 'error' ? r.state : 'done',
  at: new Date(r.created_at).toISOString(), audience: JSON.parse(r.audience) as string[],
})

const toMessage = (r: MessageRow): ThreadMessage => ({
  seq: r.seq, id: r.id, threadId: r.thread_id, role: r.role === 'user' || r.role === 'system' ? r.role : 'xerxes',
  text: r.text, at: new Date(r.created_at).toISOString(),
  ...(r.author_id === null ? {} : { authorId: r.author_id }), ...(r.author_name === null ? {} : { authorName: r.author_name }),
  ...(r.device_id === null ? {} : { deviceId: r.device_id }), source: r.source === 'voice' ? 'voice' : 'text',
  ...(r.client_message_id === null ? {} : { clientMessageId: r.client_message_id }),
  ...(r.causal_message_id === null ? {} : { causalMessageId: r.causal_message_id }),
  ...(r.audience === null ? {} : { audience: JSON.parse(r.audience) as string[] }),
  ...(r.origin === 'wake' ? { origin: 'wake' as const } : {}),
})

export const stepToWire = (s: SupervisorStepRecord): Record<string, unknown> => ({
  id: s.id, turn_id: s.turnId, kind: s.kind, text: s.text, ...(s.tool === undefined ? {} : { tool: s.tool }), state: s.state, at: s.at,
})

const visibleTo = (message: ThreadMessage, viewerId: string): boolean => message.audience === undefined || message.audience.includes(viewerId)

export function messageToWire(m: ThreadMessage): Record<string, unknown> {
  const actor = m.role === 'xerxes'
    ? { principal_kind: 'agent', principal_id: SUPERVISOR_PRINCIPAL_ID, display_name: SUPERVISOR_DISPLAY_NAME }
    : m.authorId === undefined ? undefined
    : { principal_kind: 'user', principal_id: m.authorId, display_name: m.authorName ?? m.authorId, ...(m.deviceId === undefined ? {} : { device_id: m.deviceId }) }
  return {
    id: m.id, thread_id: m.threadId, role: m.role, text: m.text, at: m.at, source: m.source,
    ...(m.authorName === undefined ? {} : { author: m.authorName }), ...(actor === undefined ? {} : { actor }),
    ...(m.causalMessageId === undefined ? {} : { causal_message_id: m.causalMessageId }),
  }
}

export class SupervisorThreads {
  private readonly db: Database
  private readonly clock: () => number
  private sink: SupervisorEventSink | undefined
  private readonly known = new Map<string, UserPrincipal>()
  private readonly replyListeners = new Map<string, Set<(reply: SupervisorReply) => void>>()
  private readonly working = new Map<string, number>()
  private readonly offRevoked: (() => void) | undefined
  private readonly qGetThread: Statement<ThreadRow, [string]>
  private readonly qInsertIgnoreThread: Statement<unknown, [string, string, string | null, string, number]>
  private readonly qLatestPrivate: Statement<ThreadRow, [string, string, string]>
  private readonly qInsertThread: Statement<unknown, [string, string, string, string, number]>
  private readonly qUpsertPart: Statement<unknown, [string, string, string, number, number, number]>
  private readonly qPartOne: Statement<ParticipantRow, [string]>
  private readonly qPartAll: Statement<ParticipantRow, [string]>
  private readonly qDelPart: Statement<unknown, [string]>
  private readonly qClientMsg: Statement<MessageRow, [string, string, string]>
  private readonly qCountMsgId: Statement<{ n: number }, [string]>
  private readonly qInsertMsg: Statement<unknown, [string, string, string, string, string | null, string | null, string | null, string, string | null, string | null, string | null, number, string | null]>
  private readonly qGetMsg: Statement<MessageRow, [string]>
  private readonly qMsgs: Statement<MessageRow, [string, number]>
  private readonly qUpsertStep: Statement<unknown, [string, string, string, string, string | null, string, string, string, number]>
  private readonly qPruneSteps: Statement<unknown, [string, string]>
  private readonly qSteps: Statement<StepRow, [string, number]>

  constructor(private readonly options: SupervisorThreadsOptions) {
    this.db = options.db
    this.clock = options.clock ?? Date.now
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS hub_supervisor_threads (id TEXT PRIMARY KEY, kind TEXT NOT NULL, owner_id TEXT, title TEXT NOT NULL, created_at INTEGER NOT NULL);
      CREATE TABLE IF NOT EXISTS hub_supervisor_participants (thread_id TEXT NOT NULL, principal_id TEXT NOT NULL, display_name TEXT NOT NULL, hub_owner INTEGER NOT NULL, joined_at INTEGER NOT NULL, last_seen_at INTEGER NOT NULL, PRIMARY KEY (thread_id, principal_id));
      CREATE TABLE IF NOT EXISTS hub_supervisor_messages (seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE, thread_id TEXT NOT NULL, role TEXT NOT NULL, text TEXT NOT NULL, author_id TEXT, author_name TEXT, device_id TEXT, source TEXT NOT NULL, client_message_id TEXT, causal_message_id TEXT, audience TEXT, created_at INTEGER NOT NULL);
      CREATE UNIQUE INDEX IF NOT EXISTS hub_supervisor_messages_client ON hub_supervisor_messages(thread_id, author_id, client_message_id) WHERE client_message_id IS NOT NULL;
      CREATE INDEX IF NOT EXISTS hub_supervisor_messages_thread ON hub_supervisor_messages(thread_id, seq);
      CREATE TABLE IF NOT EXISTS hub_supervisor_steps (seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE, thread_id TEXT NOT NULL, turn_id TEXT NOT NULL, kind TEXT NOT NULL, tool TEXT, text TEXT NOT NULL, state TEXT NOT NULL, audience TEXT NOT NULL, created_at INTEGER NOT NULL);
      CREATE INDEX IF NOT EXISTS hub_supervisor_steps_thread ON hub_supervisor_steps(thread_id, seq);
    `)
    if (!this.db.query<{ name: string }, []>('PRAGMA table_info(hub_supervisor_messages)').all().some(c => c.name === 'origin')) {
      this.db.exec('ALTER TABLE hub_supervisor_messages ADD COLUMN origin TEXT')
    }
    this.qGetThread = this.db.query('SELECT * FROM hub_supervisor_threads WHERE id = ?')
    this.qInsertIgnoreThread = this.db.query('INSERT OR IGNORE INTO hub_supervisor_threads (id, kind, owner_id, title, created_at) VALUES (?, ?, ?, ?, ?)')
    this.qLatestPrivate = this.db.query("SELECT * FROM hub_supervisor_threads WHERE kind = 'private' AND owner_id = ? AND id NOT LIKE ? AND id NOT LIKE ? ORDER BY created_at DESC LIMIT 1")
    this.qInsertThread = this.db.query('INSERT INTO hub_supervisor_threads (id, kind, owner_id, title, created_at) VALUES (?, ?, ?, ?, ?)')
    this.qUpsertPart = this.db.query('INSERT INTO hub_supervisor_participants (thread_id, principal_id, display_name, hub_owner, joined_at, last_seen_at) VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(thread_id, principal_id) DO UPDATE SET display_name = excluded.display_name, hub_owner = excluded.hub_owner, last_seen_at = excluded.last_seen_at')
    this.qPartOne = this.db.query('SELECT * FROM hub_supervisor_participants WHERE principal_id = ? LIMIT 1')
    this.qPartAll = this.db.query('SELECT * FROM hub_supervisor_participants WHERE thread_id = ? ORDER BY joined_at')
    this.qDelPart = this.db.query('DELETE FROM hub_supervisor_participants WHERE principal_id = ?')
    this.qClientMsg = this.db.query('SELECT * FROM hub_supervisor_messages WHERE thread_id = ? AND author_id = ? AND client_message_id = ?')
    this.qCountMsgId = this.db.query('SELECT COUNT(*) AS n FROM hub_supervisor_messages WHERE id = ?')
    this.qInsertMsg = this.db.query('INSERT INTO hub_supervisor_messages (id, thread_id, role, text, author_id, author_name, device_id, source, client_message_id, causal_message_id, audience, created_at, origin) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)')
    this.qGetMsg = this.db.query('SELECT * FROM hub_supervisor_messages WHERE id = ?')
    this.qMsgs = this.db.query('SELECT * FROM hub_supervisor_messages WHERE thread_id = ? ORDER BY seq DESC LIMIT ?')
    this.qUpsertStep = this.db.query('INSERT INTO hub_supervisor_steps (id, thread_id, turn_id, kind, tool, text, state, audience, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET text = excluded.text, state = excluded.state, audience = excluded.audience, created_at = excluded.created_at')
    this.qPruneSteps = this.db.query('DELETE FROM hub_supervisor_steps WHERE thread_id = ? AND seq NOT IN (SELECT seq FROM hub_supervisor_steps WHERE thread_id = ? ORDER BY seq DESC LIMIT 240)')
    this.qSteps = this.db.query('SELECT * FROM hub_supervisor_steps WHERE thread_id = ? ORDER BY seq DESC LIMIT ?')
    this.offRevoked = options.identity.onRevoked?.(event => {
      if (event.deviceId === undefined && event.browserSessionId === undefined) this.removePrincipal(event.principalId)
    })
  }

  setSink(sink: SupervisorEventSink | undefined): void { this.sink = sink }
  close(): void { this.offRevoked?.(); this.replyListeners.clear() }

  ensureShared(): ThreadRecord {
    const existing = this.get(SHARED_THREAD_ID)
    if (existing) return existing
    this.qInsertIgnoreThread.run(SHARED_THREAD_ID, 'shared', null, 'Team', this.clock())
    return this.get(SHARED_THREAD_ID)!
  }

  get(id: string): ThreadRecord | undefined { const r = this.qGetThread.get(id); return r ? toThread(r) : undefined }

  private ensureOwnedPrivate(ownerId: string, id: string, title: string): ThreadRecord {
    this.qInsertIgnoreThread.run(id, 'private', ownerId, title, this.clock())
    const thread = this.get(id)!
    if (thread.kind !== 'private' || thread.ownerId !== ownerId) throw new HubProtocolError('not_found', 'no such thread')
    return thread
  }

  autopilotFor(ownerId: string): ThreadRecord { return this.ensureOwnedPrivate(ownerId, autopilotThreadId(ownerId), 'Autopilot') }

  dotFor(ownerId: string, threadId: string, title: string): ThreadRecord {
    if (!threadId.startsWith(DOT_THREAD_PREFIX)) throw new HubProtocolError('invalid_request', 'Invalid Dot thread id')
    return this.ensureOwnedPrivate(ownerId, threadId, title.slice(0, 80) || 'Dot')
  }

  privateFor(principal: UserPrincipal, fresh = false): ThreadRecord {
    if (!fresh) {
      const r = this.qLatestPrivate.get(principal.id, `${AUTOPILOT_THREAD_PREFIX}%`, `${DOT_THREAD_PREFIX}%`)
      if (r) return toThread(r)
    }
    const id = `private-${randomUUID()}`
    this.qInsertThread.run(id, 'private', principal.id, 'Private', this.clock())
    return this.get(id)!
  }

  /** Everyone who has a private conversation here. */
  privateOwners(): string[] {
    return this.db.query<{ id: string }, []>("SELECT DISTINCT owner_id AS id FROM hub_supervisor_threads WHERE kind = 'private' AND owner_id IS NOT NULL").all().map(r => r.id)
  }

  access(threadId: string, principal: UserPrincipal): ThreadRecord {
    const thread = this.get(threadId)
    if (!thread) throw new HubProtocolError('not_found', 'no such thread')
    this.known.set(principal.id, principal)
    if (thread.kind === 'private') {
      if (thread.ownerId !== principal.id) throw new HubProtocolError('not_found', 'no such thread')
      return thread
    }
    const grants = this.options.identity.grantsFor(principal.id)
    if (this.options.eligible && !this.options.eligible(principal, grants)) throw new HubProtocolError('forbidden', 'not permitted: you can see no workspace on this Hub')
    const now = this.clock()
    this.qUpsertPart.run(thread.id, principal.id, principal.displayName, principal.hubOwner ? 1 : 0, now, now)
    return thread
  }

  principalFor(principalId: string): UserPrincipal | undefined { return this.known.get(principalId) }

  principalOrStored(principalId: string): UserPrincipal | undefined {
    const live = this.known.get(principalId)
    if (live) return live
    const r = this.qPartOne.get(principalId)
    return r ? { kind: 'user', id: principalId, displayName: r.display_name, deviceId: '', hubOwner: r.hub_owner === 1 } : undefined
  }

  removePrincipal(principalId: string): void { this.qDelPart.run(principalId); this.known.delete(principalId) }

  participants(threadId: string): ThreadParticipant[] {
    return this.qPartAll.all(threadId).map(r => ({ id: r.principal_id, displayName: r.display_name, hubOwner: r.hub_owner === 1, lastSeenAt: r.last_seen_at }))
  }

  recipients(thread: ThreadRecord): string[] {
    return thread.kind === 'private' ? (thread.ownerId === undefined ? [] : [thread.ownerId]) : this.participants(thread.id).map(r => r.id)
  }

  private readers(thread: ThreadRecord, live: UserPrincipal): UserPrincipal[] {
    if (thread.kind === 'private') return [live]
    const cutoff = this.clock() - (this.options.activeWindowMs ?? 12 * 60 * 60 * 1000)
    const map = new Map<string, UserPrincipal>()
    for (const r of this.participants(thread.id)) {
      if (r.lastSeenAt >= cutoff) map.set(r.id, this.known.get(r.id) ?? { kind: 'user', id: r.id, displayName: r.displayName, deviceId: '', hubOwner: r.hubOwner })
    }
    map.set(live.id, live)
    return [...map.values()]
  }

  scopeReader(thread: ThreadRecord, live: UserPrincipal): ScopeReader {
    const scopes = (target: AccessTarget): ReadonlySet<HubScope> => {
      const current = this.get(thread.id)
      if (current === undefined || (current.kind === 'private' && current.ownerId !== live.id)) return new Set()
      const now = this.clock()
      let shared: Set<HubScope> | undefined
      for (const captured of this.readers(current, live)) {
        const principal = this.options.isHubOwner === undefined ? captured : { ...captured, hubOwner: this.options.isHubOwner(captured.id) }
        const own = delegatedScopes(principal, this.options.identity.grantsFor(principal.id), target, now)
        shared = shared === undefined ? new Set(own) : new Set([...shared].filter(s => own.has(s)))
      }
      return shared ?? new Set()
    }
    return { scopes, canRead: target => scopes(target).has('session.read') }
  }

  append(input: {
    readonly threadId: string; readonly role: MessageRole; readonly text: string
    readonly author?: { readonly id: string; readonly name: string; readonly deviceId?: string }
    readonly source?: MessageSource; readonly clientMessageId?: string; readonly causalMessageId?: string
    readonly audience?: readonly string[]; readonly origin?: 'wake'
  }): { readonly message: ThreadMessage; readonly duplicate: boolean } {
    const authorId = input.author?.id
    if (input.clientMessageId !== undefined && authorId !== undefined) {
      const existing = this.qClientMsg.get(input.threadId, authorId, input.clientMessageId)
      if (existing) return { message: toMessage(existing), duplicate: true }
    }
    const id = input.clientMessageId !== undefined && this.qCountMsgId.get(input.clientMessageId)?.n === 0 ? input.clientMessageId : randomUUID()
    this.qInsertMsg.run(id, input.threadId, input.role, input.text, authorId ?? null, input.author?.name ?? null, input.author?.deviceId ?? null,
      input.source ?? 'text', input.clientMessageId ?? null, input.causalMessageId ?? null,
      input.audience === undefined ? null : JSON.stringify(input.audience), this.clock(), input.origin ?? null)
    return { message: toMessage(this.qGetMsg.get(id)!), duplicate: false }
  }

  messagesFor(threadId: string, viewerId: string, limit = 100): ThreadMessage[] {
    return this.qMsgs.all(threadId, limit * 2).map(toMessage).filter(m => visibleTo(m, viewerId)).slice(0, limit).reverse()
  }

  requestById(threadId: string, requesterId: string, messageId: string): ThreadMessage | undefined {
    const row = this.qGetMsg.get(messageId)
    if (!row || row.thread_id !== threadId || row.role !== 'user' || row.author_id !== requesterId) return undefined
    const message = toMessage(row)
    return visibleTo(message, requesterId) ? message : undefined
  }

  /** The newest message in any thread. Unlike a time, this only ever grows. */
  latestMessageSeq(): number {
    return this.db.query<{ seq: number | null }, []>('SELECT MAX(seq) AS seq FROM hub_supervisor_messages').get()?.seq ?? 0
  }

  /** The newest message this person wrote from a matching device, in any thread. 0 when there is none. */
  lastMessageFrom(authorId: string, device: (id: string) => boolean): number {
    const rows = this.db.query<{ device: string; seq: number }, [string]>("SELECT device_id AS device, MAX(seq) AS seq FROM hub_supervisor_messages WHERE role = 'user' AND author_id = ? AND device_id IS NOT NULL GROUP BY device_id").all(authorId)
    return Math.max(0, ...rows.filter(r => device(r.device)).map(r => r.seq))
  }

  recordStep(threadId: string, step: SupervisorStepRecord, audience: readonly string[]): void {
    if (audience.length === 0) return
    this.qUpsertStep.run(step.id, threadId, step.turnId, step.kind, step.tool ?? null, step.text, step.state, JSON.stringify(audience), Date.parse(step.at))
    this.qPruneSteps.run(threadId, threadId)
  }

  stepsFor(threadId: string, viewerId: string, limit = 60): SupervisorStepRecord[] {
    return this.qSteps.all(threadId, limit * 2).map(toStep).filter(s => s.audience.includes(viewerId)).slice(0, limit).reverse()
  }

  emit(threadId: string, type: SupervisorEventType, payload: Readonly<Record<string, unknown>>, audience?: readonly string[]): void {
    const thread = this.get(threadId)
    if (!thread || !this.sink) return
    const everyone = this.recipients(thread)
    const targets = audience === undefined ? everyone : everyone.filter(id => audience.includes(id))
    if (targets.length === 0) return
    try { this.sink.send(targets, type, { thread_id: threadId, ...payload }) } catch (error) { this.options.onError?.(error, 'supervisor event') }
  }

  setWorking(threadId: string, on: boolean): void {
    if (on) this.working.set(threadId, this.working.get(threadId) ?? this.clock())
    else this.working.delete(threadId)
    this.emit(threadId, 'supervisor.thread_event', { activity: on ? 'working' : 'idle', working_since: this.workingSince(threadId) })
  }

  isWorking(threadId: string): boolean { return this.working.has(threadId) }
  workingSince(threadId: string): number | null { return this.working.get(threadId) ?? null }

  onReply(threadId: string, listener: (reply: SupervisorReply) => void): () => void {
    const set = this.replyListeners.get(threadId) ?? new Set()
    set.add(listener); this.replyListeners.set(threadId, set)
    return () => { set.delete(listener) }
  }

  publishReply(threadId: string, reply: SupervisorReply): void {
    for (const listener of [...(this.replyListeners.get(threadId) ?? [])]) {
      try { listener(reply) } catch (error) { this.options.onError?.(error, 'supervisor reply listener') }
    }
  }
}
