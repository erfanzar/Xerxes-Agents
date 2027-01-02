// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { AsyncLocalStorage } from 'node:async_hooks'
import { randomUUID } from 'node:crypto'
import type { Database } from 'bun:sqlite'

import { canonicalJson } from '../../security/hubAuthEnvelope.js'
import { hasScope, type HubGrant, type HubPrincipal, type HubScope } from '../../security/principal.js'
import { redactCredentials } from '../../security/promptScanner.js'
import type { JsonObject } from '../../types/toolCalls.js'
import type { AuthenticatedContext, HubIdentityPort } from '../identityPort.js'
import { HubProtocolError, type HubCommandAction, type HubCommandResult } from '../protocol.js'
import { validateAbilityInput } from './abilities/catalog.js'
import { DailyLimitError } from './abilities/control.js'
import { COMPUTER_USE_TARGET_PREFIX, OWNER_AUTONOMY_RISK_OPERATIONS } from './abilities/riskHost.js'
import { requestOrigin, type StoredOrigin, type WakeScope, type WakeSource } from './abilities/wakes.js'
import { executeWorkspaceEdit, executeWorkspaceRun, executeWorkspaceWrite } from './abilities/workspaceActuators.js'
import { SUPERVISOR_DISPLAY_NAME, SUPERVISOR_PRINCIPAL_ID, SupervisorAudit, exactKeys, flatClip, strArg, supervisorActor, supervisorRequestHash } from './audit.js'
import { SHARED_THREAD_ID, delegatedScopes, isSupervisorThreadId, messageToWire, type ScopeReader, type SupervisorEventType, type SupervisorThreads, type UserPrincipal } from './threads.js'

export const ACTION_TOOLS = ['task.start', 'task.steer', 'task.stop', 'agent.message', 'goal.set', 'model.set', 'workspace.write', 'workspace.edit', 'workspace.run', 'swarm.launch', 'swarm.post', 'risk.execute'] as const
export type ActionTool = (typeof ACTION_TOOLS)[number]
export const WORKSPACE_ACTUATOR_TOOLS: ReadonlySet<ActionTool> = new Set<ActionTool>(['workspace.write', 'workspace.edit', 'workspace.run'])
export const SWARM_ACTION_TOOLS: ReadonlySet<ActionTool> = new Set<ActionTool>(['swarm.launch', 'swarm.post'])
export const WAKE_AUTO_TOOLS: ReadonlySet<ActionTool> = new Set<ActionTool>(['task.start', 'task.steer', 'task.stop', 'agent.message', 'model.set', ...WORKSPACE_ACTUATOR_TOOLS])
export const isActionTool = (name: string): name is ActionTool => (ACTION_TOOLS as readonly string[]).includes(name)

export const ACTION_SCOPE: Readonly<Record<ActionTool, HubScope>> = Object.freeze({
  'task.start': 'session.submit', 'task.steer': 'session.steer', 'task.stop': 'session.cancel', 'agent.message': 'session.steer',
  'goal.set': 'goal.write', 'model.set': 'session.configure', 'workspace.write': 'session.submit', 'workspace.edit': 'session.submit',
  'workspace.run': 'session.submit', 'swarm.launch': 'session.submit', 'swarm.post': 'session.submit', 'risk.execute': 'session.submit',
})

export const UNKNOWN_OUTCOME_MESSAGE = 'Could not confirm whether this was applied. Check the task before trying again. Xerxes will not retry it.'
export const DEFAULT_ACTION_EXPIRY_MS = 10 * 60 * 1000
const SELF_NAMES: ReadonlySet<string> = new Set(['xerxes-supervisor', 'supervisor', 'xerxes'])
const STATES: ReadonlySet<string> = new Set(['pending', 'confirming', 'accepted', 'rejected', 'unknown', 'cancelled', 'expired'])

export interface ActionVerification { readonly checked: string; readonly observed: string; readonly changed_since_proposed: boolean | null; readonly conclusion: 'looks_applied' | 'looks_not_applied' | 'undetermined' }
const CONCLUSION_TEXT: Readonly<Record<ActionVerification['conclusion'], string>> = {
  looks_applied: 'That matches what was asked, so it was most likely applied.',
  looks_not_applied: 'That does not show it was applied.',
  undetermined: 'That does not prove whether it was applied.',
}

export function unknownOutcomeMessage(verification: ActionVerification | undefined, reported?: string): string {
  if (verification === undefined) return UNKNOWN_OUTCOME_MESSAGE
  const cause = reported === undefined || reported.trim() === '' ? '' : ` What the dispatch reported: ${flatClip(reported, 200)}.`
  return `Could not confirm whether this was applied. Xerxes checked ${verification.checked}: ${verification.observed}. ${CONCLUSION_TEXT[verification.conclusion]} Check the task before trying again. Xerxes will not retry it.${cause}`
}

export class SupervisorDenied extends Error { constructor(message: string) { super(message); this.name = 'SupervisorDenied' } }
export type ActionState = 'pending' | 'confirming' | 'accepted' | 'rejected' | 'unknown' | 'cancelled' | 'expired'

export interface ActionRecord {
  /** Process-local dispatch context only; never accepted from arguments, persisted or sent on the wire. */
  readonly computerUseDispatch?: { readonly localConfirmAt?: number; readonly signal?: AbortSignal; allowed(): boolean }
  readonly id: string; readonly threadId: string; readonly tool: ActionTool; readonly workspaceId: string; readonly sessionId?: string
  readonly args: JsonObject; readonly argsHash: string; readonly summary: string; readonly targets: readonly string[]
  readonly instanceId?: string; readonly targetRevision?: string; readonly requestedBy: string; readonly requestedByName: string
  readonly idempotencyKey: string; readonly state: ActionState; readonly confirmedBy?: string; readonly confirmedByName?: string
  readonly outcome?: Readonly<Record<string, unknown>>; readonly errorCode?: string; readonly errorMessage?: string
  readonly createdAt: number; readonly expiresAt: number; readonly updatedAt: number; readonly auto: boolean
}

export interface AutopilotGrant { readonly owner: UserPrincipal; readonly wake: boolean }
export interface VoiceAction {
  readonly signal: AbortSignal
  readonly onAction?: (summary: string) => void
  readonly onNotice?: (text: string) => void
}
export interface ActionTurnInfo { readonly wake?: WakeSource; readonly voice?: VoiceAction; readonly trigger?: 'autopilot' | 'watch'; readonly othersInContext?: boolean; readonly target?: { readonly workspaceId: string; readonly sessionId: string }; readonly privateOwnerMessage?: boolean }
export type AutopilotBudgetTake = { readonly ok: true } | { readonly ok: false; readonly notify: boolean; readonly limit: number }

export interface ActionTargets {
  instanceId(workspaceId: string): string | undefined; revision(workspaceId: string, sessionId: string): string | undefined
  hasGoal(workspaceId: string, sessionId: string): boolean | undefined; online(workspaceId: string): boolean
  label(workspaceId: string): string | undefined; title(workspaceId: string, sessionId: string): string | undefined
  status?(workspaceId: string, sessionId: string): string | undefined; isAntigravity?(workspaceId: string, sessionId: string): boolean
}

export type ActionExecutor = (context: AuthenticatedContext, params: Record<string, unknown>) => Promise<HubCommandResult>

export class SupervisorGrantOverlay {
  private readonly storage = new AsyncLocalStorage<readonly HubGrant[]>()
  run<T>(grants: readonly HubGrant[], fn: () => T): T { return this.storage.run(grants, fn) }
  current(): readonly HubGrant[] { return this.storage.getStore() ?? [] }
  wrapIdentity(identity: Pick<HubIdentityPort, 'grantsFor' | 'audit'>): Pick<HubIdentityPort, 'grantsFor' | 'audit'> {
    return { grantsFor: id => (id === SUPERVISOR_PRINCIPAL_ID ? this.current() : identity.grantsFor(id)), audit: r => identity.audit(r) }
  }
}

export interface RiskActionHost {
  isOwner(userId: string): boolean; revision(workspaceId: string, target: string): string | undefined
  execute(action: ActionRecord, owner: UserPrincipal, signal?: AbortSignal): Promise<Readonly<Record<string, unknown>>>
  /** Optional async refresh of a typed target's live revision; throws to refuse before anything is proposed or run. */
  prepare?(workspaceId: string, target: string, args: Readonly<Record<string, unknown>>, signal?: AbortSignal): Promise<void>
  /** Owner-controlled switch read live. Honored only for OWNER_AUTONOMY_RISK_OPERATIONS (computer.use); ignored for anything else. */
  autonomous?(workspaceId: string, operation: string, target: string): boolean
}
/** Typed risk operations that only a live private owner turn may propose (never wakes, Autopilot or shared threads). */
const LIVE_OWNER_OPERATIONS: ReadonlySet<string> = new Set(['app.update', 'computer.use'])
/** Live-owner operations the owner may also ask for by speaking in their own private thread. app.update stays typed-only. */
const LIVE_OWNER_VOICE_OPERATIONS: ReadonlySet<string> = new Set(['computer.use'])
const computerApp = (args: JsonObject): string => flatClip((strArg(args, 'target') ?? '').slice(COMPUTER_USE_TARGET_PREFIX.length), 64)
/** Server-authored line for an autonomous computer step: the exact app and step JSON, never model prose. */
const autonomousSummary = (args: JsonObject): string => `Use ${computerApp(args)} (Autonomous computer control): ${flatClip(strArg(args, 'details') ?? '', 240)}`

export interface SwarmActionPort {
  launch(input: { readonly workspaceId: string; readonly name: string; readonly brief: string; readonly workspaceMode?: 'inherit' | 'share' | 'branch'; readonly model?: string }, signal?: AbortSignal): Promise<Readonly<Record<string, unknown>>>
  post(input: { readonly workspaceId: string; readonly text: string; readonly channel?: string }, signal?: AbortSignal): Promise<Readonly<Record<string, unknown>>>
}

export interface ActionServiceOptions {
  readonly beforeDispatch?: (action: ActionRecord) => Promise<void>; readonly dispatchFence?: () => void; readonly dispatchSignal?: () => AbortSignal
  readonly isHubOwner?: (userId: string) => boolean; readonly risk?: RiskActionHost
  readonly resolveWorkspaceRoot?: (workspaceId: string) => string | undefined; readonly swarm?: SwarmActionPort
  readonly db: Database; readonly threads: Pick<SupervisorThreads, 'append' | 'emit' | 'get'>
  readonly identity: Pick<HubIdentityPort, 'grantsFor' | 'audit'>; readonly targets: ActionTargets
  readonly execute: ActionExecutor; readonly overlay: SupervisorGrantOverlay; readonly access: (threadId: string, principal: UserPrincipal) => void
  readonly clock?: () => number; readonly expiryMs?: number; readonly maxPendingPerThread?: number; readonly steerCooldownMs?: number
  readonly modelSetSessionOnly?: boolean
  /** The owner writing from another device. They cannot use what needs someone at this computer: the screen, app updates and Antigravity. */
  readonly isRemoteOwner?: (principal: UserPrincipal) => boolean
  /** Set when the owner has written from another device since Auto was last turned on for this workspace. The value names that turning on. */
  readonly remoteSinceAuto?: (workspaceId: string, ownerId: string) => number | undefined
  readonly autopilot?: (input: { readonly workspaceId: string; readonly threadId: string; readonly requester: UserPrincipal; readonly trigger: boolean; readonly wake?: WakeSource; readonly othersInContext: boolean }) => AutopilotGrant | undefined
  readonly autopilotMode?: (workspaceId: string, ownerId: string) => 'auto' | 'observe' | undefined
  readonly autopilotBudget?: { take(workspaceId: string): AutopilotBudgetTake }
  readonly autopilotNotice?: (input: { readonly workspaceId: string; readonly sessionId?: string; readonly ownerId: string; readonly text: string; readonly causalMessageId?: string }) => void
  readonly push?: (userId: string, message: { readonly title: string; readonly body: string; readonly url: string }) => Promise<unknown>
  /** Notes that a started task owes a report to the chat that asked for it. Returns an undo for a start that was refused. */
  readonly expectTaskReport?: (scope: WakeScope, taskId: string) => () => void
  readonly onWatchCard?: (action: ActionRecord) => void; readonly onError?: (error: unknown, context: string) => void
}

interface ActionRow {
  id: string; thread_id: string; tool: string; workspace_id: string; session_id: string | null; args: string; args_hash: string
  summary: string; targets: string; instance_id: string | null; target_revision: string | null; requested_by: string
  requested_by_name: string; idempotency_key: string; state: string; confirmed_by: string | null; confirmed_by_name: string | null
  outcome: string | null; error_code: string | null; error_message: string | null; created_at: number; expires_at: number; updated_at: number; auto: number
}

const toRecord = (r: ActionRow): ActionRecord => ({
  id: r.id, threadId: r.thread_id, tool: r.tool as ActionTool, workspaceId: r.workspace_id,
  ...(r.session_id === null ? {} : { sessionId: r.session_id }), args: JSON.parse(r.args) as JsonObject, argsHash: r.args_hash,
  summary: r.summary, targets: JSON.parse(r.targets) as string[],
  ...(r.instance_id === null ? {} : { instanceId: r.instance_id }), ...(r.target_revision === null ? {} : { targetRevision: r.target_revision }),
  requestedBy: r.requested_by, requestedByName: r.requested_by_name, idempotencyKey: r.idempotency_key,
  state: STATES.has(r.state) ? (r.state as ActionState) : 'unknown',
  ...(r.confirmed_by === null ? {} : { confirmedBy: r.confirmed_by }), ...(r.confirmed_by_name === null ? {} : { confirmedByName: r.confirmed_by_name }),
  ...(r.outcome === null ? {} : { outcome: JSON.parse(r.outcome) as Record<string, unknown> }),
  ...(r.error_code === null ? {} : { errorCode: r.error_code }), ...(r.error_message === null ? {} : { errorMessage: r.error_message }),
  createdAt: r.created_at, expiresAt: r.expires_at, updatedAt: r.updated_at, auto: r.auto === 1,
})

export function actionToWire(a: ActionRecord): Record<string, unknown> {
  const state = a.state === 'accepted' ? 'confirmed' : a.state === 'rejected' || a.state === 'unknown' ? 'failed' : a.state
  const message = a.state === 'unknown' ? a.errorMessage ?? UNKNOWN_OUTCOME_MESSAGE : a.state === 'rejected' ? a.errorMessage : undefined
  return {
    id: a.id, confirmation_id: a.id, action_id: a.id, thread_id: a.threadId, tool: a.tool, summary: a.summary, targets: [...a.targets],
    requested_by: a.requestedByName, ...(a.confirmedByName === undefined ? {} : { confirmed_by: a.confirmedByName }),
    ...(a.auto ? { auto: true } : {}), created_at: new Date(a.createdAt).toISOString(), expires_at: new Date(a.expiresAt).toISOString(), state,
    ...(message === undefined ? {} : { message }), ...(a.outcome === undefined ? {} : { outcome: a.outcome }),
  }
}

interface StepResult { readonly state: 'accepted' | 'rejected' | 'unknown'; readonly result?: Readonly<Record<string, unknown>>; readonly error?: { readonly code: string; readonly message: string } }
interface DispatchOutcome { readonly state: 'accepted' | 'rejected' | 'unknown'; readonly detail: Record<string, unknown>; readonly error?: { readonly code: string; readonly message: string } }

const goalRevisionStale = (args: JsonObject, hasGoal: boolean | undefined): boolean =>
  hasGoal !== undefined && ((args.expected_revision === 0 && hasGoal) || (typeof args.expected_revision === 'number' && args.expected_revision > 0 && !hasGoal))

const readConfirmationId = (params: Readonly<Record<string, unknown>>): string => {
  const id = typeof params.confirmation_id === 'string' ? params.confirmation_id : params.action_id
  if (typeof id !== 'string' || !id || id.length > 200) throw new HubProtocolError('invalid_request', 'confirmation_id is required')
  return id
}

function prepareActionQueries(db: Database) {
  return {
    get: db.query<ActionRow, [string]>('SELECT * FROM hub_supervisor_actions WHERE id = ?'),
    cards: db.query<ActionRow, [string, number, number]>("SELECT * FROM hub_supervisor_actions WHERE thread_id = ? AND (state IN ('pending','confirming') OR updated_at > ?) ORDER BY created_at DESC LIMIT ?"),
    pendingCount: db.query<{ n: number }, [string, number]>("SELECT COUNT(*) AS n FROM hub_supervisor_actions WHERE thread_id = ? AND state = 'pending' AND expires_at > ?"),
    // A later card for the same request replaces the earlier one.
    unanswered: db.query<ActionRow, [string, number]>(`SELECT * FROM hub_supervisor_actions AS a WHERE requested_by = ? AND auto = 0 AND state IN ('pending','expired') AND expires_at > ?
      AND NOT EXISTS (SELECT 1 FROM hub_supervisor_actions AS b WHERE b.thread_id = a.thread_id AND b.tool = a.tool AND b.args_hash = a.args_hash AND b.created_at > a.created_at)
      ORDER BY created_at DESC LIMIT 50`),
    pendingExpired: db.query<ActionRow, [number]>("SELECT * FROM hub_supervisor_actions WHERE state = 'pending' AND expires_at <= ?"),
    transitionOne: db.query<unknown, [string, string | null, string | null, string | null, number, number, string, string]>('UPDATE hub_supervisor_actions SET state = ?, confirmed_by = COALESCE(?, confirmed_by), confirmed_by_name = COALESCE(?, confirmed_by_name), response_id = COALESCE(?, response_id), auto = MAX(auto, ?), updated_at = ? WHERE id = ? AND state = ?'),
    finish: db.query<unknown, [string, string | null, string | null, string | null, number, string]>('UPDATE hub_supervisor_actions SET state = ?, outcome = ?, error_code = ?, error_message = ?, updated_at = ? WHERE id = ?'),
    existing: db.query<ActionRow, [string, string, string, number]>("SELECT * FROM hub_supervisor_actions WHERE thread_id = ? AND args_hash = ? AND tool = ? AND state = 'pending' AND expires_at > ?"),
    steerBurst: db.query<{ n: number }, [string, string, number]>("SELECT COUNT(*) AS n FROM hub_supervisor_actions WHERE workspace_id = ? AND session_id = ? AND tool IN ('task.steer','agent.message') AND state != 'cancelled' AND created_at > ?"),
    insert: db.query<unknown, [string, string, string, string, string | null, string, string, string, string, string | null, string | null, string, string, string, number, number, number, number]>(`INSERT INTO hub_supervisor_actions (id, thread_id, tool, workspace_id, session_id, args, args_hash, summary, targets,
      instance_id, target_revision, requested_by, requested_by_name, idempotency_key, state, created_at, expires_at, updated_at, auto)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?)`),
  }
}

export class ActionService {
  private readonly db: Database
  private readonly clock: () => number
  private readonly audit: SupervisorAudit
  private readonly q: ReturnType<typeof prepareActionQueries>
  private disposed = false
  private readonly voiceHinted = new Set<string>()
  private readonly remoteHinted = new Set<string>()

  dispose(): void { this.disposed = true }
  private currentHuman(h: UserPrincipal): UserPrincipal { return { ...h, hubOwner: this.options.isHubOwner?.(h.id) ?? this.options.risk?.isOwner(h.id) ?? false } }
  private interrupted(a: ActionRecord): ActionRecord { return { ...a, state: 'unknown', errorCode: 'unavailable', errorMessage: UNKNOWN_OUTCOME_MESSAGE } }

  constructor(private readonly options: ActionServiceOptions) {
    this.db = options.db; this.clock = options.clock ?? Date.now; this.audit = new SupervisorAudit(options.identity, options.onError)
    this.db.exec(`CREATE TABLE IF NOT EXISTS hub_supervisor_actions (
      id TEXT PRIMARY KEY, thread_id TEXT NOT NULL, tool TEXT NOT NULL, workspace_id TEXT NOT NULL, session_id TEXT,
      args TEXT NOT NULL, args_hash TEXT NOT NULL, summary TEXT NOT NULL, targets TEXT NOT NULL, instance_id TEXT, target_revision TEXT,
      requested_by TEXT NOT NULL, requested_by_name TEXT NOT NULL, idempotency_key TEXT NOT NULL UNIQUE, state TEXT NOT NULL,
      confirmed_by TEXT, confirmed_by_name TEXT, response_id TEXT, outcome TEXT, error_code TEXT, error_message TEXT,
      created_at INTEGER NOT NULL, expires_at INTEGER NOT NULL, updated_at INTEGER NOT NULL);
      CREATE INDEX IF NOT EXISTS hub_supervisor_actions_thread ON hub_supervisor_actions(thread_id, created_at);`)
    if (!this.db.query<{ name: string }, []>('PRAGMA table_info(hub_supervisor_actions)').all().some(c => c.name === 'auto')) {
      this.db.exec('ALTER TABLE hub_supervisor_actions ADD COLUMN auto INTEGER NOT NULL DEFAULT 0')
    }
    this.db.query(`UPDATE hub_supervisor_actions SET state = 'unknown', error_code = 'unavailable',
      error_message = 'The Hub restarted before the outcome was recorded.', updated_at = ? WHERE state = 'confirming'`).run(this.clock())
    this.q = prepareActionQueries(this.db)
  }

  get(id: string): ActionRecord | undefined { const r = this.q.get.get(id); return r ? toRecord(r) : undefined }
  private load(id: string): ActionRecord { const a = this.get(id); if (!a) throw new HubProtocolError('not_found', 'no such confirmation'); return a }
  cardsFor(threadId: string): ActionRecord[] { return this.q.cards.all(threadId, this.clock() - 30 * 60 * 1000, 20).map(toRecord).reverse() }
  pendingCount(threadId: string): number { return this.q.pendingCount.get(threadId, this.clock())?.n ?? 0 }

  /** Cards in any of this person's threads that they never answered, including those that expired after `since`. */
  unanswered(ownerId: string, since: number): ActionRecord[] { return this.q.unanswered.all(ownerId, since).map(toRecord) }

  /** Screen control and app updates are only allowed in reply to the owner's own live message, so an old card cannot bring them back. */
  canAskAgain(a: ActionRecord): boolean { return !(a.tool === 'risk.execute' && LIVE_OWNER_OPERATIONS.has(strArg(a.args, 'operation') ?? '')) }

  /** Proposes an expired request once more, with fresh checks. The new card always waits for a person. */
  async askAgain(id: string, requester: UserPrincipal, readerFor: (threadId: string) => ScopeReader): Promise<ActionRecord> {
    await this.sweep()
    const a = this.load(id)
    if (a.requestedBy !== requester.id) throw new HubProtocolError('not_found', 'no such confirmation')
    if (a.state !== 'expired') throw new HubProtocolError('conflict', 'Only an expired request can be asked again.')
    if (!this.canAskAgain(a)) throw new HubProtocolError('invalid_request', 'Ask Xerxes for this in the chat. It cannot be repeated from an old card.')
    return this.createIntent({ threadId: a.threadId, tool: a.tool, args: a.args, requester, reader: readerFor(a.threadId), askOnly: true })
  }

  private transition(id: string, from: readonly ActionState[], to: ActionState, patch: { confirmedBy?: string; confirmedByName?: string; responseId?: string; auto?: boolean } = {}): boolean {
    const auto = patch.auto === true ? 1 : 0
    if (from.length === 1) return this.q.transitionOne.run(to, patch.confirmedBy ?? null, patch.confirmedByName ?? null, patch.responseId ?? null, auto, this.clock(), id, from[0]!).changes === 1
    return this.db.query(`UPDATE hub_supervisor_actions SET state = ?, confirmed_by = COALESCE(?, confirmed_by), confirmed_by_name = COALESCE(?, confirmed_by_name), response_id = COALESCE(?, response_id), auto = MAX(auto, ?), updated_at = ? WHERE id = ? AND state IN (${from.map(() => '?').join(',')})`)
      .run(to, patch.confirmedBy ?? null, patch.confirmedByName ?? null, patch.responseId ?? null, auto, this.clock(), id, ...from).changes === 1
  }

  private finish(id: string, state: ActionState, outcome: Record<string, unknown> | undefined, error?: { code: string; message: string }): ActionRecord {
    this.q.finish.run(state, outcome === undefined ? null : JSON.stringify(outcome), error?.code ?? null, error?.message ?? null, this.clock(), id)
    return this.load(id)
  }

  private announce(action: ActionRecord, notice?: string): void {
    if (notice !== undefined) {
      const { message } = this.options.threads.append({ threadId: action.threadId, role: 'system', text: redactCredentials(notice), causalMessageId: action.id })
      this.options.threads.emit(action.threadId, 'supervisor.thread_event', { message: messageToWire(message) })
    }
    this.options.threads.emit(action.threadId, 'supervisor.confirmation', { confirmation: actionToWire(action) })
  }

  private auditEntry(a: ActionRecord, stage: Parameters<SupervisorAudit['record']>[0]['stage'], decision: 'allowed' | 'denied', outcome: Parameters<SupervisorAudit['record']>[0]['outcome'], confirmedBy?: string) {
    return { stage, actor: supervisorActor(a.requestedBy, confirmedBy), actionId: a.id, tool: a.tool, workspaceId: a.workspaceId, ...(a.sessionId === undefined ? {} : { sessionId: a.sessionId }), requestHash: a.argsHash, decision, outcome } as const
  }

  async sweep(): Promise<number> {
    if (this.disposed) return 0
    let count = 0
    for (const row of this.q.pendingExpired.all(this.clock())) {
      if (!this.transition(row.id, ['pending'], 'expired')) continue
      count += 1
      const action = this.load(row.id)
      await this.audit.recordBestEffort(this.auditEntry(action, 'expired', 'allowed', 'n/a'))
      if (this.disposed) return count
      this.announce(action)
    }
    return count
  }

  async createIntent(input: { readonly threadId: string; readonly tool: ActionTool; readonly args: JsonObject; readonly requester: UserPrincipal; readonly reader: ScopeReader; readonly turn?: ActionTurnInfo; /** Always leave a card for the owner, even where Auto would run it. */ readonly askOnly?: true }): Promise<ActionRecord> {
    if (this.disposed) throw new HubProtocolError('unavailable', 'Superagent actions are closed')
    const { tool, args, requester, reader } = input, { targets } = this.options
    const workspaceId = strArg(args, 'workspace_id')
    if (workspaceId === undefined) throw new Error('workspace_id is required')
    const sessionId = strArg(args, 'task_id'), label = targets.label(workspaceId)
    if (label === undefined) throw new Error(`unknown workspace ${JSON.stringify(workspaceId)}`)
    if (tool === 'model.set' && this.options.modelSetSessionOnly !== true) throw new Error('unsupported: this runtime cannot guarantee a session-only model change, so Xerxes cannot propose one')
    for (const key of ['preset', 'agent_id'] as const) {
      const v = strArg(args, key); if (v !== undefined && SELF_NAMES.has(v.toLowerCase())) throw new Error('refused: the supervisor cannot target or start a supervisor')
    }
    if (sessionId !== undefined && isSupervisorThreadId(sessionId)) throw new Error('refused: that is a supervisor thread, not a task')
    if (sessionId !== undefined && targets.revision(workspaceId, sessionId) === undefined) throw new Error(`no such task ${JSON.stringify(sessionId)} in this workspace`)
    if (sessionId === undefined && tool !== 'task.start' && tool !== 'risk.execute' && !WORKSPACE_ACTUATOR_TOOLS.has(tool) && !SWARM_ACTION_TOOLS.has(tool)) throw new Error('task_id is required')

    let canonicalArgs: JsonObject = args
    let ownerAuto = false
    if (tool === 'risk.execute') {
      const checked = validateAbilityInput(tool, args); if (!checked.ok) throw new Error(checked.error)
      const host = this.options.risk, thread = this.options.threads.get(input.threadId)
      if (host === undefined) throw new Error('Risky action host is not configured')
      if (!host.isOwner(requester.id) || thread?.kind !== 'private' || thread.ownerId !== requester.id) throw new SupervisorDenied('Risky actions require the current Hub owner in their private thread')
      const operation = strArg(args, 'operation') ?? ''
      if (LIVE_OWNER_OPERATIONS.has(operation)) {
        if (this.options.isRemoteOwner?.(requester)) throw new SupervisorDenied(`${operation} can only be requested from Xerxes on this computer, not from another device`)
        const t = input.turn
        // The runner sets privateOwnerMessage only for the owner's own message in their private thread, typed or spoken.
        // A spoken one also carries `voice`; that counts as live for computer.use, never for app.update.
        const voiceRefused = t?.voice !== undefined && !LIVE_OWNER_VOICE_OPERATIONS.has(operation)
        if (t === undefined || t.privateOwnerMessage !== true || t.trigger !== undefined || t.wake !== undefined || voiceRefused || t.othersInContext !== false) {
          throw new SupervisorDenied(`${operation} can only be proposed in reply to your own live private message`)
        }
      }
      const target = strArg(args, 'target')
      if (target && host.prepare) {
        try { await host.prepare(workspaceId, target, args, input.turn?.voice?.signal ?? this.options.dispatchSignal?.()) } catch (e) { throw new Error(e instanceof Error ? e.message : String(e)) }
      }
      const liveRev = target ? host.revision(workspaceId, target) : undefined, expected = strArg(args, 'expected_revision')
      if (!target || liveRev === undefined || (expected !== undefined && expected !== 'current' && expected !== liveRev)) throw new Error('Risky action target revision is stale or unavailable')
      if (expected === undefined || expected === 'current') canonicalArgs = { ...args, expected_revision: liveRev }
      // Autonomous computer control: the owner's Desktop switch, read live from the typed host. Never any other operation.
      ownerAuto = LIVE_OWNER_OPERATIONS.has(operation) && OWNER_AUTONOMY_RISK_OPERATIONS.has(operation) && host.autonomous?.(workspaceId, operation, target) === true
    }

    const scope = ACTION_SCOPE[tool], accessTarget = { workspaceId, ...(sessionId === undefined ? {} : { sessionId }) }
    if (!reader.canRead(accessTarget) || !reader.scopes(accessTarget).has(scope)) throw new SupervisorDenied(`you cannot ${tool} here: ${scope} is required on this target for everyone in this thread`)
    if (tool === 'goal.set' && sessionId !== undefined && goalRevisionStale(canonicalArgs, targets.hasGoal(workspaceId, sessionId))) throw new Error('stale: expected_revision does not match the current goal; read the task digest and propose again')

    const argsJson = canonicalJson(canonicalArgs), argsHash = supervisorRequestHash(tool, workspaceId, sessionId, canonicalArgs), now = this.clock()
    const existing = this.q.existing.get(input.threadId, argsHash, tool, now)
    if (existing) return toRecord(existing)
    if (this.pendingCount(input.threadId) >= (this.options.maxPendingPerThread ?? 10)) throw new Error('too many confirmations are waiting in this thread; ask the team to confirm or cancel some first')
    if ((tool === 'task.steer' || tool === 'agent.message') && sessionId !== undefined && (this.q.steerBurst.get(workspaceId, sessionId, now - (this.options.steerCooldownMs ?? 5000))?.n ?? 0) > 0) {
      throw new Error('this task was just steered; wait a few seconds before proposing another message')
    }

    const title = sessionId === undefined ? undefined : targets.title(workspaceId, sessionId), inst = targets.instanceId(workspaceId)
    const record: ActionRecord = {
      id: `act-${randomUUID()}`, threadId: input.threadId, tool, workspaceId, ...(sessionId === undefined ? {} : { sessionId }),
      args: canonicalArgs, argsHash, summary: ownerAuto ? autonomousSummary(canonicalArgs) : summarize(tool, canonicalArgs, title),
      targets: [sessionId === undefined ? label : `${label} / ${title ?? sessionId}`],
      ...(inst === undefined ? {} : { instanceId: inst }), ...(sessionId === undefined ? {} : { targetRevision: targets.revision(workspaceId, sessionId)! }),
      requestedBy: requester.id, requestedByName: requester.displayName, idempotencyKey: randomUUID(), state: 'pending',
      createdAt: now, expiresAt: now + (this.options.expiryMs ?? DEFAULT_ACTION_EXPIRY_MS), updatedAt: now, auto: false,
    }

    const targetsAntigravity = (tool === 'task.start' && strArg(canonicalArgs, 'runtime') === 'antigravity') || (sessionId !== undefined && targets.isAntigravity?.(workspaceId, sessionId) === true)
    // A background wake has no device. It still only gets a card, which must be confirmed on this computer.
    if (targetsAntigravity && input.turn?.trigger === undefined && this.options.isRemoteOwner?.(requester)) throw new SupervisorDenied('Antigravity can only be used from Xerxes on this computer, not from another device')
    const { turn } = input, wake = turn?.wake, voice = turn?.voice
    const thread = this.options.threads.get(input.threadId)
    const privateOwner = turn?.othersInContext === false && thread?.kind === 'private' && thread.ownerId === requester.id
    const waking = turn?.trigger !== undefined
    const wakeWorkspace = wake?.origin === 'owner' ? wake.workspaceId : turn?.target?.workspaceId
    const voiceMode = voice && this.options.autopilotMode?.(workspaceId, requester.id)
    const privateOnly = WORKSPACE_ACTUATOR_TOOLS.has(tool) || SWARM_ACTION_TOOLS.has(tool) || targetsAntigravity
    // From another device these always get a card, even where the same message typed on this computer would just run.
    const remoteOwner = this.options.isRemoteOwner?.(requester) === true
    // Text that opens with this command turns on the swarm coordinator, so it counts as a swarm action.
    const startsSwarm = (tool === 'task.start' || tool === 'task.steer' || tool === 'goal.set')
      && /^\s*\/(?:immortals|swarm)\b/i.test(strArg(canonicalArgs, tool === 'goal.set' ? 'objective' : 'text') ?? '')
    // Task monitors keep their existing coordination tools. Durable owner wakes
    // have a narrower allow-list and a workspace, never an invented task id.
    const wakeAllowed = waking && privateOwner && !targetsAntigravity && (wake?.origin === 'owner' ? WAKE_AUTO_TOOLS.has(tool) : wake?.origin === 'task' && !privateOnly)
    // A wake can read phone text from messages, replies, jobs, notes and more, and cannot tell where it came from.
    // So it is not traced: after any message from another device, these ask until Auto is turned on again here.
    const remoteSince = wakeAllowed && (privateOnly || startsSwarm) ? this.options.remoteSinceAuto?.(workspaceId, requester.id) : undefined
    const waitsForRemote = remoteSince !== undefined, remoteKey = JSON.stringify([requester.id, workspaceId, remoteSince ?? null])
    const allowedTurn = waking
      ? wakeAllowed && !waitsForRemote
      : (!privateOnly || (privateOwner && !remoteOwner)) && !(remoteOwner && startsSwarm) && (!voice || (privateOwner && voiceMode === 'auto'))
    const grant = input.askOnly === true || !allowedTurn || tool === 'risk.execute' ? undefined
      : this.options.autopilot?.({ workspaceId, threadId: input.threadId, requester, trigger: waking, ...(wake ? { wake } : {}), othersInContext: turn?.othersInContext ?? true })
    const ownerGrants = grant === undefined ? [] : this.options.identity.grantsFor(grant.owner.id)
    let held: { readonly text: string; readonly push: string } | undefined
    let eligible = false
    if (grant !== undefined) {
      if (waking && wakeWorkspace !== workspaceId) {
        held = { text: `Autopilot needs you: confirm ${record.summary} (${wakeWorkspace === undefined ? 'untargeted background wake' : 'different workspace from this wake-up'})`, push: 'Autopilot needs you to confirm an action.' }
      } else if (!hasScope(grant.owner, ownerGrants, accessTarget, scope, now)) {
        held = { text: `Autopilot needs you: ${grant.owner.displayName} cannot ${tool} here, so this waits for a person to confirm: ${record.summary}`, push: 'Autopilot needs you.' }
      } else eligible = true
    }

    try { await this.audit.record(this.auditEntry(record, 'intent', 'allowed', 'n/a')) } catch (error) {
      this.options.onError?.(error, 'supervisor audit intent')
      throw new Error('the audit log is unavailable; no action was proposed')
    }
    if (this.disposed) throw new HubProtocolError('unavailable', 'Superagent actions closed during admission')
    // The same request can have arrived from another device while the audit was written.
    const raced = this.q.existing.get(input.threadId, argsHash, tool, now)
    if (raced) return toRecord(raced)
    let auto = false
    if (eligible && grant !== undefined) {
      const budget = this.options.autopilotBudget?.take(workspaceId) ?? { ok: true }
      if (budget.ok) auto = true
      else if (budget.notify) held = { text: `Autopilot needs you: it reached its limit of ${budget.limit} autonomous actions this hour in ${label}, so actions wait for a person to confirm: ${record.summary}`, push: 'Autopilot needs you.' }
    }
    if (ownerAuto) auto = true
    this.q.insert.run(record.id, record.threadId, tool, workspaceId, sessionId ?? null, argsJson, argsHash, record.summary, JSON.stringify(record.targets),
      record.instanceId ?? null, record.targetRevision ?? null, requester.id, requester.displayName, record.idempotencyKey, now, record.expiresAt, now, auto ? 1 : 0)
    // The owner is the confirmer of record: the same audited confirm/dispatch/outcome path, revision recheck and control budget.
    if (ownerAuto) return await this.confirmAndDispatch(record.id, requester, this.options.identity.grantsFor(requester.id), undefined, true, turn, true)
    if (auto && grant !== undefined) return await this.confirmAndDispatch(record.id, grant.owner, ownerGrants, undefined, true, turn)
    let hint: string | undefined
    if (voice && privateOwner && this.currentHuman(requester).hubOwner && tool !== 'risk.execute' && voiceMode === undefined) {
      const key = JSON.stringify([requester.id, workspaceId])
      if (!this.voiceHinted.has(key)) {
        this.voiceHinted.add(key)
        hint = 'Autopilot is off for this workspace. Open Autopilot on the Superagent page and turn on Auto for voice actions.'
        voice.onNotice?.(hint)
      }
    }
    if (waitsForRemote && !this.remoteHinted.has(remoteKey) && this.options.autopilotMode?.(workspaceId, requester.id) === 'auto') {
      this.remoteHinted.add(remoteKey)
      hint = `You wrote to Xerxes from another device, so scheduled work in ${label} now asks before it runs commands, changes files or uses swarms. To let it run by itself again, open Autopilot on this computer, switch ${label} to Watch only, save, then switch it back to Auto. Anything scheduled work sets up or changes before then keeps asking until you set it up again there.`
    }
    this.announce(record, hint)
    if (grant === undefined && input.turn?.trigger === 'watch') { try { this.options.onWatchCard?.(record) } catch (e) { this.options.onError?.(e, 'watch card') } }
    if (held !== undefined && grant !== undefined) { this.autopilotNote(record, grant.owner.id, held.text); await this.pushOwner(grant.owner.id, held.push) }
    return record
  }

  private autopilotNote(action: ActionRecord, ownerId: string, notice: string): void {
    const hook = this.options.autopilotNotice, text = redactCredentials(notice)
    if (action.threadId !== SHARED_THREAD_ID || hook === undefined) {
      const { message } = this.options.threads.append({ threadId: action.threadId, role: 'system', text, causalMessageId: action.id })
      this.options.threads.emit(action.threadId, 'supervisor.thread_event', { message: messageToWire(message) })
    }
    if (hook !== undefined) try {
      hook({
        workspaceId: action.workspaceId, ...(action.sessionId === undefined ? {} : { sessionId: action.sessionId }), ownerId, text,
        ...(action.threadId === SHARED_THREAD_ID ? { causalMessageId: action.id } : {}),
      })
    } catch (e) { this.options.onError?.(e, 'autopilot notice') }
  }

  private async pushOwner(ownerId: string, body: string): Promise<void> {
    if (this.options.push !== undefined) try { await this.options.push(ownerId, { title: 'Xerxes', body, url: '/xerxes' }) } catch (e) { this.options.onError?.(e, 'autopilot action push') }
  }

  async respond(context: AuthenticatedContext, params: Readonly<Record<string, unknown>>): Promise<ActionRecord> {
    // Sample receipt before any await. A remote confirmation must never excuse local HID activity.
    const localConfirmAt = context.browserSessionId === 'local-daemon' && context.principal.kind === 'user'
      && context.principal.deviceId === 'local-daemon' && 'origin' in context && context.origin === 'local' ? performance.now() : undefined
    if (this.disposed) throw new HubProtocolError('unavailable', 'Superagent actions are closed')
    exactKeys(params, ['confirmation_id', 'action_id', 'decision', 'response_id', 'thread_id'])
    const id = readConfirmationId(params), decision = params.decision
    if (decision !== 'confirm' && decision !== 'cancel') throw new HubProtocolError('invalid_request', "decision must be 'confirm' or 'cancel'")
    const responseId = typeof params.response_id === 'string' ? params.response_id.slice(0, 200) : undefined
    const action = this.load(id)
    if (context.principal.kind !== 'user') {
      await this.audit.recordBestEffort({ ...this.auditEntry(action, 'denied', 'denied', 'rejected'), actor: context.actor })
      throw new HubProtocolError('forbidden', 'only a signed-in person can confirm or cancel an action')
    }
    const human = this.currentHuman(context.principal)
    if (action.tool === 'risk.execute' && !this.options.risk?.isOwner(human.id)) throw new HubProtocolError('forbidden', 'Only the current Hub owner may respond to a risky action')
    this.options.access(action.threadId, human)
    if (typeof params.thread_id === 'string' && params.thread_id !== action.threadId) throw new HubProtocolError('not_found', 'no such confirmation')
    if (decision === 'confirm' && this.options.isRemoteOwner?.(human) && this.needsThisComputer(action)) {
      await this.audit.recordBestEffort(this.auditEntry(action, 'denied', 'denied', 'rejected', human.id))
      throw new HubProtocolError('forbidden', 'Confirm this one in Xerxes on your computer. It cannot be approved from another device.')
    }
    const target = { workspaceId: action.workspaceId, ...(action.sessionId === undefined ? {} : { sessionId: action.sessionId }) }
    const grants = this.options.identity.grantsFor(human.id)
    if (decision === 'confirm' && !hasScope(human, grants, target, ACTION_SCOPE[action.tool], this.clock())) {
      await this.audit.recordBestEffort({ ...this.auditEntry(action, 'denied', 'denied', 'rejected', human.id) })
      throw new HubProtocolError('forbidden', `not permitted: confirming ${action.tool} requires ${ACTION_SCOPE[action.tool]} on this target`)
    }
    await this.sweep()
    const current = this.load(id)
    if (current.state === 'expired') throw new HubProtocolError('conflict', 'This confirmation expired. Ask Xerxes again if you still want it.')
    if (current.state !== 'pending') return current
    if (decision === 'cancel') {
      if (!this.transition(id, ['pending'], 'cancelled', { confirmedBy: human.id, confirmedByName: human.displayName, ...(responseId === undefined ? {} : { responseId }) })) return this.load(id)
      const cancelled = this.load(id)
      await this.audit.recordBestEffort({ ...this.auditEntry(cancelled, 'cancel', 'allowed', 'n/a', human.id), actor: supervisorActor(cancelled.requestedBy) })
      this.announce(cancelled, `Cancelled by ${human.displayName}: ${cancelled.summary}`)
      return cancelled
    }
    return this.confirmAndDispatch(id, human, grants, responseId, false, undefined, false, localConfirmAt)
  }

  /** What another device needs to decide a card: the whole request, or a note that only this computer can confirm it. */
  remoteReview(a: ActionRecord): { readonly detail: string } | { readonly local_only: true } {
    return this.needsThisComputer(a) ? { local_only: true } : { detail: reviewDetail(a) }
  }

  private needsThisComputer(a: ActionRecord): boolean {
    return Buffer.byteLength(reviewDetail(a)) > REMOTE_REVIEW_MAX_BYTES || (a.tool === 'risk.execute' && LIVE_OWNER_OPERATIONS.has(strArg(a.args, 'operation') ?? ''))
      || (a.tool === 'task.start' && strArg(a.args, 'runtime') === 'antigravity')
      || (a.sessionId !== undefined && this.options.targets.isAntigravity?.(a.workspaceId, a.sessionId) === true)
  }

  /** Autonomous computer control: only computer.use, only while the owner's switch is on right now. */
  private ownerAutonomous(a: ActionRecord): boolean {
    const op = strArg(a.args, 'operation') ?? '', target = strArg(a.args, 'target') ?? ''
    return a.tool === 'risk.execute' && LIVE_OWNER_OPERATIONS.has(op) && OWNER_AUTONOMY_RISK_OPERATIONS.has(op) && this.options.risk?.autonomous?.(a.workspaceId, op, target) === true
  }

  private async confirmAndDispatch(id: string, human: UserPrincipal, _grants: readonly HubGrant[], responseId: string | undefined, auto: boolean, turn?: ActionTurnInfo, ownerAutonomy = false, localConfirmAt?: number): Promise<ActionRecord> {
    // Owner autonomy is the owner's own switch, not Autopilot: it never needs an Autopilot mode, even on a spoken turn.
    const voice = turn?.voice, needsAuto = !ownerAutonomy && (voice !== undefined || turn?.trigger !== undefined)
    const control = this.options.dispatchSignal?.()
    const signal = voice && control ? AbortSignal.any([control, voice.signal]) : voice?.signal ?? control
    if (!this.transition(id, ['pending'], 'confirming', { confirmedBy: human.id, confirmedByName: human.displayName, ...(responseId === undefined ? {} : { responseId }), auto })) {
      const lost = this.load(id)
      if (lost.state === 'expired') throw new HubProtocolError('conflict', 'This confirmation expired. Ask Xerxes again if you still want it.')
      return lost
    }
    const confirming = this.load(id)
    this.announce(confirming)
    const auditOrReject = async (stage: 'confirm' | 'dispatch'): Promise<ActionRecord | undefined> => {
      try { await this.audit.record(this.auditEntry(confirming, stage, 'allowed', 'n/a', human.id)); return this.disposed ? this.interrupted(confirming) : undefined }
      catch (e) {
        if (this.disposed) return this.interrupted(confirming)
        this.options.onError?.(e, `supervisor audit ${stage}`)
        return this.settle(this.finish(id, 'rejected', { reason: 'audit_unavailable' }, { code: 'unavailable', message: 'The audit log is unavailable, so nothing was sent. Ask Xerxes again.' }), human)
      }
    }
    const r1 = await auditOrReject('confirm'); if (r1 !== undefined) return r1
    // Typed risk targets re-read their live state (bundle digests, window identity) before the stale check.
    if (confirming.tool === 'risk.execute') {
      const t = strArg(confirming.args, 'target')
      try { if (t && this.options.risk?.prepare) await this.options.risk.prepare(confirming.workspaceId, t, confirming.args, signal) }
      catch (e) { return this.settle(this.finish(id, 'rejected', { reason: 'stale' }, { code: 'conflict', message: e instanceof Error ? e.message.slice(0, 400) : 'The exact risky action target changed or became unavailable.' }), human) }
    }
    const stale = this.staleReason(confirming); if (stale !== undefined) return this.settle(this.finish(id, 'rejected', { reason: 'stale' }, { code: 'conflict', message: stale }), human)
    const r2 = await auditOrReject('dispatch'); if (r2 !== undefined) return r2
    try {
      signal?.throwIfAborted(); await this.options.beforeDispatch?.(confirming)
      if (this.disposed) return this.interrupted(confirming)
      signal?.throwIfAborted()
    } catch (error) {
      if (this.disposed) return this.interrupted(confirming)
      const message = error instanceof DailyLimitError ? `Nothing was sent: ${error.message}.` : 'Superagent admission is paused, killed or over budget. Nothing was sent.'
      return this.settle(this.finish(id, 'rejected', { reason: 'admission_denied' }, { code: 'unavailable', message }), human)
    }
    const liveHuman = this.currentHuman(human), changed = this.staleReason(confirming)
    const target = { workspaceId: confirming.workspaceId, ...(confirming.sessionId === undefined ? {} : { sessionId: confirming.sessionId }) }
    if ((auto && liveHuman.hubOwner !== true) || changed !== undefined || !hasScope(liveHuman, this.options.identity.grantsFor(human.id), target, ACTION_SCOPE[confirming.tool], this.clock())) {
      return this.settle(this.finish(id, 'rejected', { reason: 'target_or_authority_changed' }, { code: 'conflict', message: changed ?? 'The confirming person’s authority changed.' }), human)
    }
    // Admission and audit both yield. Check again here and between the steps
    // of a task start (open, connect, submit) or stop (pause, cancel).
    const stillAllowed = (sessionId = confirming.sessionId): boolean =>
      (!needsAuto || this.options.autopilotMode?.(confirming.workspaceId, human.id) === 'auto') &&
      !(turn?.trigger && sessionId !== undefined && this.options.targets.isAntigravity?.(confirming.workspaceId, sessionId))
    if (!stillAllowed()) {
      return this.settle(this.finish(id, 'rejected', { reason: 'autopilot_changed' }, { code: 'forbidden', message: 'Autopilot is no longer allowed to act on this target.' }), human)
    }
    if (ownerAutonomy && !this.ownerAutonomous(confirming)) {
      return this.settle(this.finish(id, 'rejected', { reason: 'autonomy_changed' }, { code: 'forbidden', message: 'Autonomous computer control was turned off. Nothing was done.' }), human)
    }
    voice?.onAction?.(ownerAutonomy ? `Use ${computerApp(confirming.args)} on screen` : confirming.summary)
    // A confirmed card no longer knows how its request arrived, so the report on a task it starts may only propose actions.
    const origin = turn === undefined || !liveHuman.hubOwner ? 'untrusted'
      : requestOrigin(turn, { threadId: confirming.threadId, workspaceId: confirming.workspaceId, requester: human }, this.options)
    const outcome = await this.dispatch(confirming, liveHuman, stillAllowed, origin, signal, localConfirmAt)
    return this.disposed ? this.interrupted(confirming) : this.settle(this.finish(id, outcome.state, outcome.detail, outcome.error), human)
  }

  async status(context: AuthenticatedContext, params: Readonly<Record<string, unknown>>): Promise<ActionRecord> {
    exactKeys(params, ['confirmation_id', 'action_id', 'thread_id'])
    const id = readConfirmationId(params)
    if (context.principal.kind !== 'user') throw new HubProtocolError('forbidden', 'only a signed-in person can read action status')
    const action = this.load(id)
    this.options.access(action.threadId, context.principal)
    await this.sweep()
    return this.load(id)
  }

  private async settle(a: ActionRecord, human: UserPrincipal): Promise<ActionRecord> {
    await this.audit.recordBestEffort(this.auditEntry(a, 'outcome', 'allowed', a.state === 'accepted' ? 'accepted' : a.state === 'rejected' ? 'rejected' : 'unknown', human.id))
    if (this.disposed) return a
    const unknown = a.errorMessage ?? UNKNOWN_OUTCOME_MESSAGE
    if (a.auto && a.tool === 'risk.execute') {
      // Autonomous computer control: the audited card is the record. No Autopilot note or push; failures are told in the thread.
      this.announce(a, a.state === 'accepted' ? undefined : a.state === 'rejected' ? `Not done: ${a.summary} ${a.errorMessage ?? ''}`.trim() : `Outcome unknown: ${a.summary} ${unknown}`)
      return a
    }
    if (a.auto) {
      const notice = a.state === 'accepted' ? `Autopilot did: ${a.summary} (on behalf of ${human.displayName})`
        : a.state === 'rejected' ? `Autopilot needs you: this was not done: ${a.summary} ${a.errorMessage ?? ''}`.trim()
        : `Autopilot needs you: the outcome is unknown: ${a.summary} ${unknown}`
      this.announce(a); this.autopilotNote(a, human.id, notice)
      await this.pushOwner(human.id, a.state === 'accepted' ? 'Autopilot acted for you. Open Xerxes to see what it did.' : 'Autopilot needs you.')
      return a
    }
    const notice = a.state === 'accepted' ? `Done: ${a.summary} (confirmed by ${human.displayName}).`
      : a.state === 'rejected' ? `Not done: ${a.summary} ${a.errorMessage ?? ''}`.trim()
      : `Outcome unknown: ${a.summary} ${unknown}`
    this.announce(a, notice)
    return a
  }

  private staleReason(a: ActionRecord): string | undefined {
    const { targets } = this.options
    if (this.clock() >= a.expiresAt) return 'This confirmation expired.'
    if (!targets.online(a.workspaceId)) return 'The workspace is not online. Nothing was sent. Ask Xerxes again when it is back.'
    if (targets.instanceId(a.workspaceId) !== a.instanceId) return 'The workspace runtime restarted since this was proposed. Nothing was sent. Ask Xerxes again.'
    if (a.tool === 'risk.execute') {
      const host = this.options.risk, t = strArg(a.args, 'target'), exp = strArg(a.args, 'expected_revision')
      if (host === undefined || !t || !exp || host.revision(a.workspaceId, t) !== exp) return 'The exact risky action target changed or became unavailable.'
      if (supervisorRequestHash(a.tool, a.workspaceId, a.sessionId, a.args) !== a.argsHash) return 'The exact risky action arguments changed.'
    }
    if (a.sessionId !== undefined) {
      const rev = targets.revision(a.workspaceId, a.sessionId)
      if (rev === undefined) return 'The task no longer exists. Nothing was sent.'
      if (rev !== a.targetRevision) return 'The task changed since this was proposed. Nothing was sent. Ask Xerxes again.'
      if (a.tool === 'goal.set' && goalRevisionStale(a.args, targets.hasGoal(a.workspaceId, a.sessionId))) return 'The goal changed since this was proposed. Nothing was sent. Ask Xerxes again.'
    }
    return undefined
  }

  private verifyOutcome(a: ActionRecord, sessionId: string | undefined): ActionVerification {
    const { targets } = this.options
    if (sessionId === undefined) return { checked: 'the workspace', observed: 'there is no task id to look up, so a new task cannot be matched', changed_since_proposed: null, conclusion: 'undetermined' }
    const title = targets.title(a.workspaceId, sessionId), label = targets.label(a.workspaceId)
    const named = title === undefined ? 'the task' : `“${flatClip(title, 60)}”${label === undefined ? '' : ` in ${flatClip(label, 40)}`}`
    const rev = targets.revision(a.workspaceId, sessionId)
    if (rev === undefined) return { checked: named, observed: 'it is no longer in the workspace', changed_since_proposed: null, conclusion: 'undetermined' }
    const changed = a.targetRevision === undefined ? null : rev !== a.targetRevision, status = targets.status?.(a.workspaceId, sessionId)
    const observed = status === undefined ? 'the Hub has no status for it' : `it now shows ${flatClip(status, 40)}`
    let conclusion: ActionVerification['conclusion'] = 'undetermined'
    if (a.tool === 'task.start') conclusion = status === 'working' && changed === true ? 'looks_applied' : status !== undefined && status !== 'working' && changed === false ? 'looks_not_applied' : 'undetermined'
    else if (a.tool === 'task.stop') conclusion = changed === true && status !== undefined && status !== 'working' && status !== 'needs_you' ? 'looks_applied' : changed === false && status === 'idle' ? 'looks_not_applied' : 'undetermined'
    else if (a.tool === 'goal.set' && typeof a.args.expected_revision === 'number') {
      const hasGoal = targets.hasGoal(a.workspaceId, sessionId)
      if (hasGoal !== undefined) conclusion = hasGoal !== (a.args.expected_revision === 0) ? 'looks_applied' : 'looks_not_applied'
    }
    return { checked: named, observed, changed_since_proposed: changed, conclusion }
  }

  private checkAuthority(a: ActionRecord, confirmer: UserPrincipal, target: { readonly workspaceId: string; readonly sessionId?: string }, signal?: AbortSignal):
    | { readonly ok: true; readonly live: UserPrincipal; readonly liveGrants: readonly HubGrant[] }
    | { readonly ok: false; readonly outcome: DispatchOutcome } {
    if (this.disposed) return { ok: false, outcome: { state: 'rejected', detail: { reason: 'closed' }, error: { code: 'unavailable', message: 'Superagent actions are closed' } } }
    try { signal?.throwIfAborted(); this.options.dispatchFence?.() } catch { return { ok: false, outcome: { state: 'rejected', detail: { reason: 'paused' }, error: { code: 'unavailable', message: 'Superagent dispatch is paused or killed' } } } }
    const live = this.currentHuman(confirmer), liveGrants = this.options.identity.grantsFor(confirmer.id)
    if ((a.auto && live.hubOwner !== true) || !hasScope(live, liveGrants, target, ACTION_SCOPE[a.tool], this.clock())) {
      return { ok: false, outcome: { state: 'rejected', detail: { reason: 'authority_changed' }, error: { code: 'forbidden', message: 'The confirmer’s current authority changed' } } }
    }
    return { ok: true, live, liveGrants }
  }

  private async dispatch(action: ActionRecord, confirmer: UserPrincipal, stillAllowed: (sessionId?: string) => boolean, origin: StoredOrigin, signal?: AbortSignal, localConfirmAt?: number): Promise<DispatchOutcome> {
    const args = action.args
    if (action.tool === 'risk.execute') {
      const host = this.options.risk
      if ((action.auto && !this.ownerAutonomous(action)) || host === undefined || !host.isOwner(confirmer.id)) return { state: 'rejected', detail: { reason: 'owner_confirmation_required' } }
      const stale = this.staleReason(action); if (stale !== undefined) return { state: 'rejected', detail: { reason: 'stale' }, error: { code: 'conflict', message: stale } }
      try {
        const computer = strArg(args, 'operation') === 'computer.use'
        // The supervisor host can substitute its own control signal. Preserve the
        // original (including voice cancellation) and live fence across AX awaits.
        const dispatchAction = computer ? { ...action, computerUseDispatch: {
          ...(signal ? { signal } : {}), ...(!action.auto && localConfirmAt !== undefined ? { localConfirmAt } : {}),
          allowed: () => this.checkAuthority(action, confirmer, { workspaceId: action.workspaceId }, signal).ok
            && host.isOwner(confirmer.id) && this.staleReason(action) === undefined && (!action.auto || this.ownerAutonomous(action)),
        } } : action
        const result = await host.execute(dispatchAction, confirmer, signal)
        if (Buffer.byteLength(JSON.stringify(result)) > 60 * 1024) throw new Error('Risk outcome exceeds bound')
        if (computer && result.action !== 'observe' && (result.outcome !== 'verified' || result.ok !== true || result.dispatch !== 'acknowledged')) {
          return { state: 'unknown', detail: { result }, error: { code: 'unavailable', message: 'The screen action could not be verified. Observe again before deciding. Xerxes will not retry it.' } }
        }
        return { state: 'accepted', detail: { result } }
      } catch (e) {
        // A typed refusal happens before any side effect, so it is a definite "nothing ran".
        if (e instanceof Error && e.name === 'RiskActionRefused') return { state: 'rejected', detail: { reason: 'refused' }, error: { code: 'conflict', message: e.message.slice(0, 400) } }
        this.options.onError?.(e, 'risky action outcome unknown'); return { state: 'unknown', detail: { reason: 'execution_outcome_unknown' } }
      }
    }
    if (WORKSPACE_ACTUATOR_TOOLS.has(action.tool)) {
      const auth = this.checkAuthority(action, confirmer, { workspaceId: action.workspaceId }, signal); if (!auth.ok) return auth.outcome
      const root = this.options.resolveWorkspaceRoot?.(action.workspaceId)
      if (!root?.trim()) return { state: 'rejected', detail: { reason: 'unavailable' }, error: { code: 'unavailable', message: 'Direct workspace execution is not configured for this workspace.' } }
      try {
        const result = action.tool === 'workspace.write'
          ? await executeWorkspaceWrite(root, { path: strArg(args, 'path') ?? '', content: typeof args.content === 'string' ? args.content : '', ...(typeof args.create_dirs === 'boolean' ? { create_dirs: args.create_dirs } : {}) })
          : action.tool === 'workspace.edit'
            ? await executeWorkspaceEdit(root, { path: strArg(args, 'path') ?? '', old_text: typeof args.old_text === 'string' ? args.old_text : '', new_text: typeof args.new_text === 'string' ? args.new_text : '', ...(typeof args.replace_all === 'boolean' ? { replace_all: args.replace_all } : {}) })
            : await executeWorkspaceRun(root, {
                ...(strArg(args, 'command') === undefined ? {} : { command: strArg(args, 'command')! }),
                ...(Array.isArray(args.args) ? { args: args.args.filter((i): i is string => typeof i === 'string') } : {}),
                ...(strArg(args, 'script') === undefined ? {} : { script: strArg(args, 'script')! }),
                ...(strArg(args, 'cwd') === undefined ? {} : { cwd: strArg(args, 'cwd')! }),
                ...(typeof args.timeout_seconds === 'number' ? { timeout_seconds: args.timeout_seconds } : {}),
              }, { ...(signal === undefined ? {} : { signal }) })
        return { state: 'accepted', detail: { result: result as unknown as Readonly<Record<string, unknown>> } }
      } catch (e) { return { state: 'rejected', detail: { reason: 'refused' }, error: { code: 'forbidden', message: e instanceof Error ? e.message : String(e) } } }
    }
    if (SWARM_ACTION_TOOLS.has(action.tool)) {
      const auth = this.checkAuthority(action, confirmer, { workspaceId: action.workspaceId }, signal); if (!auth.ok) return auth.outcome
      const swarm = this.options.swarm
      if (swarm === undefined) return { state: 'rejected', detail: { reason: 'unavailable' }, error: { code: 'unavailable', message: 'Immortals Swarm control is not configured for this workspace.' } }
      try {
        const rawMode = strArg(args, 'workspace_mode'), mode = rawMode === 'inherit' || rawMode === 'share' || rawMode === 'branch' ? rawMode : undefined
        const model = strArg(args, 'model'), channel = strArg(args, 'channel')
        const result = action.tool === 'swarm.launch'
          ? await swarm.launch({ workspaceId: action.workspaceId, name: strArg(args, 'name') ?? '', brief: strArg(args, 'brief') ?? '', ...(mode === undefined ? {} : { workspaceMode: mode }), ...(model === undefined ? {} : { model }) }, signal)
          : await swarm.post({ workspaceId: action.workspaceId, text: strArg(args, 'text') ?? '', ...(channel === undefined ? {} : { channel }) }, signal)
        return { state: 'accepted', detail: { result } }
      } catch (e) { return { state: 'rejected', detail: { reason: 'refused' }, error: { code: 'unavailable', message: e instanceof Error ? e.message : String(e) } } }
    }

    const target = { workspaceId: action.workspaceId, ...(action.sessionId === undefined ? {} : { sessionId: action.sessionId }) }
    const principal: HubPrincipal = { kind: 'agent', id: SUPERVISOR_PRINCIPAL_ID, displayName: SUPERVISOR_DISPLAY_NAME, onBehalfOf: action.requestedBy }
    let step = 0
    const send = async (command: HubCommandAction, sessionId: string | undefined, cmdArgs: Record<string, unknown>): Promise<StepResult> => {
      if (!stillAllowed(sessionId)) {
        return { state: 'rejected', error: { code: 'forbidden', message: 'Automatic dispatch is no longer allowed for this task.' } }
      }
      const stepTarget = { workspaceId: action.workspaceId, ...(sessionId === undefined ? {} : { sessionId }) }
      const auth = this.checkAuthority(action, confirmer, stepTarget, signal); if (!auth.ok) return { state: 'rejected', ...(auth.outcome.error === undefined ? {} : { error: auth.outcome.error }) }
      const resource = sessionId === undefined ? ({ type: 'workspace', workspaceId: action.workspaceId } as const) : ({ type: 'session', workspaceId: action.workspaceId, sessionId } as const)
      const delegated: HubGrant[] = [{ principalId: SUPERVISOR_PRINCIPAL_ID, resource, effect: 'allow', scopes: [...delegatedScopes(auth.live, auth.liveGrants, stepTarget, this.clock())] }]
      const context: AuthenticatedContext = { principal, grants: delegated, browserSessionId: `supervisor:${action.id}`, actor: supervisorActor(action.requestedBy, confirmer.id) }
      try {
        const res = await this.options.overlay.run(delegated, () => this.options.execute(context, { workspace_id: action.workspaceId, ...(sessionId === undefined ? {} : { session_id: sessionId }), command_id: `${action.idempotencyKey}:${step++}`, action: command, args: cmdArgs }))
        return { state: res.state === 'accepted' || res.state === 'rejected' ? res.state : 'unknown', ...(res.result === undefined ? {} : { result: res.result }), ...(res.error === undefined ? {} : { error: { code: res.error.code, message: res.error.message } }) }
      } catch (error) {
        if (error instanceof HubProtocolError) return { state: 'rejected', error: { code: error.code, message: error.message } }
        this.options.onError?.(error, 'supervisor dispatch')
        return { state: 'unknown', error: { code: 'internal', message: 'The dispatch failed after it may have been sent.' } }
      }
    }
    const done = (result: StepResult, detail: Record<string, unknown>): DispatchOutcome => {
      if (result.state !== 'unknown') return { state: result.state, detail, ...(result.error === undefined ? {} : { error: result.error }) }
      const verification = this.verifyOutcome(action, typeof detail.session_id === 'string' ? detail.session_id : action.sessionId)
      return { state: 'unknown', detail: { ...detail, verification }, error: { code: result.error?.code ?? 'unavailable', message: unknownOutcomeMessage(verification, result.error?.message) } }
    }
    const text = strArg(args, 'text') ?? ''
    switch (action.tool) {
      case 'task.start': {
        let sessionId = action.sessionId, opened = false
        const runtime = strArg(args, 'runtime'), preset = strArg(args, 'preset')
        if (sessionId === undefined) {
          const open = await send('session.open', undefined, preset === undefined ? {} : { agent_id: preset })
          if (open.state !== 'accepted') return done(open, { step: 'open' })
          if (typeof open.result?.session_id !== 'string' || !open.result.session_id) return done({ state: 'unknown', error: { code: 'internal', message: 'The new task id was not reported.' } }, { step: 'open' })
          sessionId = open.result.session_id; opened = true
        }
        if (runtime === 'claude-code' || runtime === 'codex' || runtime === 'antigravity') {
          const conn = await send('acp.connect', sessionId, { agent_id: runtime })
          if (conn.state !== 'accepted') return done(conn, { step: 'acp.connect', session_id: sessionId, session_opened: opened, runtime })
        }
        // Noted before sending, because a short task can end before the send returns.
        let undo: (() => void) | undefined
        try { undo = this.options.expectTaskReport?.({ owner: action.requestedBy, thread: action.threadId, workspace: action.workspaceId, origin }, sessionId) }
        catch (e) { this.options.onError?.(e, 'task report') }
        const sent = await send('turn.submit', sessionId, { text })
        if (sent.state === 'rejected') { try { undo?.() } catch (e) { this.options.onError?.(e, 'task report') } }
        return done(sent, { session_id: sessionId, session_opened: opened, ...(runtime === undefined ? {} : { runtime }) })
      }
      case 'task.steer': { const r = await send('turn.steer', action.sessionId, { text }); return done(r, { delivered: r.result?.delivered === true }) }
      case 'task.stop': {
        const paused = delegatedScopes(this.currentHuman(confirmer), this.options.identity.grantsFor(confirmer.id), target, this.clock()).has('goal.write') && (await send('goal.set', action.sessionId, { input: 'pause' })).state === 'accepted'
        const cancel = await send('turn.cancel', action.sessionId, {})
        return done(cancel, { requested: true, stopped: cancel.state === 'accepted' && cancel.result?.cancelled === true, goal_paused: paused, cascade_requested: args.cascade === true, cascade_applied: false })
      }
      case 'agent.message': { const r = await send('subagent.message', action.sessionId, { task: strArg(args, 'agent_id') ?? '', message: text }); return done(r, { delivered: r.result?.delivered === true }) }
      case 'goal.set': return done(await send('goal.set', action.sessionId, { input: goalInput(args) }), {})
      case 'model.set': { const p = strArg(args, 'provider_profile'); return done(await send('model.set', action.sessionId, { model: strArg(args, 'model') ?? '', ...(p === undefined ? {} : { provider_profile: p }) }), {}) }
      default: return { state: 'rejected', detail: { reason: 'unsupported' }, error: { code: 'unsupported', message: `Unsupported action ${action.tool}` } }
    }
  }
}

/** Larger requests cannot be read properly on a phone, so they are confirmed on this computer. */
export const REMOTE_REVIEW_MAX_BYTES = 4096

/** Every argument in full. The card already names the workspace and the task. */
const reviewDetail = (a: ActionRecord): string => Object.entries(a.args).filter(([key]) => key !== 'workspace_id' && key !== 'task_id')
  .map(([key, value]) => `${key}: ${typeof value === 'string' ? value : JSON.stringify(value)}`).join('\n')

export function goalInput(args: JsonObject): string {
  const objective = strArg(args, 'objective') ?? ''
  const lines = (Array.isArray(args.criteria) ? args.criteria : []).flatMap(i => typeof i === 'object' && i !== null && !Array.isArray(i) && typeof (i as Record<string, unknown>).description === 'string' ? [`- ${(i as Record<string, unknown>).description}`] : [])
  const text = lines.length === 0 ? objective : `${objective}\n\nDone when:\n${lines.join('\n')}`
  return text.length <= 4000 ? text : text.slice(0, 4000)
}

/** Masks before cutting: a key cut in half is no longer recognizable. The full request stays in the action's arguments. */
const maskedClip = (text: string, max: number): string => flatClip(redactCredentials(text), max)

const SUMMARIZERS: Readonly<Record<ActionTool, (args: JsonObject, task: string, text: string) => string>> = {
  'risk.execute': args => `Owner confirmation required for this exact risky action: ${canonicalJson(args)}`,
  'task.start': (args, task, text) => {
    const rt = strArg(args, 'runtime'), rtLabel = rt === 'claude-code' || rt === 'codex' || rt === 'antigravity' ? `${rt} ` : ''
    return args.task_id === undefined ? `Start a new ${rtLabel}task: ${text}` : `Start a new ${rtLabel}turn in ${task}: ${text}`
  },
  'task.steer': (_args, task, text) => `Steer ${task}: ${text}`,
  'task.stop': (args, task) => `Pause the goal and stop the current turn of ${task}${args.cascade === true ? ' and ask its agents to stop' : ''}.`,
  'agent.message': (args, task, text) => `Message agent ${flatClip(strArg(args, 'agent_id') ?? '', 60)} in ${task}: ${text}`,
  'goal.set': (args, task) => `Set the goal of ${task}: ${maskedClip(strArg(args, 'objective') ?? '', 160)}`,
  'model.set': (args, task) => `Change the model of ${task} to ${flatClip(strArg(args, 'model') ?? '', 80)} (${flatClip(strArg(args, 'provider_profile') ?? '', 60)}), for this task only.`,
  'workspace.write': args => `Write workspace file ${flatClip(strArg(args, 'path') ?? '', 120)}`,
  'workspace.edit': args => `Edit workspace file ${flatClip(strArg(args, 'path') ?? '', 120)}`,
  'workspace.run': args => {
    const cwd = strArg(args, 'cwd'), suffix = cwd ? ` in ${flatClip(cwd, 40)}` : '', script = strArg(args, 'script')
    if (script !== undefined) return `Run workspace script${suffix}: ${maskedClip(script, 140)}`
    const cmd = flatClip(strArg(args, 'command') ?? '', 40), argv = Array.isArray(args.args) ? args.args.filter((i): i is string => typeof i === 'string').join(' ') : ''
    return `Run workspace command${suffix}: ${maskedClip(argv ? `${cmd} ${argv}` : cmd, 140)}`
  },
  'swarm.launch': args => `Launch swarm worker "${flatClip(strArg(args, 'name') ?? '', 24)}": ${maskedClip(strArg(args, 'brief') ?? '', 120)}`,
  'swarm.post': args => `Post to swarm board${strArg(args, 'channel') ? ` (#${flatClip(strArg(args, 'channel')!, 32)})` : ''}: ${maskedClip(strArg(args, 'text') ?? '', 140)}`,
}
const summarize = (tool: ActionTool, args: JsonObject, title: string | undefined): string =>
  SUMMARIZERS[tool](args, title === undefined ? 'the task' : `“${maskedClip(title, 60)}”`, maskedClip(strArg(args, 'text') ?? '', 160))

export type { SupervisorEventType }
