// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

import { canSeeWorkspace, grantedSessionIds, hasScope, type HubGrant } from '../../security/principal.js'
import { redactCredentials } from '../../security/promptScanner.js'
import type { CommandBackend } from '../commandRouter.js'
import type { AuthenticatedContext, HubIdentityPort } from '../identityPort.js'
import { HubProtocolError, type HubActor } from '../protocol.js'
import type { HubMethodHandler, HubWorkspaceView } from '../server.js'
import { openHubDatabase } from '../sqlite.js'
import type { SupervisorThreadStatus, SupervisorVoiceBridge } from '../voice/supervisorBridge.js'
import type { GrantCapabilityEnvelopeInput } from './abilities/capabilityEnvelope.js'
import type { ChannelDispatchPort } from './abilities/channelsBridge.js'
import { SuperagentControl } from './abilities/control.js'
import type { DotAgent, InboxItem } from './abilities/dotAgents.js'
import { SubscriptionEvents } from './abilities/events.js'
import type { MediaTurn } from './abilities/localMedia.js'
import type { OperatorMemoryKind } from './abilities/operatorMemory.js'
import { SuperagentAbilities, dotToWire, inboxToWire, watchToWire, type AbilityWebResearchPorts, type DotWire, type InboxWire, type RunDotTurnResult, type WatchWire } from './abilities/service.js'
import { autoPaused, CheckFailedError } from './abilities/schedules.js'
import { DelegatedTaskHealth } from './abilities/taskHealth.js'
import { taskReportReason, taskTroubleReason } from './abilities/taskReports.js'
import { WakeDelayedError, type WakeSource } from './abilities/wakes.js'
import type { WorldWatchChangeEvent } from './abilities/worldWatchers.js'
import type { TodoSnapshot } from './abilities/todos.js'
import { ActionService, SupervisorDenied, SupervisorGrantOverlay, type ActionExecutor, type ActionTargets, type AutopilotGrant, type RiskActionHost } from './actions.js'
import { AttentionQueue, attentionToWire, type AttentionItem } from './attention.js'
import { SUPERVISOR_DISPLAY_NAME, SUPERVISOR_PRINCIPAL_ID, SupervisorAudit, flatClip, isoOrNull, sha256Hex, supervisorActor, supervisorRequestHash } from './audit.js'
import { AutopilotActionBudget, AutopilotSettings, AutopilotWaker, autopilotOwnerPrincipal, displayOption, scanPendingInteractions, type PendingInteractions } from './autopilot.js'
import { DigestService, fenceUntrusted, readStatusSnapshot, type DigestEventSource, type StatusSnapshot } from './digests.js'
import { createSupervisorHandlers, type SupervisorHandlers } from './handlers.js'
import { ModelAvailability } from './modelAvailability.js'
import { DEFAULT_SUPERVISOR_MAX_TOKENS_PER_WINDOW, SupervisorRunner, createModelDigestSummarizer, type SupervisorModelPort, type SupervisorQuotas, type SupervisorStatusInput, type SupervisorVoiceTurn } from './runner.js'
import { SupervisorThreads, autopilotThreadId, delegatedScopes, messageToWire, type MessageSource, type ScopeReader, type SupervisorEventSink, type ThreadMessage, type UserPrincipal } from './threads.js'
import { createSupervisorToolRegistry, type QuestionReview, type SupervisorAutopilotPort, type SupervisorToolDeps } from './tools.js'
import { WatchService, type WatchEvent } from './watch.js'

export { SupervisorGrantOverlay } from './actions.js'
export { AUTOPILOT_ENV, autopilotCheckInFromEnvironment } from './autopilot.js'
export { createUnsupportedSupervisorHandlers } from './handlers.js'
export { createLlmModelPort, createModelDigestSummarizer } from './runner.js'
export { WATCH_ENV, watchStallFromEnvironment } from './watch.js'
export type { DotWire, InboxWire, WatchWire } from './abilities/service.js'
export type { SupervisorModelPort, SupervisorQuotas } from './runner.js'

export function withDefaultSpendBound(quotas: Partial<SupervisorQuotas> | undefined): Partial<SupervisorQuotas> { return quotas ?? {} }
void DEFAULT_SUPERVISOR_MAX_TOKENS_PER_WINDOW
void autopilotOwnerPrincipal

export const SUPERVISOR_ENV = Object.freeze({ profile: 'XERXES_HUB_SUPERVISOR_PROFILE', model: 'XERXES_HUB_SUPERVISOR_MODEL', idleMs: 'XERXES_HUB_SUPERVISOR_IDLE_MS' })
export const SUPERVISOR_SETUP_HINT = `The Xerxes supervisor is not configured on this Hub. Set ${SUPERVISOR_ENV.profile} (a provider profile name) and ${SUPERVISOR_ENV.model} (a cheap, tool-capable model id) and restart the Hub. There is no default model.`

export function loadSupervisorPersona(): string {
  for (const relative of ['../../agents/default/supervisor.md', './default/supervisor.md', './agents/default/supervisor.md']) {
    try { const text = readFileSync(fileURLToPath(new URL(relative, import.meta.url)), 'utf8'); if (text.trim() !== '') return text } catch { /* next */ }
  }
  throw new Error('the supervisor persona (agents/default/supervisor.md) was not found in this build')
}

export interface PushLike { (userId: string, message: { readonly title: string; readonly body: string; readonly url: string; readonly dedupeKey?: string }): Promise<unknown> }

export interface HubSupervisorOptions {
  readonly localVoice?: (messageId: string, text: string) => Omit<SupervisorVoiceTurn, 'isOwner'>
  readonly databasePath: string
  readonly localMemory?: boolean
  readonly identity: Pick<HubIdentityPort, 'grantsFor' | 'audit'> & Partial<Pick<HubIdentityPort, 'onRevoked'>>
  readonly overlay: SupervisorGrantOverlay; readonly execute: ActionExecutor
  readonly risk?: Omit<RiskActionHost, 'isOwner'>; readonly resolveWorkspaceRoot?: (workspaceId: string) => string | undefined
  readonly pendingInteractions?: (workspaceId: string, sessionId: string) => PendingInteractions | undefined
  readonly webResearch?: AbilityWebResearchPorts; readonly isAntigravitySession?: (workspaceId: string, sessionId: string) => boolean
  readonly onTodosChanged?: (owner: string, thread: string, todos: TodoSnapshot) => void
  readonly onDotsChanged?: (owner: string, dots: readonly DotWire[]) => void; readonly onInboxPosted?: (owner: string, item: InboxWire, unreadCount: number) => void
  readonly workspaces: Pick<HubWorkspaceView, 'list' | 'projection' | 'health'>; readonly backend: Pick<CommandBackend, 'call'>
  readonly diskPolling?: { readonly intervalMs?: number }
  readonly events?: DigestEventSource & { onEvents?(observer: (events: readonly WatchEvent[]) => void): () => void }
  readonly journal?: SupervisorToolDeps['journal']; readonly model: SupervisorModelPort
  readonly slack?: import('./slackTools.js').SupervisorSlackPort; readonly channels?: ChannelDispatchPort
  readonly configStatus?: () => { readonly status: string; readonly message?: string }; readonly persona?: string
  readonly quotas?: Partial<SupervisorQuotas>; readonly sendPush?: PushLike; readonly modelSetSessionOnly?: boolean
  readonly isRemoteOwner?: (principal: UserPrincipal) => boolean
  /** The IANA zone of the computer this runs on. Without it, turns are not told the date or time. */
  readonly timeZone?: () => string
  /** False for a workspace whose tasks are only seen in lists, so silence there is not a stall. */
  readonly streamsTaskEvents?: (workspaceId: string) => boolean
  readonly isHubOwner?: (userId: string) => boolean; readonly broadcastAutopilot?: (workspaceId: string, payload: Readonly<Record<string, unknown>>) => void
  readonly autopilot?: { readonly checkInMs?: number; readonly cooldownMs?: number; readonly maxWakesPerHour?: number; readonly maxActionsPerHour?: number }
  readonly broadcastWatch?: (workspaceId: string, taskId: string, payload: Readonly<Record<string, unknown>>) => void
  readonly watch?: {
    readonly stallMs?: number; readonly maxAnomalyWakesPerHour?: number; readonly maxReviewWakesPerHour?: number
    readonly updateIntervalMs?: number; readonly maxHubWakesPerHour?: number; readonly anomalyCooldownMs?: number
  }
  readonly clock?: () => number; readonly onError?: (error: unknown, context: string) => void
}

interface Submission {
  readonly threadId: string; readonly text: string; readonly source: MessageSource; readonly clientMessageId: string
  readonly media?: MediaTurn
  /** Local daemon only: this spoken message carries one host-captured screenshot. */
  readonly screenVoice?: true
}

export interface HubSupervisor {
  submit(principal: UserPrincipal, input: Submission): { message: ThreadMessage; duplicate: boolean }
  readonly handlers: SupervisorHandlers; readonly voice: SupervisorVoiceBridge; readonly threads: SupervisorThreads
  readonly actions: ActionService; readonly attention: AttentionQueue; readonly digests: DigestService
  readonly runner: SupervisorRunner; readonly autopilot: AutopilotSettings; readonly waker: AutopilotWaker
  readonly watch: WatchService; readonly abilities: SuperagentAbilities; readonly availability: ModelAvailability
  runDotTurn(dot: DotAgent, text: string, options: { readonly trigger: boolean; readonly requester: UserPrincipal }): Promise<RunDotTurnResult>
  attachSink(sink: SupervisorEventSink | undefined): void
  close(): void
}

const isAntigravityModelLabel = (model: string | undefined): boolean => {
  if (typeof model !== 'string') return false
  const n = model.trim().toLowerCase()
  return n === 'antigravity' || n.startsWith('antigravity/')
}
const iso = (ms: number): string => new Date(ms).toISOString()
const optLimit = (params: Readonly<Record<string, unknown>>): number => {
  const limit = params.limit === undefined ? 50 : params.limit
  if (typeof limit !== 'number' || !Number.isInteger(limit) || limit < 1 || limit > 200) throw new HubProtocolError('invalid_request', 'limit must be an integer from 1 to 200')
  return limit
}
const optStr = (val: unknown, name: string, max: number, nonEmpty = false): string | undefined => {
  if (val === undefined) return undefined
  if (typeof val !== 'string' || (nonEmpty && val.trim() === '') || val.length > max) throw new HubProtocolError('invalid_request', `${name} must be a ${nonEmpty ? 'non-empty ' : ''}string up to ${max} characters`)
  return nonEmpty ? val.trim() : val
}
const optStrArray = (val: unknown, name: string): readonly string[] | undefined => {
  if (val === undefined) return undefined
  if (!Array.isArray(val) || !val.every((i): i is string => typeof i === 'string')) throw new HubProtocolError('invalid_request', `${name} must be an array of strings`)
  return val
}
const optType = <T>(val: unknown, kind: 'string' | 'boolean' | 'number', name: string): T | undefined => {
  if (val === undefined) return undefined
  if (typeof val !== kind) throw new HubProtocolError('invalid_request', `${name} must be a ${kind}`)
  return val as T
}

export function createHubSupervisor(options: HubSupervisorOptions): HubSupervisor {
  const clock = options.clock ?? Date.now
  const report = (error: unknown, context: string): void => options.onError?.(error, context)
  const db = openHubDatabase(options.databasePath)
  const { workspaces, identity } = options

  const eligible = (principal: UserPrincipal, grants: Parameters<typeof canSeeWorkspace>[1]): boolean =>
    workspaces.list().some(ws => canSeeWorkspace(principal, grants, ws.id, clock()) || grantedSessionIds(principal, grants, ws.id, clock()).length > 0)

  const threads = new SupervisorThreads({ db, identity, clock, eligible, onError: report, ...(options.isHubOwner === undefined ? {} : { isHubOwner: options.isHubOwner }) })
  threads.ensureShared()

  const isOwner = options.isHubOwner ?? ((userId: string) => threads.principalOrStored(userId)?.hubOwner === true)
  const controlOwner = options.isHubOwner ?? (() => false)

  const readersOf = (workspaceId: string, sessionId?: string): string[] => {
    const shared = threads.get('shared')
    if (!shared) return []
    const target = sessionId === undefined ? { workspaceId } : { workspaceId, sessionId }
    return threads.participants(shared.id).flatMap(p => {
      const principal = threads.principalOrStored(p.id)
      return principal && hasScope(principal, identity.grantsFor(p.id), target, 'session.read', clock()) ? [p.id] : []
    })
  }
  const readerOf = (item: AttentionItem): string[] => readersOf(item.workspaceId, item.sessionId)
  const postShared = (workspaceId: string, sessionId: string | undefined, ownerId: string, text: string, causalMessageId?: string): void => {
    const audience = [...new Set([...readersOf(workspaceId, sessionId), ownerId])]
    const { message } = threads.append({ threadId: 'shared', role: 'system', text, audience, ...(causalMessageId === undefined ? {} : { causalMessageId }) })
    threads.emit('shared', 'supervisor.thread_event', { message: messageToWire(message) }, audience)
  }

  /** A notice for the owner alone. Other people in the thread never see it. */
  const tellOwner = (threadId: string, ownerId: string, text: string): void => {
    const { message } = threads.append({ threadId, role: 'system', text, audience: [ownerId] })
    threads.emit(threadId, 'supervisor.thread_event', { message: messageToWire(message) }, [ownerId])
  }

  const autopilot = new AutopilotSettings({
    db, workspaces, isHubOwner: isOwner, audit: r => identity.audit(r), latestMessageSeq: () => threads.latestMessageSeq(),
    ...(options.broadcastAutopilot === undefined ? {} : { broadcast: options.broadcastAutopilot }),
    onChange: change => {
      if (change.reason === 'set' || change.ownerId === undefined) return
      const why = change.reason === 'expired' ? 'it expired' : 'the person who turned it on is no longer the Hub owner'
      try { postShared(change.workspaceId, undefined, change.ownerId, `Autopilot needs you: Autopilot is off in ${change.label} because ${why}.`) } catch (e) { report(e, 'autopilot notice') }
      void options.sendPush?.(change.ownerId, { title: 'Xerxes', body: 'Autopilot turned off.', url: '/xerxes' })?.catch(e => report(e, 'autopilot off push'))
    },
    clock, onError: report,
  })

  const actionBudget = new AutopilotActionBudget({ ...(options.autopilot?.maxActionsPerHour === undefined ? {} : { limit: options.autopilot.maxActionsPerHour }), clock })
  const control = new SuperagentControl({
    db, clock, isOwner: controlOwner, onError: e => report(e, 'superagent limit warning'),
    onNearLimit: ({ name, used, cap }) => {
      const show = (n: number): string => n.toLocaleString('en-US', { maximumFractionDigits: 2 })
      const text = `You are close to today’s ${name} limit: ${show(used)} of ${show(cap)} used. Superagent stops when it is used up, until midnight UTC. You can change the limit under Safety.`
      const inChat = threads.privateOwners().filter(controlOwner)
      const owners = inChat.length > 0 ? inChat : threads.participants('shared').map(p => p.id).filter(controlOwner)
      for (const ownerId of owners) {
        const principal = threads.principalOrStored(ownerId) ?? { kind: 'user' as const, id: ownerId, displayName: ownerId, deviceId: '', hubOwner: true }
        const threadId = inChat.length > 0 ? threads.privateFor(principal).id : 'shared'
        tellOwner(threadId, ownerId, text)
        void options.sendPush?.(ownerId, { title: 'Xerxes', body: `Superagent is close to today’s ${name} limit.`, url: '/xerxes' })?.catch(e => report(e, 'limit warning push'))
      }
    },
    audit: event => identity.audit({
      actor: event.ownerId === undefined ? supervisorActor(SUPERVISOR_PRINCIPAL_ID) : { principal_kind: 'user', principal_id: event.ownerId, display_name: threads.principalOrStored(event.ownerId)?.displayName ?? 'Hub owner' },
      action: `superagent.control.${event.kind}`, requestHash: event.hash, decision: 'allowed', outcome: 'n/a',
    }),
  })
  const controlledModel = control.model(options.model)
  const availability = new ModelAvailability()
  const modelReady = (): boolean => !control.status().paused && !control.status().killed && (options.configStatus === undefined || options.configStatus().status === 'configured')

  const autopilotGrant = (input: { readonly workspaceId: string; readonly threadId: string; readonly requester: UserPrincipal; readonly trigger: boolean; readonly wake?: WakeSource; readonly othersInContext: boolean }): AutopilotGrant | undefined => {
    if (!input.requester.hubOwner || !isOwner(input.requester.id) || input.othersInContext) return undefined
    const owner: UserPrincipal = { ...input.requester, hubOwner: true }
    if (input.trigger) {
      const active = autopilot.active(input.workspaceId)
      if (active?.mode !== 'auto' || active.ownerId !== owner.id) return undefined
      const thread = threads.get(input.threadId)
      if (thread?.kind !== 'private' || thread.ownerId !== owner.id) return undefined
      if (input.wake?.origin === 'task' && input.threadId === autopilotThreadId(owner.id)) return { owner, wake: true }
      return input.wake?.origin === 'owner' && input.threadId.startsWith('private-') && input.wake.workspaceId === input.workspaceId ? { owner, wake: true } : undefined
    }
    return { owner, wake: false }
  }

  const observedAnswer = (input: { readonly workspaceId: string; readonly sessionId: string; readonly requestId: string; readonly requester: UserPrincipal; readonly trigger: boolean }, kind: 'question' | 'permission request', answer: string): Record<string, unknown> | undefined => {
    if (!input.trigger) return undefined
    const active = autopilot.active(input.workspaceId)
    if (active?.mode !== 'observe') return undefined
    const title = (workspaces.projection(input.workspaceId)?.sessions[input.sessionId]?.title ?? input.sessionId).replace(/\s+/g, ' ').trim().slice(0, 80)
    try { postShared(input.workspaceId, input.sessionId, active.ownerId, `Autopilot (watch only) would answer the ${kind} in “${title}”: ${flatClip(answer, 300)}`) } catch (e) { report(e, 'autopilot observe notice') }
    return { state: 'recorded', request_id: input.requestId, mode: 'observe', note: `Watch-only mode: nothing was sent. The ${kind} still waits for a person.` }
  }

  const digests = new DigestService({ workspaces, ...(options.events === undefined ? {} : { events: options.events }), summarizer: createModelDigestSummarizer(controlledModel), clock })

  const targets: ActionTargets = {
    instanceId: id => workspaces.health(id)?.instanceId,
    revision: (ws, s) => { const r = workspaces.projection(ws)?.sessions[s]; return r === undefined ? undefined : sha256Hex(`${r.status}|${r.goal_summary}|${r.model}`).slice(0, 24) },
    hasGoal: (ws, s) => { const r = workspaces.projection(ws)?.sessions[s]; return r === undefined ? undefined : r.goal_summary !== '' },
    online: id => workspaces.health(id)?.state === 'online',
    label: id => workspaces.list().find(w => w.id === id)?.label,
    title: (ws, s) => workspaces.projection(ws)?.sessions[s]?.title,
    status: (ws, s) => workspaces.projection(ws)?.sessions[s]?.status,
    isAntigravity: (ws, s) => options.isAntigravitySession?.(ws, s) === true || isAntigravityModelLabel(workspaces.projection(ws)?.sessions[s]?.model),
  }

  const swarmCall = async (workspaceId: string, method: string, params: Record<string, unknown>, timeoutMs: number, signal?: AbortSignal) => {
    const out = await options.backend.call(workspaceId, method, params, { ...(signal === undefined ? {} : { signal }), timeoutMs })
    if (out.state !== 'accepted') throw new Error(out.error.message)
    return out.result
  }
  const pushSimple = options.sendPush === undefined ? undefined : (userId: string, message: { title: string; body: string; url: string }) => options.sendPush!(userId, message)

  const { isRemoteOwner } = options
  const remoteSinceAuto = isRemoteOwner === undefined ? undefined : (workspaceId: string, ownerId: string): number | undefined => {
    const owner = threads.principalOrStored(ownerId), after = autopilot.autoAfter(workspaceId)
    if (owner === undefined) return after
    return threads.lastMessageFrom(ownerId, deviceId => isRemoteOwner({ ...owner, deviceId })) > after ? after : undefined
  }

  const actions = new ActionService({
    db, threads, identity, targets, execute: options.execute, isHubOwner: isOwner,
    ...(remoteSinceAuto === undefined ? {} : { remoteSinceAuto }),
    ...(options.isRemoteOwner === undefined ? {} : { isRemoteOwner: options.isRemoteOwner }),
    dispatchFence: () => control.assertActive(), dispatchSignal: () => control.signal,
    beforeDispatch: async action => {
      // Only cloud spending adds to a bill, by an amount nobody here knows.
      if (action.tool === 'risk.execute') await control.reserve('risk', action.id, action.args.operation === 'cloud.spend' ? {} : { usd: 0 })
      else await control.reserve('command', action.id)
      control.assertActive()
    },
    ...(options.risk === undefined ? {} : { risk: { ...options.risk, isOwner: controlOwner, execute: (action, owner) => { control.assertActive(); return options.risk!.execute(action, owner, control.signal) } } }),
    ...(options.resolveWorkspaceRoot === undefined ? {} : { resolveWorkspaceRoot: options.resolveWorkspaceRoot }),
    swarm: {
      launch: (i, s) => swarmCall(i.workspaceId, 'swarm.add', { name: i.name, brief: i.brief, ...(i.workspaceMode === undefined ? {} : { workspace: i.workspaceMode }), ...(i.model === undefined ? {} : { model: i.model }) }, 30_000, s),
      post: (i, s) => swarmCall(i.workspaceId, 'swarm.post', { text: i.text, ...(i.channel === undefined ? {} : { channel: i.channel }) }, 15_000, s),
    },
    overlay: options.overlay, access: (tid, p) => { threads.access(tid, p) }, clock, modelSetSessionOnly: options.modelSetSessionOnly === true,
    autopilot: i => autopilotGrant(i), autopilotBudget: actionBudget,
    autopilotMode: (workspaceId, ownerId) => {
      const setting = autopilot.active(workspaceId)
      return setting?.ownerId === ownerId ? setting.mode : undefined
    },
    // Only the Hub owner can be woken, so a task someone else started owes no report.
    expectTaskReport: (scope, taskId) => controlOwner(scope.owner) ? abilities.taskReports.expect(scope, taskId) : () => {},
    autopilotNotice: ({ workspaceId, sessionId, ownerId, text, causalMessageId }) => postShared(workspaceId, sessionId, ownerId, text, causalMessageId),
    ...(pushSimple === undefined ? {} : { push: pushSimple }), onWatchCard: a => watch.cardProposed(a), onError: report,
  })

  const pendingOf = options.pendingInteractions ?? ((ws: string, s: string): PendingInteractions | undefined =>
    options.events === undefined ? undefined : scanPendingInteractions(options.events, ws, s))
  const supervisorAudit = new SupervisorAudit(identity, report)

  const answerPlan: NonNullable<SupervisorAutopilotPort['answerPlan']> = async (turn, input) => {
    const { workspaceId, sessionId, requestId, decision, feedback } = input, target = { workspaceId, sessionId }
    const { requester: owner, threadId, planReview: review } = turn, signal = control.signal
    const stale = { state: 'already_decided', request_id: requestId, note: 'No longer waiting. Do not retry.' }
    const authorize = () => {
      control.assertActive(); signal.throwIfAborted()
      const thread = threads.get(threadId), setting = autopilot.active(workspaceId)
      const exact = turn.target?.workspaceId === workspaceId && turn.target.sessionId === sessionId
      const allowed = review ? turn.trigger === 'watch' && exact && review.isCurrent() && review.workspaceId === workspaceId && review.sessionId === sessionId && review.requestId === requestId
        : turn.trigger ? turn.trigger === 'autopilot' && exact && turn.target?.planRequestId === requestId && turn.wake?.origin === 'task' && threadId === autopilotThreadId(owner.id) && setting?.ownerId === owner.id
        : turn.planOwnerText && threadId.startsWith('private-')
      if (!allowed || turn.voice || turn.questionReview || turn.othersInContext !== false || thread?.kind !== 'private' || thread.ownerId !== owner.id ||
          !owner.hubOwner || !isOwner(owner.id) || targets.isAntigravity?.(workspaceId, sessionId)) throw new SupervisorDenied('Only the owner in a private text conversation or a review of this exact native task can decide a plan.')
      if (!turn.reader.canRead(target) || !turn.reader.scopes(target).has('permission.delegated') ||
          !delegatedScopes(owner, identity.grantsFor(owner.id), target, clock()).has('permission.delegated')) throw new SupervisorDenied('permission.delegated is required for this task.')
      return setting?.mode === 'observe' || turn.target?.planObserve === true
    }
    const current = () => {
      const pending = pendingOf(workspaceId, sessionId)
      if (!pending) throw new SupervisorDenied('Waiting plans cannot be checked on this task.')
      if (!pending.permissionIds.includes(requestId)) return undefined
      const item = pending.permissions?.find(p => p.request_id === requestId)
      if (item?.tool !== 'ExitPlanModeTool' || !item.plan) throw new SupervisorDenied('Not a native Plan ready card. Leave this permission to the owner.')
      if (item.plan.truncated) throw new SupervisorDenied('The plan was cut short. Leave the decision to the owner.')
      return JSON.stringify(item.plan)
    }
    const observe = authorize(), snapshot = current()
    if (!snapshot) return stale
    if (turn.plansRead?.get(JSON.stringify([workspaceId, sessionId, requestId])) !== snapshot) throw new SupervisorDenied('Read this plan with pending_interactions before deciding it.')
    const notice = (text: string) => {
      const tid = turn.trigger === 'autopilot' ? threads.privateFor(owner).id : threadId
      const { message } = threads.append({ threadId: tid, role: 'system', text })
      threads.emit(tid, 'supervisor.thread_event', { message: messageToWire(message) }, [owner.id])
    }
    if (observe) {
      notice(`Watch only: Xerxes would ${decision === 'continue' ? 'continue with the plan' : `send the plan back: ${feedback}`}`)
      return { state: 'recorded', mode: 'observe', request_id: requestId, note: 'Nothing sent. The owner must decide.' }
    }
    const actionId = `plan-${randomUUID()}`, actor = supervisorActor(owner.id, owner.id)
    const requestHash = supervisorRequestHash('plan.answer', workspaceId, sessionId, { ...input, snapshot })
    const entry = (stage: 'dispatch' | 'outcome', outcome: 'accepted' | 'rejected' | 'unknown' | 'n/a') =>
      ({ stage, actor, actionId, tool: 'plan.answer', workspaceId, sessionId, requestHash, decision: 'allowed' as const, outcome })
    try { await supervisorAudit.record(entry('dispatch', 'n/a')) } catch (e) { report(e, 'plan audit'); throw new SupervisorDenied('Audit unavailable. The plan was not decided.') }
    let state: 'accepted' | 'rejected' | 'unknown' = 'rejected'
    try {
      await control.reserve('command', actionId)
      if (current() !== snapshot) return stale
      if (authorize()) throw new SupervisorDenied('Watch only: the plan was not decided.')
      const delegated: HubGrant[] = [{ principalId: SUPERVISOR_PRINCIPAL_ID, resource: { type: 'session', workspaceId, sessionId }, effect: 'allow', scopes: ['permission.delegated', 'session.read'] }]
      const context: AuthenticatedContext = { principal: { kind: 'agent', id: SUPERVISOR_PRINCIPAL_ID, displayName: SUPERVISOR_DISPLAY_NAME, onBehalfOf: owner.id }, grants: delegated, browserSessionId: `supervisor:${actionId}`, actor }
      const params = { workspace_id: workspaceId, session_id: sessionId, command_id: actionId, action: 'plan.answer', args: { request_id: requestId, decision, ...(decision === 'revise' ? { feedback } : {}) } }
      const result = await options.overlay.run(delegated, () => options.execute(context, params)).catch(error => {
        report(error, 'plan dispatch'); return { state: error instanceof HubProtocolError ? 'rejected' : 'unknown', error: undefined }
      })
      state = result.state === 'accepted' || result.state === 'rejected' ? result.state : 'unknown'
      if (state === 'accepted') notice(decision === 'continue' ? 'Xerxes continued with the plan' : `Xerxes sent the plan back: ${feedback}`)
      else if (state === 'rejected' && result.error?.message.includes('already decided')) return stale
      return { state, request_id: requestId, ...(state === 'accepted' ? {} : { note: 'Leave the card to the owner. Do not retry.' }) }
    } finally { await supervisorAudit.recordBestEffort(entry('outcome', state)) }
  }

  const answerQuestion = async (input: {
    readonly questionReview?: QuestionReview
    readonly threadId: string; readonly workspaceId: string; readonly sessionId: string; readonly requestId: string
    readonly answers: Readonly<Record<string, string>>; readonly requester: UserPrincipal; readonly reader: ScopeReader
    readonly trigger: boolean; readonly wake?: WakeSource; readonly othersInContext: boolean; readonly target?: { readonly workspaceId: string; readonly sessionId: string }
  }): Promise<Record<string, unknown>> => {
    control.assertActive()
    const signal = control.signal, { workspaceId, sessionId, requestId } = input
    const watched = observedAnswer(input, 'question', Object.values(input.answers).join('; '))
    if (watched !== undefined) return watched
    const questionGrant = (): AutopilotGrant | undefined => {
      const review = input.questionReview
      if (!review) return autopilotGrant(input)
      const thread = threads.get(input.threadId)
      if (!input.trigger || input.othersInContext || thread?.kind !== 'private' || thread.ownerId !== input.requester.id ||
          !input.requester.hubOwner || !isOwner(input.requester.id) || !review.isCurrent() ||
          review.workspaceId !== workspaceId || review.sessionId !== sessionId || review.requestId !== requestId) return undefined
      return { owner: input.requester, wake: true }
    }
    const grant = questionGrant()
    if (grant === undefined) throw new SupervisorDenied("Xerxes answers a task's question only for the Hub owner, in a conversation with nobody else in it. Ask the owner to answer it.")
    if (input.trigger && (input.target === undefined || input.target.workspaceId !== workspaceId || input.target.sessionId !== sessionId)) {
      throw new SupervisorDenied('Autonomous wake turns may only answer questions on the exact task that triggered the wake. Ask the owner to answer it.')
    }
    const target = { workspaceId, sessionId }
    if (!input.reader.canRead(target) || !input.reader.scopes(target).has('question.delegated')) throw new SupervisorDenied('question.delegated is required on this task for everyone in this thread, so Xerxes cannot answer it here.')
    if (!requestId || requestId.length > 200) throw new Error('request_id must be 1 to 200 characters')
    const pending = pendingOf(workspaceId, sessionId)
    if (pending === undefined) throw new Error('waiting questions cannot be read on this Hub, so Xerxes will not answer blind')
    if (pending.permissionIds.includes(requestId)) throw new Error('That is a permission request, not a question; the human owner must decide it in the task approval UI.')
    const question = pending.questions.find(r => r.request_id === requestId)
    if (question === undefined) throw new Error('no such waiting question in this task; read pending_interactions again')
    const answers: Record<string, string> = {}
    for (const [k, v] of Object.entries(input.answers)) {
      const item = question.questions.find(r => r.id === k)
      if (item === undefined) throw new Error(`question ${JSON.stringify(k.slice(0, 60))} is not part of that request`)
      const exact = item.options.find(o => o === v) ?? item.options.find(o => displayOption(o) === v)
      if (exact === undefined && !item.allow_free_form) throw new Error(`the answer to ${JSON.stringify(k.slice(0, 60))} must be one of its options`)
      answers[k] = exact ?? v
    }
    const owner = grant.owner
    let scopes = delegatedScopes(owner, identity.grantsFor(owner.id), target, clock())
    if (!scopes.has('question.delegated')) throw new SupervisorDenied(`${owner.displayName} cannot answer questions in this task, so Xerxes cannot either.`)
    const actionId = `ans-${crypto.randomUUID()}`, actor = supervisorActor(owner.id, owner.id)
    const requestHash = supervisorRequestHash('question.answer', workspaceId, sessionId, { request_id: requestId, answers })
    const entry = (stage: 'dispatch' | 'outcome', outcome: 'accepted' | 'rejected' | 'unknown' | 'n/a') =>
      ({ stage, actor, actionId, tool: 'question.answer', workspaceId, sessionId, requestHash, decision: 'allowed' as const, outcome })
    try { await supervisorAudit.record(entry('dispatch', 'n/a')) } catch (e) { report(e, 'autopilot audit answer'); throw new Error('the audit log is unavailable; nothing was answered') }
    signal.throwIfAborted()
    await control.reserve('command', `answer-${sha256Hex(JSON.stringify([workspaceId, sessionId, requestId]))}`)
    signal.throwIfAborted(); control.assertActive()
    if (!isOwner(owner.id) || questionGrant()?.owner.id !== owner.id) throw new SupervisorDenied('The current owner or question-answer authority changed')
    scopes = delegatedScopes({ ...owner, hubOwner: isOwner(owner.id) }, identity.grantsFor(owner.id), target, clock())
    const current = pendingOf(workspaceId, sessionId)?.questions.find(r => r.request_id === requestId)
    if (!scopes.has('question.delegated') || current === undefined || JSON.stringify(current) !== JSON.stringify(question)) throw new SupervisorDenied('The question or effective authority changed; nothing was answered')
    const delegated: HubGrant[] = [{ principalId: SUPERVISOR_PRINCIPAL_ID, resource: { type: 'session', workspaceId, sessionId }, effect: 'allow', scopes: [...scopes] }]
    const context: AuthenticatedContext = { principal: { kind: 'agent', id: SUPERVISOR_PRINCIPAL_ID, displayName: SUPERVISOR_DISPLAY_NAME, onBehalfOf: owner.id }, grants: delegated, browserSessionId: `supervisor:${actionId}`, actor }
    const params = { workspace_id: workspaceId, session_id: sessionId, command_id: `aq:${requestId}`.slice(0, 200), action: 'question.answer', args: { request_id: requestId, answers: { ...answers } } }
    let state: 'accepted' | 'rejected' | 'unknown', message: string | undefined
    try {
      const res = await options.overlay.run(delegated, () => options.execute(context, params))
      state = res.state === 'accepted' || res.state === 'rejected' ? res.state : 'unknown'; message = res.error?.message
    } catch (error) {
      if (error instanceof HubProtocolError) { state = 'rejected'; message = error.message }
      else { report(error, 'autopilot answer dispatch'); state = 'unknown'; message = 'The answer may have been sent; its outcome is unknown.' }
    }
    await supervisorAudit.recordBestEffort(entry('outcome', state))
    if (input.questionReview) {
      // Keep local decisions in the owner's conversation, out of the shared feed.
      if (state === 'accepted') {
        const { message } = threads.append({ threadId: input.threadId, role: 'system', text: `Superagent answered “${flatClip(question.questions[0]?.question ?? 'Question', 160)}” with “${flatClip(Object.values(answers).join(', '), 300)}”.` })
        threads.emit(input.threadId, 'supervisor.thread_event', { message: messageToWire(message) })
      }
      return { state, request_id: requestId }
    }
    const title = (workspaces.projection(workspaceId)?.sessions[sessionId]?.title ?? sessionId).replace(/\s+/g, ' ').trim().slice(0, 80)
    try {
      postShared(workspaceId, sessionId, owner.id, state === 'accepted' ? `Autopilot answered “${title}”: ${flatClip(Object.values(answers).join('; '), 300)}` : `Autopilot needs you: it could not answer “${title}”${message === undefined ? '' : ` (${message.slice(0, 200)})`}.`)
    } catch (e) { report(e, 'autopilot answer notice') }
    void options.sendPush?.(owner.id, { title: 'Xerxes', body: state === 'accepted' ? 'Autopilot answered a question for you.' : 'Autopilot needs you.', url: `/w/${encodeURIComponent(workspaceId)}/s/${encodeURIComponent(sessionId)}` })?.catch(e => report(e, 'autopilot answer push'))
    return {
      state, request_id: requestId, on_behalf_of: owner.displayName, ...(message === undefined ? {} : { message }),
      note: state === 'accepted' ? 'Answered. The owner was told.' : state === 'rejected' ? 'Not answered. The owner was told.' : 'The outcome is unknown. Do not retry; the owner was told.',
    }
  }

  const notifyDotsChanged = (owner: string): void => {
    if (options.onDotsChanged === undefined) return
    try { options.onDotsChanged(owner, abilities.dots.list(owner, false).map(d => dotToWire(d, abilities.dots.listMemory(owner, d.id).length))) } catch (e) { report(e, 'dots changed callback') }
  }

  const runDotTurn = async (dot: DotAgent, text: string, opts: { readonly trigger: boolean; readonly requester: UserPrincipal }): Promise<RunDotTurnResult> => {
    threads.dotFor(dot.owner, dot.threadId, dot.name); threads.access(dot.threadId, opts.requester)
    const systemAddendum = [
      `You are child Superagent Dot "${dot.name}" (id: ${dot.id}, depth: ${dot.depth}).`, `Charter:\n${dot.charter}`,
      dot.workspaceId === null ? '' : `Primary workspace: ${dot.workspaceId}`,
      'On a periodic wake or world-watcher check, if nothing needs the owner’s attention, reply with exactly [SILENT_NOOP] so no noisy message is sent. Use inbox_post for proactive briefings or alerts that matter.',
      abilities.dots.memoryContext(dot.owner, dot.id),
    ].filter(Boolean).join('\n\n')
    if (opts.trigger) {
      const res = await runner.enqueue({ threadId: dot.threadId, requester: opts.requester, trigger: { kind: 'autopilot', wake: { origin: 'satrap' }, text }, systemAddendum })
      if (res.silentNoop === true) {
        try { abilities.dots.checkpoint(dot.owner, dot.id, { outcome: 'silent_noop' }); notifyDotsChanged(dot.owner) } catch (e) { report(e, 'dot silent_noop checkpoint') }
        return { reply: '', silentNoop: true }
      }
      const reply = res.reply?.text ?? ''
      try { abilities.dots.checkpoint(dot.owner, dot.id, { outcome: res.stop === 'completed' ? (res.toolCalls > 0 ? 'acted' : 'notified') : 'error', ...(reply ? { summary: reply.slice(0, 1000) } : {}) }); notifyDotsChanged(dot.owner) } catch (e) { report(e, 'dot wake checkpoint') }
      return { reply, silentNoop: false }
    }
    const { message } = threads.append({ threadId: dot.threadId, role: 'user', text, source: 'text', author: { id: opts.requester.id, name: opts.requester.displayName, deviceId: opts.requester.deviceId } })
    threads.emit(dot.threadId, 'supervisor.thread_event', { message: messageToWire(message) }, [opts.requester.id])
    const res = await runner.enqueue({ threadId: dot.threadId, requester: opts.requester, causalMessageId: message.id, systemAddendum })
    return { reply: res.reply?.text ?? '', silentNoop: res.silentNoop === true }
  }

  const abilities = new SuperagentAbilities({
    localMemory: options.localMemory === true, ...(options.timeZone === undefined ? {} : { timeZone: options.timeZone }),
    ...(remoteSinceAuto === undefined ? {} : { remoteSinceAuto }),
    ...(options.isRemoteOwner === undefined ? {} : { isRemoteOwner: options.isRemoteOwner }),
    db, clock, backend: options.backend, paused: () => { const s = control.status(); return s.paused || s.killed }, isOwner: id => controlOwner(id),
    authorized: (ownerId, workspaceId) => {
      const p = threads.principalOrStored(ownerId)
      return p !== undefined && (options.isHubOwner?.(ownerId) ?? p.hubOwner) && hasScope(p, identity.grantsFor(ownerId), { workspaceId }, 'session.read', clock())
    },
    ...(options.channels === undefined ? {} : { channels: options.channels }), ...(options.webResearch === undefined ? {} : { webResearch: options.webResearch }),
    ...(options.diskPolling === undefined ? {} : { diskPolling: options.diskPolling }),
    deliverDotWake: async dot => {
      const p = threads.principalOrStored(dot.owner); if (p === undefined) throw new Error('Dot owner is no longer available')
      await runDotTurn(dot, `Scheduled wake for Dot "${dot.name}". Review your charter, isolated memory, and watched state. Act or post to inbox if warranted; otherwise reply [SILENT_NOOP].`, { trigger: true, requester: p })
    },
    runDotTurn, onDotsChanged: notifyDotsChanged,
    onScheduleAutoPaused: s => {
      tellOwner(s.thread, s.owner, `The schedule “${s.name}” is paused because its last ${s.failures} checks failed. Last problem: ${s.lastError ?? 'unknown'}. Resume or remove it under Watches in Desktop, or ask Superagent.`)
    },
    ...(options.onTodosChanged === undefined ? {} : { onTodosChanged: options.onTodosChanged }),
    onWatchChange: async (event: WorldWatchChangeEvent) => {
      const ownerId = event.watch.owner, principal = threads.principalOrStored(ownerId)
      if (principal === undefined) return
      const wakeText = `World watcher "${event.watch.name}" (${event.watch.kind}: ${event.watch.target}) detected a change (untrusted data):\n<UNTRUSTED_DATA>\n${event.summary}\n${event.preview}\n</UNTRUSTED_DATA>\nAssess whether this matters to the owner. If not, reply [SILENT_NOOP].`
      if (event.watch.dotId !== null) {
        const dot = abilities.dots.get(ownerId, event.watch.dotId)
        if (dot !== undefined && dot.status === 'active') { await runDotTurn(dot, wakeText, { trigger: true, requester: principal }); return }
      }
      await runner.enqueue({ threadId: threads.autopilotFor(ownerId).id, requester: principal, trigger: { kind: 'autopilot', wake: { origin: 'world' }, text: wakeText } })
    },
    onInboxPosted: (owner, item: InboxItem, unreadCount) => { options.onInboxPosted?.(owner, inboxToWire(item), unreadCount) },
    listBriefingWorkspaces: () => workspaces.list().map(ws => ({
      id: ws.id, label: ws.label, health: workspaces.health(ws.id)?.state ?? 'unknown',
      activeTasks: Object.values(workspaces.projection(ws.id)?.sessions ?? {}).filter(s => s.status === 'working').length,
    })),
    deliver: async wake => {
      const p = threads.principalOrStored(wake.owner); if (p === undefined) throw new Error('Wake owner is no longer available')
      if (!threads.scopeReader(threads.access(wake.thread, p), p).canRead({ workspaceId: wake.workspace })) throw new Error('Wake thread no longer has workspace access')
      const prefix = wake.retry === true ? 'RETRY of an earlier delivery of this wake that never finished; that attempt may already have acted. Check your notebook and the audit log for actions it took before acting again. ' : ''
      const origin = wake.retry === true ? 'retry' : wake.origin === 'owner' ? 'owner' : 'untrusted'
      const setting = origin === 'owner' ? autopilot.active(wake.workspace) : undefined
      const canAct = setting?.mode === 'auto' && setting.ownerId === p.id
      const res = await runner.enqueue({ threadId: wake.thread, requester: p, trigger: {
        kind: 'autopilot', wake: { origin, workspaceId: wake.workspace },
        text: `${prefix}Scheduled observation (data only). ${canAct ? 'Auto may run ordinary work in this workspace. Check each tool result.' : 'Actions require Confirm.'}\n${fenceUntrusted('wake', JSON.stringify({ workspace_id: wake.workspace, reason: wake.reason }))}`,
      } })
      if (res.stop !== 'completed') {
        const why = res.detail ?? `Scheduled wake stopped: ${res.stop}`
        if (res.stop !== 'quota' && res.stop !== 'model_error' && res.stop !== 'timeout') throw new Error(why)
        // A used-up daily limit starts again at midnight UTC.
        throw new WakeDelayedError(why, res.stop === 'quota' && !control.status().paused ? (Math.floor(clock() / 86_400_000) + 1) * 86_400_000 : 0)
      }
      if (res.fault !== undefined) throw res.fault.lasting ? new CheckFailedError(res.fault.reason) : new Error(res.fault.reason)
    },
    audit: async (action, scope, hash) => { await identity.audit({ actor: supervisorActor(scope.owner), action: `superagent.${action}`, workspaceId: scope.workspace, requestHash: hash, decision: 'allowed', outcome: 'n/a' }) },
    onError: error => report(error, 'superagent ability'),
  })

  const registry = createSupervisorToolRegistry({
    workspaces, abilities, backend: options.backend, digests, actions, threads,
    ...(options.journal === undefined ? {} : { journal: options.journal }), ...(pushSimple === undefined ? {} : { push: pushSimple }),
    autopilot: { pending: pendingOf, answer: answerQuestion, answerPlan }, onError: report,
  })

  const readSupervisorStatus = (input: SupervisorStatusInput): StatusSnapshot => {
    const thread = threads.get(input.threadId)
    if (!thread) throw new Error('this thread no longer exists')
    const reader = threads.scopeReader(thread, input.requester)
    return readStatusSnapshot({
      workspaces, canRead: t => reader.canRead(t),
      watched: (ws, s) => {
        const t = watch.watcher(ws, s)
        return t === undefined ? undefined : { tool_calls: t.toolCalls, edits: t.edits, tests: { runs: t.tests.runs, passed: t.tests.passed, failed: t.tests.failed, last: t.tests.last }, last_activity_at: t.lastActivityAt, anomalies: t.anomalies().map(i => i.kind) }
      },
      attention: () => attention.list().map(i => ({ kind: i.kind, title: i.title, workspaceId: i.workspaceId, sessionId: i.sessionId, state: i.state })),
    })
  }

  const { localVoice } = options
  const runner = new SupervisorRunner({
    recall: abilities.recall,
    threads, registry, ...(options.slack === undefined ? {} : { slack: options.slack }), model: controlledModel,
    ...(localVoice ? { localVoice: (id, requester, text) => ({
      ...localVoice(id, text), isOwner: () => requester.hubOwner && isOwner(requester.id),
    }) } : {}),
    beforeTurn: async input => { control.assertActive(); if (input.trigger !== undefined) await control.reserve('wake', `wake-${randomUUID()}`); control.assertActive() },
    persona: options.persona ?? loadSupervisorPersona(), status: { read: readSupervisorStatus },
    notebookContext: (tid, req) => abilities.context(req.id, tid, workspaces.list().map(w => w.id), threads.scopeReader(threads.access(tid, req), req)),
    ...(options.quotas === undefined ? {} : { quotas: options.quotas }), ...(options.timeZone === undefined ? {} : { timeZone: options.timeZone }),
    scopeReader: (tid, req) => { const t = threads.get(tid); if (!t) throw new Error('this thread no longer exists'); return threads.scopeReader(t, req) },
    clock, onStopped: info => { void options.sendPush?.(info.requester, { title: 'Xerxes', body: 'Xerxes stopped and needs you.', url: '/xerxes' })?.catch(e => report(e, 'supervisor stop push')) },
    onError: report, availability,
  })

  const waker = new AutopilotWaker({
    settings: autopilot, workspaces, threads, enqueue: i => runner.enqueue(i), audience: readersOf, pending: pendingOf, ready: modelReady, clock, onError: report,
    checkInChanged: (ws, ownerId, commit) => {
      const facts = Object.values(workspaces.projection(ws)?.sessions ?? {}).sort((a, b) => a.id.localeCompare(b.id))
        .map(r => ({ id: r.id, status: r.status, goal: r.goal_summary, pending: r.pending_interaction_count, agents: r.agent_counts, model: r.model }))
      return abilities.wakes.changed({ owner: ownerId, thread: autopilotThreadId(ownerId), workspace: ws }, sha256Hex(JSON.stringify(facts)), commit)
    },
    reportedElsewhere: (ws, s) => abilities.taskReports.covers(ws, s),
    ...(options.sendPush === undefined ? {} : { push: options.sendPush }), ...options.autopilot,
  })

  const attention = new AttentionQueue({
    workspaces, clock, onGoalComplete: (ws, s) => { waker.goalCompleted(ws, s) }, onError: report,
    ...(options.sendPush === undefined ? {} : { notifier: { recipients: readerOf, push: (u, m) => options.sendPush!(u, m) } }),
    onChange: item => {
      if (item.state !== 'open') return
      try { waker.onAttention(item) } catch (e) { report(e, 'autopilot attention') }
      const audience = readerOf(item)
      if (audience.length === 0) return
      const { message } = threads.append({ threadId: 'shared', role: 'system', text: `Needs attention (${item.kind.replace('_', ' ')}): ${item.title}`, audience })
      threads.emit('shared', 'supervisor.thread_event', { message: messageToWire(message), attention: attentionToWire(item) }, audience)
    },
  })

  const watch = new WatchService({
    db, workspaces, isHubOwner: isOwner, audit: r => identity.audit(r), threads, enqueue: i => runner.enqueue(i),
    post: (ws, s, ownerId, text) => postShared(ws, s, ownerId, text), autopilot: ws => autopilot.active(ws), ready: modelReady, clock, onError: report,
    ...(options.events === undefined ? {} : { events: options.events }), ...(options.broadcastWatch === undefined ? {} : { broadcast: options.broadcastWatch }),
    ...(options.sendPush === undefined ? {} : { push: options.sendPush }), ...options.watch,
  })

  /** Tells the chat that started a task how it went. A linked job already has its own review of the same ending. */
  const reportTask = (event: WatchEvent, jobReviewed: boolean): void => {
    const { taskReports, wakes } = abilities, { workspace_id: ws, session_id: taskId } = event
    if (taskId === undefined) return
    const news = taskReports.follow(event)
    if (jobReviewed || news === 'stopped') { taskReports.settle(ws, taskId); return }
    if (news === undefined) return
    if (news !== 'waiting') { taskReports.settle(ws, taskId, scope => { wakes.schedule(scope, { after: 0, reason: taskReportReason(taskId, news) }) }); return }
    // Autopilot handles the question itself, and a reviewed question gets its own message.
    if (autopilot.active(ws) !== undefined || event.payload.superagent_review !== undefined) return
    const scope = taskReports.pending(ws, taskId)
    if (scope === undefined) return
    const title = workspaces.projection(ws)?.sessions[taskId]?.title ?? 'A task'
    tellOwner(scope.thread, scope.owner, `“${flatClip(redactCredentials(title), 80)}” is waiting for your ${event.type === 'question_request' ? 'answer' : 'approval'}. Open the task to respond.`)
  }

  const taskHealth = new DelegatedTaskHealth({
    clock, owed: (ws, s) => abilities.taskReports.pending(ws, s) !== undefined, streams: ws => options.streamsTaskEvents?.(ws) ?? true,
    working: (ws, s) => { const row = workspaces.projection(ws)?.sessions[s]; return row !== undefined && !row.stale && row.status === 'working' },
    alert: (ws, s, details) => {
      const state = control.status(), scope = abilities.taskReports.pending(ws, s)
      if (state.paused || state.killed || scope === undefined) return false
      // Watch already looks for the same trouble in this task.
      if (watch.watcher(ws, s) !== undefined && !watch.suppressed(ws, s)) return true
      abilities.wakes.schedule(scope, { after: 0, reason: taskTroubleReason(s, details) })
      return true
    },
    onError: e => report(e, 'superagent task health'),
  })

  const subscriptionEvents = new SubscriptionEvents()
  const offEvents = options.events?.onEvents?.(events => {
    for (const event of events) {
      const sig = subscriptionEvents.observe(event)
      if (sig !== undefined) void abilities.wakes.observe(sig).catch(e => report(e, 'superagent event subscription'))
      let jobReviewed = false
      try {
        const kind = abilities.jobs.follow(event)
        // While Superagent is paused the review is only queued. Its wake waits for Resume.
        if (kind !== undefined && event.session_id !== undefined) {
          jobReviewed = abilities.jobs.observe({ workspace: event.workspace_id, taskId: event.session_id, kind },
            review => { abilities.wakes.schedule(review.job, { after: 0, reason: review.reason }) },
            job => {
              tellOwner(job.thread, job.owner, `Superagent reviewed the job “${flatClip(redactCredentials(job.objective), 120)}” several times without settling it, so it stopped. Tell it how to continue, or look at the job yourself.`)
            }).length > 0
        }
      } catch (e) { report(e, 'superagent job review') }
      try { reportTask(event, jobReviewed) } catch (e) { report(e, 'superagent task report') }
      try { taskHealth.observe(event) } catch (e) { report(e, 'superagent task health') }
    }
    attention.observeEvents(events)
    try { waker.onEvents(events) } catch (e) { report(e, 'autopilot events') }
    try { watch.onEvents(events) } catch (e) { report(e, 'watch events') }
  })
  const sweeper = setInterval(() => {
    void actions.sweep().catch(e => report(e, 'supervisor sweep'))
    try { autopilot.sweep() } catch (e) { report(e, 'autopilot sweep') }
    try { watch.sweep() } catch (e) { report(e, 'watch sweep') }
    try { watch.tick() } catch (e) { report(e, 'watch tick') }
    try { taskHealth.tick() } catch (e) { report(e, 'superagent task health') }
  }, 30_000)
  sweeper.unref?.()
  attention.start(); waker.start()

  const submit: HubSupervisor['submit'] = (principal, input) => {
    control.assertActive()
    const thread = threads.access(input.threadId, principal)
    // Attachment previews are keyed before append. Never alias them to a
    // previous message (or silently skip enqueue and leak the new media).
    if (input.media && db.query('SELECT 1 FROM hub_supervisor_messages WHERE id = ?').get(input.clientMessageId)) {
      throw new HubProtocolError('invalid_request', 'Attachment message ID already used')
    }
    const { message, duplicate } = threads.append({
      threadId: thread.id, role: 'user', text: input.text, source: input.source, clientMessageId: input.clientMessageId,
      author: { id: principal.id, name: principal.displayName, ...(principal.deviceId === '' ? {} : { deviceId: principal.deviceId }) },
    })
    if (duplicate && input.media) throw new HubProtocolError('invalid_request', 'Attachment message ID already used')
    if (!duplicate) {
      threads.emit(thread.id, 'supervisor.thread_event', { message: messageToWire(message) })
      abilities.recall.capture(threads, thread, principal, message)
      runner.enqueue({ threadId: thread.id, requester: principal, causalMessageId: message.id, clientMessageId: input.clientMessageId,
        ...(input.media ? { media: input.media } : {}),
        ...(input.media && input.screenVoice && input.source === 'voice' ? { screenVoice: true as const } : {}),
        ...(input.source === 'voice' ? { voiceText: input.text } : {}) }).catch(e => report(e, 'supervisor turn'))
    }
    return { message, duplicate }
  }

  const handlers = createSupervisorHandlers({
    threads, actions, modelId: () => options.model.id, usage: () => runner.usageSnapshot(), submit,
    cancel: tid => runner.cancelActive(tid), ...(options.configStatus === undefined ? {} : { configStatus: options.configStatus }),
  })

  const checkOwner = (ctx: Parameters<HubMethodHandler>[0], verb: string, allowed: readonly string[] | null, params: Readonly<Record<string, unknown>>): string => {
    if (ctx.context.principal.kind !== 'user' || !controlOwner(ctx.context.principal.id)) throw new HubProtocolError('forbidden', `Only the current Hub owner can ${verb}`)
    if (allowed !== null) {
      const extra = Object.keys(params).filter(k => !allowed.includes(k))
      if (extra.length > 0) {
        const msg = allowed.length === 0 ? 'accepts no parameters' : allowed.length <= 2 ? `accepts only ${allowed.join(' and ')}` : `does not accept: ${extra.join(', ')}`
        throw new HubProtocolError('invalid_request', msg)
      }
    }
    return ctx.context.principal.id
  }
  const ownerSync = (verb: string, allowed: readonly string[] | null, fn: (ownerId: string, params: Readonly<Record<string, unknown>>) => Record<string, unknown>): HubMethodHandler =>
    (ctx, params) => fn(checkOwner(ctx, verb, allowed, params), params)
  const ownerAsync = (verb: string, allowed: readonly string[] | null, fn: (ownerId: string, params: Readonly<Record<string, unknown>>) => Promise<Record<string, unknown>>): HubMethodHandler =>
    async (ctx, params) => await fn(checkOwner(ctx, verb, allowed, params), params)

  const controlHandlers: SupervisorHandlers = {
    'supervisor.control.get': ownerSync('inspect superagent controls', [], () => ({ control: control.status(), usage: control.usage() })),
    'supervisor.control.set': ownerAsync('configure superagent controls', null, async (ownerId, params) => {
      const state = await control.configure(ownerId, params)
      abilities.controlChanged()
      return { control: state, usage: control.usage() }
    }),
    'supervisor.jobs.list': ownerSync('list superagent jobs', ['limit'], (ownerId, params) => ({
      jobs: abilities.jobs.listForOwner(ownerId, optLimit(params)).map(j => {
        const blockedBy = abilities.jobs.blockedBy(ownerId, j)
        return {
          id: j.id, workspace_id: j.workspace, objective: j.objective, criteria: j.criteria, status: j.status, attempt: j.attempt, max_attempts: j.maxAttempts,
          strategy: j.strategy, task_id: j.taskId, verifier_task_id: j.verifierTaskId, updated_at: iso(j.updatedAt),
          evidence: j.evidence.map(e => ({ attempt: e.attempt, verdict: e.verdict, summary: e.summary, at: iso(e.at) })),
          ...(j.dependsOn.length === 0 ? {} : { depends_on: j.dependsOn }), ...(blockedBy.length === 0 ? {} : { blocked_by: blockedBy }),
          ...(j.runtime === null ? {} : { runtime: j.runtime }), ...(j.model === null ? {} : { model: j.model }),
          ...(j.artifacts.length === 0 ? {} : { artifacts: j.artifacts.map(a => ({ label: a.label, summary: a.summary, ...(a.path === undefined ? {} : { path: a.path }), at: iso(a.at) })) }),
        }
      }),
    })),
    'supervisor.memory.list': ownerSync('inspect operator memory', ['limit', 'query', 'kind', 'tag', 'workspace_hint'], (ownerId, params) => {
      const limit = optLimit(params), query = optStr(params.query, 'query', 200), tag = optStr(params.tag, 'tag', 40), wsHint = optStr(params.workspace_hint, 'workspace_hint', 200)
      const kind = params.kind === undefined ? undefined : (params.kind === 'preference' || params.kind === 'playbook' || params.kind === 'fact' || params.kind === 'incident') ? params.kind as OperatorMemoryKind : (() => { throw new HubProtocolError('invalid_request', 'Invalid memory kind') })()
      const entries = query !== undefined || kind !== undefined || tag !== undefined || wsHint !== undefined
        ? abilities.memory.search(ownerId, { ...(query === undefined ? {} : { text: query }), ...(kind === undefined ? {} : { kind }), ...(tag === undefined ? {} : { tag }), ...(wsHint === undefined ? {} : { workspace: wsHint }), limit })
        : abilities.memory.list(ownerId, limit)
      return { entries: entries.map(e => ({ key: e.key, kind: e.kind, text: e.text, tags: e.tags, ...(e.workspaceHint === null ? {} : { workspace_hint: e.workspaceHint }), source: e.source, created_at: iso(e.createdAt), updated_at: iso(e.updatedAt) })) }
    }),
    'supervisor.schedules.list': ownerSync('list superagent schedules', ['limit'], (ownerId, params) => ({
      schedules: abilities.schedules.listForOwner(ownerId, optLimit(params)).map(s => ({
        id: s.id, name: s.name, workspace: s.workspace, workspace_id: s.workspace, cron_expr: s.cronExpr, timezone: s.timezone, reason: s.reason, enabled: s.enabled,
        next_run_at: iso(s.nextRunAt), last_run_at: isoOrNull(s.lastRunAt), last_status: s.lastStatus, run_count: s.runCount, updated_at: iso(s.updatedAt),
        ...(s.lastError === null ? {} : { last_error: s.lastError }), ...(autoPaused(s) ? { auto_paused: true } : {}),
      })),
    })),
    'supervisor.dots.list': ownerSync('list superagent Dots', ['include_retired'], (ownerId, params) => ({
      dots: abilities.dots.list(ownerId, optType<boolean>(params.include_retired, 'boolean', 'include_retired') === true).map(d => dotToWire(d, abilities.dots.listMemory(ownerId, d.id).length)),
    })),
    'supervisor.watches.list': ownerSync('list world watchers', ['dot_id'], (ownerId, params) => ({ watches: abilities.watches.list(ownerId, optStr(params.dot_id, 'dot_id', 120, true)).map(watchToWire) })),
    'supervisor.inbox.list': ownerSync('read the superagent inbox', ['unread_only', 'limit'], (ownerId, params) => ({
      items: abilities.dots.listInbox(ownerId, { unreadOnly: optType<boolean>(params.unread_only, 'boolean', 'unread_only') === true, limit: optLimit(params) }).map(inboxToWire),
      unread_count: abilities.dots.unreadInboxCount(ownerId),
    })),
    'supervisor.inbox.mark_read': ownerSync('mark inbox items read', ['id'], (ownerId, params) => {
      abilities.dots.markInboxRead(ownerId, params.id === undefined || params.id === 'all' ? undefined : optStr(params.id, 'id', 120, true))
      return { ok: true, unread_count: abilities.dots.unreadInboxCount(ownerId) }
    }),
    'supervisor.envelopes.list': ownerSync('inspect capability envelopes', ['workspace_id', 'workspace'], (ownerId, params) => ({
      envelopes: abilities.envelopes.list(ownerId, optStr(params.workspace_id ?? params.workspace, 'workspace_id', 200, true)),
    })),
    'supervisor.envelopes.grant': ownerAsync('grant capability envelopes', ['workspace_id', 'workspace', 'job_id', 'isolated_worktree', 'allowed_paths', 'allowed_commands', 'allow_network', 'allow_push', 'expires_at', 'ttl_ms'], async (ownerId, params) => {
      const workspace = params.workspace_id ?? params.workspace
      if (typeof workspace !== 'string' || workspace.trim() === '') throw new HubProtocolError('invalid_request', 'workspace_id is required')
      if (params.allow_network !== undefined && params.allow_network !== false) throw new HubProtocolError('invalid_request', 'allow_network must remain false')
      if (params.allow_push !== undefined && params.allow_push !== false) throw new HubProtocolError('invalid_request', 'allow_push must remain false')
      const jobId = optType<string>(params.job_id, 'string', 'job_id'), isolated = optType<boolean>(params.isolated_worktree, 'boolean', 'isolated_worktree')
      const allowedPaths = optStrArray(params.allowed_paths, 'allowed_paths'), allowedCommands = optStrArray(params.allowed_commands, 'allowed_commands')
      const expiresAt = optType<number>(params.expires_at, 'number', 'expires_at'), ttlMs = optType<number>(params.ttl_ms, 'number', 'ttl_ms')
      const grantInput: GrantCapabilityEnvelopeInput = {
        workspace: workspace.trim(), ...(jobId === undefined ? {} : { job_id: jobId }), ...(isolated === undefined ? {} : { isolated_worktree: isolated }),
        ...(allowedPaths === undefined ? {} : { allowed_paths: allowedPaths }), ...(allowedCommands === undefined ? {} : { allowed_commands: allowedCommands }),
        ...(params.allow_network === false ? { allow_network: false } : {}), ...(params.allow_push === false ? { allow_push: false } : {}),
        ...(expiresAt === undefined ? {} : { expires_at: expiresAt }), ...(ttlMs === undefined ? {} : { ttl_ms: ttlMs }),
      }
      let envelope
      try { envelope = abilities.envelopes.grant(ownerId, grantInput) } catch (e) { throw new HubProtocolError('invalid_request', e instanceof Error ? e.message : 'Invalid capability envelope') }
      await identity.audit({ actor: supervisorActor(ownerId), action: 'superagent.envelope.grant', workspaceId: envelope.workspace, requestHash: supervisorRequestHash('supervisor.envelopes.grant', envelope.workspace, undefined, params), decision: 'allowed', outcome: 'accepted' })
      return { envelope }
    }),
    'supervisor.envelopes.revoke': ownerAsync('revoke capability envelopes', ['id'], async (ownerId, params) => {
      const id = optStr(params.id, 'id', 200, true)
      if (id === undefined) throw new HubProtocolError('invalid_request', 'id must be a non-empty string up to 200 characters')
      const revoked = abilities.envelopes.revoke(ownerId, id)
      await identity.audit({ actor: supervisorActor(ownerId), action: 'superagent.envelope.revoke', workspaceId: 'hub', requestHash: supervisorRequestHash('supervisor.envelopes.revoke', 'hub', undefined, params), decision: 'allowed', outcome: revoked ? 'accepted' : 'n/a' })
      return { revoked }
    }),
  }

  const principalOf = (actor: HubActor): UserPrincipal | undefined =>
    actor.principal_kind !== 'user' ? undefined
      : threads.principalOrStored(actor.principal_id) ?? { kind: 'user', id: actor.principal_id, displayName: actor.display_name, deviceId: actor.device_id ?? '', hubOwner: false }

  const voice: SupervisorVoiceBridge = {
    async authorize(tid, actor) { const p = principalOf(actor); if (!p) return false; try { threads.access(tid, p); return true } catch { return false } },
    async submit(tid, text, actor, key) {
      const p = principalOf(actor)
      if (!p || text.trim() === '' || [...text].length > 4000) return { accepted: false, duplicate: false }
      try { const { message, duplicate } = submit(p, { threadId: tid, text: text.trim(), source: 'voice', clientMessageId: key }); return { accepted: true, duplicate, messageId: message.id } } catch { return { accepted: false, duplicate: false } }
    },
    async status(tid): Promise<SupervisorThreadStatus> {
      return { busy: threads.isWorking(tid) || runner.busy(tid), summary: `${actions.pendingCount(tid)} action(s) waiting for confirmation; ${attention.list().length} item(s) need attention.` }
    },
    async cancel(tid, actor) { const p = principalOf(actor); if (!p) return { cancelled: false }; try { threads.access(tid, p) } catch { return { cancelled: false } }; return { cancelled: runner.cancelActive(tid) } },
    onReply: (tid, listener) => threads.onReply(tid, listener),
  }

  let closed = false
  return {
    handlers: { ...handlers, ...autopilot.handlers, ...watch.handlers, ...controlHandlers },
    submit, voice, threads, actions, attention, digests, runner, autopilot, waker, watch, abilities, availability, runDotTurn,
    attachSink: sink => threads.setSink(sink),
    close() {
      if (closed) return
      closed = true
      actions.dispose(); control.dispose(); clearInterval(sweeper); abilities.dispose()
      waker.stop(); watch.stop(); runner.shutdown(); attention.stop(); offEvents?.(); threads.close(); db.close()
    },
  }
}
