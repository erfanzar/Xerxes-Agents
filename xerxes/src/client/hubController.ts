// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { HubCommandAction, HubCommandResult, HubMethod } from '../hub/protocol.js'
import { AUTOPILOT_THREAD_PREFIX, autopilotThreadId } from './autopilot.js'
import { newCommandId } from './bridge.js'
import { HubRequestError, type HubConnection, type SubscriptionHandle, type Timers } from './hubConnection.js'
import {
  parseAgentDetail, parseAgentList, parseAutopilotRow, parseAutopilotView, parseConfirmation, parseHistoryPage, parseMachines, parsePresence, parseSummaries, parseSupervisorConfig, parseSupervisorMessage, parseSupervisorStep,
  parseSupervisorOptions, parseTaskOptions, parseWatchRow, parseWatchView, parseWorkingSince, parseWorkspaceDiff, parseWorkspaces, snapshotSessions, type SupervisorConfirmation,
} from './hubParsers.js'
import { IDLE_AGENT_DETAIL, canMutate, isHubOwner, requestSignature, watchKey, type DecisionKind, type DecisionState, type HubStore } from './hubStore.js'
import { taskKey, type DeviceView, type WorkspaceView } from './hubTypes.js'
import { createNeedsClient, type NeedsClient } from './needs.js'
import type { PreparedImage } from './preparedImage.js'
import { EMPTY_TAIL, foldSessionEvent, type PendingInteraction } from './sessionFold.js'
import { createSuperagentControlClient, type SuperagentControlClient } from './superagentControl.js'
import { usageExtrasFromResult, usageFromResult } from './usageMerge.js'
import { arr, compactObj, mapFiltered, rec, str } from './wireSchema.js'

/** Wires one HubConnection to one HubStore (inbox, selected task, commands, supervisor, autopilot, watch). Browser-safe. */

export type PresenceState = 'viewing' | 'typing' | 'idle'
type ActionOutcome = { readonly ok: boolean; readonly message?: string }

export interface HubController {
  readonly imagesSupported: boolean
  readonly superagentControl: SuperagentControlClient
  /** What needs the Hub owner. Loads nothing for anyone else. */
  readonly needs: NeedsClient
  start(): void
  dispose(): void
  refreshInbox(): Promise<void>
  openSession(workspaceId: string, sessionId: string): void
  closeSession(): void
  loadOlder(): Promise<void>
  loadAgents(): Promise<void>
  inspectAgent(agentId: string): Promise<void>
  closeAgent(): void
  resync(): Promise<void>
  reconnectNow(): void
  submit(text: string, images: readonly PreparedImage[]): Promise<boolean>
  steer(text: string, images: readonly PreparedImage[]): Promise<boolean>
  stopTurn(): Promise<boolean>
  /** Read what a task is waiting for without opening it. */
  loadRequests(workspaceId: string, sessionId: string): Promise<void>
  decideFor(workspaceId: string, sessionId: string, interactionId: string, decision: DecisionKind): Promise<void>
  answerFor(workspaceId: string, sessionId: string, interactionId: string, answers: Readonly<Record<string, string>>): Promise<void>
  /** Send a note to the task, then decline its waiting plan so it keeps planning. */
  revisePlanFor(workspaceId: string, sessionId: string, interactionId: string, note: string): Promise<void>
  setModel(profile: string | undefined, model: string): Promise<void>
  setEffort?(effort: string): Promise<void>
  setMode?(mode: string): Promise<void>
  setGoal(objective: string): Promise<void>
  loadTaskOptions?(): Promise<void>
  loadWorkspaceDiff?(path?: string): Promise<void>
  steerAgent?(agentId: string, message: string): Promise<ActionOutcome>
  interruptAgent?(agentId: string): Promise<ActionOutcome>
  renameTask?(title: string): Promise<ActionOutcome>
  deleteTask?(): Promise<ActionOutcome>
  loadUsage(): Promise<void>
  setPresence(state: PresenceState): void
  supervisorOpen(): Promise<void>
  supervisorSend(text: string, source?: 'text' | 'voice', messageId?: string): Promise<boolean>
  supervisorRespond(confirmationId: string, decision: 'confirm' | 'cancel'): Promise<void>
  supervisorCancel(): Promise<boolean>
  machinesList(): Promise<void>
  supervisorConfigGet(): Promise<void>
  supervisorConfigOptions(input: SupervisorOptionsInput): Promise<void>
  supervisorConfigSet(input: SupervisorConfigInput): Promise<boolean>
  loadAutopilot(): Promise<void>
  setAutopilot(input: AutopilotInput): Promise<boolean>
  autopilotThreadOpen(): Promise<void>
  autopilotThreadRespond(confirmationId: string, decision: 'confirm' | 'cancel'): Promise<void>
  createTask?(workspaceId: string, prompt?: string): Promise<{ readonly ok: true; readonly workspaceId: string; readonly sessionId: string } | { readonly ok: false; readonly message: string }>
  reconnectAcp?(): Promise<ActionOutcome>
  loadDevices?(includeRevoked?: boolean): Promise<void>
  revokeDevice?(deviceId: string): Promise<boolean>
  loadWatches(): Promise<void>
  setWatch(input: WatchInput): Promise<boolean>
}

export interface WatchInput { readonly workspaceId: string; readonly taskId: string; readonly enabled: boolean; readonly reviewIntervalMinutes?: number | null; readonly expiresAt?: string | null }
export interface AutopilotInput { readonly workspaceId: string; readonly enabled: boolean; readonly instruction?: string; readonly expiresAt?: string | null; readonly mode?: 'auto' | 'observe' }
export interface SupervisorOptionsInput { readonly machineId: string; readonly profile?: string; readonly model?: string }
export interface SupervisorConfigInput { readonly machineId: string; readonly profile: string; readonly model: string; readonly effort: string | null }
export interface HubControllerOptions { readonly connection: HubConnection; readonly store: HubStore; readonly now?: () => number; readonly imagesSupported?: boolean; readonly timers?: Timers }

export const WATCH_REVIEW_MIN_MINUTES = 5
export const WATCH_REVIEW_MAX_MINUTES = 120
export const WATCH_RELIST_MS = 2_000
export const AUTOPILOT_INSTRUCTION_LIMIT = 2000
export const HISTORY_PAGE_SIZE = 30
export const HISTORY_REFRESH_MS = 4_000
export const AGENTS_REFRESH_MS = 2_000
export const AGENT_DETAIL_REFRESH_MS = 5_000
export const AGENT_STEPS_LIMIT = 100
export const SUBSCRIBE_RETRY_BASE_MS = 1_000
export const SUBSCRIBE_RETRY_MAX_MS = 30_000
export const TYPING_IDLE_MS = 8_000
export const RESYNC_PROBE_MS = 3_000
export const AGENTS_UNSUPPORTED = "This Hub cannot list a task's agents yet. Update the Hub to see them."
export const UNCONFIGURED_PROMPT = "Choose Xerxes's model first. Open the Model settings and save a choice."
export const IMAGES_UNSUPPORTED = 'This Hub does not accept image attachments yet. Remove the images to send your message.'

const RETRIABLE_SUBSCRIBE: ReadonlySet<string> = new Set(['timeout', 'unavailable', 'rate_limited', 'internal'])
const TRANSIENT_CARD: ReadonlySet<string> = new Set(['offline', 'unavailable', 'busy', 'rate_limited'])
const AUTOPILOT_HIDDEN_CODES: ReadonlySet<string> = new Set(['not_found', 'forbidden', 'unsupported', 'invalid_request'])
const PENDING_META_TYPES: ReadonlySet<string> = new Set([
  'approval_request', 'permission_request', 'question_request', 'approval_response', 'permission_response', 'permission_resolved', 'question_response', 'question_resolved', 'interaction_resolved', 'turn_end',
])
const DECISION_RESPONSE: Readonly<Record<DecisionKind, string>> = { once: 'approve', deny: 'reject', session: 'approve_for_session' }
const UNKNOWN_OUTCOME = 'Could not confirm whether this was applied. Check the task before trying again.'
export const REQUESTS_UNSUPPORTED = 'This Hub cannot show the request here. Open the task to decide.'

/** The requests a `hub.history` answer says are still waiting. */
function pendingFromHistory(frames: readonly unknown[]): readonly PendingInteraction[] {
  let folded = EMPTY_TAIL
  frames.forEach((raw, index) => {
    const frame = rec(raw), type = str(frame.type)
    if (type) folded = foldSessionEvent(folded, { id: `pending:${index}`, type, payload: rec(frame.payload) })
  })
  return folded.pending.slice(-50)
}

const failureMessage = (error: unknown): string => (error instanceof Error ? error.message : 'Something went wrong.')
const isUnknownMethodMsg = (e: HubRequestError): boolean => e.code === 'invalid_request' && /unknown hub method/.test(e.message)
const isCockpitUnsupported = (e: unknown): boolean => e instanceof HubRequestError && (e.code === 'unsupported' || e.code === 'unknown_method' || isUnknownMethodMsg(e))
const isLegacyUnsupported = (e: unknown): boolean => e instanceof HubRequestError && (e.code === 'unsupported' || e.code === 'invalid_request')
const isLostSocket = (e: HubRequestError): boolean => e.code === 'disconnected' || e.code === 'offline'
const parseMessages = (value: unknown) => mapFiltered(value, parseSupervisorMessage)
const parseCards = (value: unknown) => mapFiltered(value, parseConfirmation)
const CARD_DETAIL_RETRY_MS = 3_000, CARD_DETAIL_RETRY_MAX_MS = 30_000
const imageArgs = (images: readonly PreparedImage[]): readonly Record<string, unknown>[] =>
  images.map(({ media_type, data, width, height }) => ({ media_type, data, width, height }))

export function createHubController(options: HubControllerOptions): HubController {
  const { connection, store } = options
  const now = options.now ?? Date.now
  const iso = (): string => new Date(now()).toISOString()
  const imagesSupported = options.imagesSupported === true
  const disposers: (() => void)[] = []
  const timers = options.timers ?? {
    setTimeout: (cb: () => void, ms: number) => globalThis.setTimeout(cb, ms),
    clearTimeout: (h: unknown) => globalThis.clearTimeout(h as ReturnType<typeof setTimeout>),
  }

  let inboxSub: SubscriptionHandle | undefined, inboxKey = ''
  let sessionSub: SubscriptionHandle | undefined, interactionReplay: SubscriptionHandle | undefined
  let openToken = 0, startingSelected = false, historyRefresh: Promise<void> | undefined, refreshAgain = false, historyTimer: unknown
  let supervisorThread: string | undefined, optionsToken = 0
  let inboxRetryTimer: unknown, inboxRetries = 0, sessionRetryTimer: unknown, sessionRetries = 0
  let agentsTimer: unknown, agentsLastAt = Number.NEGATIVE_INFINITY, agentsInFlight: Promise<void> | undefined
  let detailToken = 0, detailTimer: unknown, detailLastAt = Number.NEGATIVE_INFINITY
  let presenceState: PresenceState = 'idle', typingTimer: unknown
  let relistTimer: ReturnType<typeof setTimeout> | undefined, lastRelistAt = Number.NEGATIVE_INFINITY
  let cardDetailTimer: unknown, cardDetailTries = 0
  let wasLive = false, historyServesPending = false
  const pendingMessageIds = new Map<string, string>()
  const uncheckedCards = new Map<string, 'shared' | 'autopilot'>()
  const sentPlanNotes = new Map<string, string>()

  const retryDelay = (attempt: number): number => Math.min(SUBSCRIBE_RETRY_MAX_MS, SUBSCRIBE_RETRY_BASE_MS * 2 ** Math.max(0, attempt - 1))
  const clearTimer = (handle: unknown): undefined => { if (handle !== undefined) timers.clearTimeout(handle); return undefined }
  const live = (): boolean => connection.status().state === 'live'
  const selected = () => store.getSnapshot().selected
  const currentToken = (token: number): boolean => token === openToken && selected() !== undefined
  const call = (method: string, params: Readonly<Record<string, unknown>> = {}): Promise<Readonly<Record<string, unknown>>> =>
    connection.request(method as HubMethod, params)
  const superagentControl = createSuperagentControlClient({
    allowed: () => live() && isHubOwner(store.getSnapshot()),
    request: (method, params) => connection.request(method, params),
  })
  const needs = createNeedsClient({
    allowed: () => live() && isHubOwner(store.getSnapshot()),
    request: change => change === undefined ? connection.request('supervisor.needs.list', {}) : connection.request('supervisor.needs.update', { ...change }),
    isUnsupported: isCockpitUnsupported,
  })

  // ── inbox ──────────────────────────────────────────────────────────

  async function loadSummaries(list: readonly WorkspaceView[]): Promise<void> {
    if (list.length === 0) return
    const snapshot = await connection.request('hub.snapshot', { workspace_ids: list.map(w => w.id), limit: 100 })
    for (const w of list) {
      store.dispatch({ type: 'summaries', workspaceId: w.id, tasks: parseSummaries(w.id, snapshotSessions(snapshot, w.id), iso(), store.getSnapshot().tasks) })
    }
  }

  async function refreshInbox(): Promise<void> {
    try {
      const list = parseWorkspaces(await connection.request('hub.workspaces.list'))
      store.dispatch({ type: 'workspaces', list })
      const ids = list.map(w => w.id)
      const key = [...ids].sort().join('\u001f')
      const needSubscription = ids.length > 0 && (key !== inboxKey || inboxSub === undefined)
      const mark = needSubscription ? await connection.watermark({ workspaceIds: ids }) : undefined
      await loadSummaries(list)
      store.dispatch({ type: 'inboxLoaded' })
      if (needSubscription) subscribeInbox(list, key, mark)
    } catch (error) {
      store.dispatch({ type: 'inboxError', message: failureMessage(error) })
    }
  }

  function subscribeInbox(list: readonly WorkspaceView[], key: string, mark: string | undefined): void {
    inboxSub?.dispose()
    inboxKey = key
    const ids = list.map(w => w.id)
    inboxSub = connection.subscribe({ workspaceIds: ids }, {
      apply: event => {
        if (event.type === 'hub.workspace_status') {
          const found = parseWorkspaces({ workspaces: [{ id: event.workspace_id, ...event.payload }] })[0]
          if (found) store.dispatch({ type: 'workspaceHealth', workspaceId: found.id, health: found.health })
          return
        }
        inboxRetries = 0
        store.dispatch({ type: 'events', events: [event], tail: false })
      },
      reset: async () => {
        const fresh = parseWorkspaces(await connection.request('hub.workspaces.list'))
        store.dispatch({ type: 'workspaces', list: fresh })
        const cursor = await connection.watermark({ workspaceIds: ids })
        await loadSummaries(fresh)
        return { cursor }
      },
      error: error => {
        if (isLostSocket(error)) return
        store.dispatch({ type: 'inboxError', message: `Live updates paused: ${error.message}` })
        inboxRetryTimer = clearTimer(inboxRetryTimer)
        inboxSub?.dispose()
        inboxSub = undefined
        if (!RETRIABLE_SUBSCRIBE.has(error.code)) return
        inboxRetries += 1
        inboxRetryTimer = timers.setTimeout(() => { inboxRetryTimer = undefined; if (live() && inboxSub === undefined) void refreshInbox() }, retryDelay(inboxRetries))
      },
    }, mark === undefined ? undefined : { cursor: mark })
  }

  // ── selected task ──────────────────────────────────────────────────

  const cancelHistoryRefresh = (): void => { historyTimer = clearTimer(historyTimer) }

  async function readLatest(token: number): Promise<void> {
    const current = selected()
    if (!current || !currentToken(token)) return
    const throughIds = current.tail.blocks.map(b => b.id)
    const pendingThrough = current.tail.pending.map(i => i.id)
    const result = await connection.request('hub.history', { workspace_id: current.workspaceId, session_id: current.sessionId, limit: HISTORY_PAGE_SIZE })
    const page = parseHistoryPage(result)
    if (!currentToken(token)) return
    store.dispatch({ type: 'historyLoaded', workspaceId: current.workspaceId, sessionId: current.sessionId, page, throughIds })
    if (Array.isArray(result.pending_interactions)) {
      historyServesPending = result.pending_complete !== false
      store.dispatch({ type: 'pendingRestored', workspaceId: current.workspaceId, sessionId: current.sessionId, pending: pendingFromHistory(result.pending_interactions), complete: historyServesPending, throughIds: pendingThrough })
    }
  }

  function refreshLatest(): Promise<void> {
    cancelHistoryRefresh()
    if (historyRefresh) { refreshAgain = true; return historyRefresh }
    const token = openToken, current = selected()
    if (!current) return Promise.resolve()
    const pending = readLatest(token).catch(error => {
      if (currentToken(token)) store.dispatch({ type: 'sessionError', workspaceId: current.workspaceId, sessionId: current.sessionId, message: failureMessage(error) })
    }).finally(() => {
      if (!currentToken(token)) return
      historyRefresh = undefined
      if (refreshAgain) { refreshAgain = false; void refreshLatest() }
      else if (selected()?.tail.status === 'working' && live()) scheduleHistoryRefresh()
    })
    historyRefresh = pending
    return pending
  }

  function scheduleHistoryRefresh(): void {
    if (historyTimer !== undefined) return
    historyTimer = timers.setTimeout(() => { historyTimer = undefined; void refreshLatest() }, HISTORY_REFRESH_MS)
  }

  function restorePending(workspaceId: string, sessionId: string, token: number): void {
    interactionReplay?.dispose()
    interactionReplay = undefined
    if (!store.getSnapshot().tasks[taskKey(workspaceId, sessionId)]?.pendingCount || historyServesPending) return
    let recovered = EMPTY_TAIL
    const finish = (): void => { interactionReplay?.dispose(); interactionReplay = undefined }
    interactionReplay = connection.subscribe({ workspaceIds: [workspaceId], sessionIds: [sessionId] }, {
      apply: event => {
        if (currentToken(token) && PENDING_META_TYPES.has(event.type)) {
          recovered = foldSessionEvent(recovered, { id: event.event_id, type: event.type, payload: event.payload, ...compactObj({ actor: event.actor }) })
        }
      },
      caughtUp: () => { if (!currentToken(token)) return; store.dispatch({ type: 'pendingRestored', workspaceId, sessionId, pending: recovered.pending.slice(-50) }); finish() },
      reset: () => { if (currentToken(token)) finish(); return undefined },
      error: error => {
        if (!currentToken(token) || isLostSocket(error)) return
        finish()
        store.dispatch({ type: 'pendingRestored', workspaceId, sessionId, pending: [] })
        store.dispatch({ type: 'sessionError', workspaceId, sessionId, message: error.message })
      },
    })
  }

  function onSessionSubscribeFailed(workspaceId: string, sessionId: string, token: number, error: HubRequestError): void {
    if (!currentToken(token) || isLostSocket(error)) return
    store.dispatch({ type: 'sessionError', workspaceId, sessionId, message: `Live updates paused: ${error.message}` })
    sessionSub?.dispose(); sessionSub = undefined
    sessionRetryTimer = clearTimer(sessionRetryTimer)
    if (!RETRIABLE_SUBSCRIBE.has(error.code)) return
    sessionRetries += 1
    sessionRetryTimer = timers.setTimeout(() => {
      sessionRetryTimer = undefined
      if (currentToken(token) && live() && sessionSub === undefined && !startingSelected) void startSelected(workspaceId, sessionId)
    }, retryDelay(sessionRetries))
  }

  async function startSelected(workspaceId: string, sessionId: string): Promise<void> {
    interactionReplay?.dispose(); interactionReplay = undefined
    sessionSub?.dispose(); sessionSub = undefined
    startingSelected = true
    const token = ++openToken
    cancelHistoryRefresh(); historyRefresh = undefined; refreshAgain = false
    const scope = { workspaceIds: [workspaceId], sessionIds: [sessionId] }
    try {
      const [_, cursor] = await Promise.all([readLatest(token), connection.watermark(scope)])
      if (!currentToken(token)) return
      sessionSub = connection.subscribe(scope, {
        apply: event => {
          if (!currentToken(token)) return
          sessionRetries = 0
          store.dispatch({ type: 'events', events: [event] })
          if (event.type === 'turn_begin' || event.type === 'turn_end') { interactionReplay?.dispose(); interactionReplay = undefined }
          if (event.type === 'turn_end') void refreshLatest()
          else if (event.type === 'tool_call' || event.type === 'tool_result' || event.type === 'turn_begin') scheduleHistoryRefresh()
          if (event.type === 'subagent_event') scheduleAgentsRefresh()
        },
        reset: async () => {
          if (!currentToken(token)) return undefined
          cancelHistoryRefresh()
          await historyRefresh
          try {
            const nextCursor = await connection.watermark(scope)
            if (!currentToken(token)) return { cursor: nextCursor }
            store.dispatch({ type: 'sessionReset', workspaceId, sessionId })
            try {
              await readLatest(token)
              if (currentToken(token)) restorePending(workspaceId, sessionId, token)
            } catch (error) {
              if (currentToken(token)) store.dispatch({ type: 'sessionError', workspaceId, sessionId, message: failureMessage(error) })
            }
            return { cursor: nextCursor }
          } catch (error) {
            if (currentToken(token)) {
              sessionSub?.dispose(); sessionSub = undefined
              store.dispatch({ type: 'sessionError', workspaceId, sessionId, message: failureMessage(error) })
            }
            return undefined
          }
        },
        error: error => onSessionSubscribeFailed(workspaceId, sessionId, token, error),
      }, { cursor })
      void refreshLatest()
      restorePending(workspaceId, sessionId, token)
      if (presenceState !== 'typing') presenceState = 'viewing'
      sendPresence(workspaceId, sessionId, presenceState)
      void loadAgents()
      void loadTaskOptions()
    } catch (error) {
      if (currentToken(token)) store.dispatch({ type: 'sessionError', workspaceId, sessionId, message: failureMessage(error) })
    } finally {
      if (currentToken(token)) startingSelected = false
    }
  }

  function stopSelected(): void {
    openToken += 1
    cancelHistoryRefresh(); historyRefresh = undefined; refreshAgain = false; startingSelected = false
    interactionReplay?.dispose(); interactionReplay = undefined
    sessionSub?.dispose(); sessionSub = undefined
    sessionRetryTimer = clearTimer(sessionRetryTimer); sessionRetries = 0
    agentsTimer = clearTimer(agentsTimer); agentsInFlight = undefined; agentsLastAt = Number.NEGATIVE_INFINITY
    detailTimer = clearTimer(detailTimer); detailLastAt = Number.NEGATIVE_INFINITY; detailToken += 1
  }

  function leavePresence(): void {
    typingTimer = clearTimer(typingTimer)
    const current = selected()
    if (current && presenceState !== 'idle') sendPresence(current.workspaceId, current.sessionId, 'idle')
    presenceState = 'idle'
  }

  function openSession(workspaceId: string, sessionId: string): void {
    const current = selected()
    if (current?.workspaceId === workspaceId && current.sessionId === sessionId && current.phase !== 'error' && current.error === undefined) return
    if (current && (current.workspaceId !== workspaceId || current.sessionId !== sessionId)) leavePresence()
    stopSelected()
    store.dispatch({ type: 'deselect' })
    store.dispatch({ type: 'select', workspaceId, sessionId })
    if (live()) void startSelected(workspaceId, sessionId)
  }

  function closeSession(): void {
    leavePresence(); stopSelected(); store.dispatch({ type: 'deselect' })
  }

  // ── agents & older history ─────────────────────────────────────────

  const agentsFailure = (error: unknown): string =>
    error instanceof HubRequestError && (error.code === 'unsupported' || isUnknownMethodMsg(error)) ? AGENTS_UNSUPPORTED : failureMessage(error)

  function loadAgents(): Promise<void> {
    if (agentsInFlight) return agentsInFlight
    const current = selected()
    if (!current || !live()) return Promise.resolve()
    const { workspaceId, sessionId } = current, token = openToken, rows = current.agents.rows
    agentsLastAt = now()
    store.dispatch({ type: 'agents', workspaceId, sessionId, state: { phase: 'loading', rows } })
    const run = (async () => {
      try {
        const listed = parseAgentList(await call('agents.list', { workspace_id: workspaceId, session_id: sessionId }))
        if (token !== openToken) return
        store.dispatch({ type: 'agents', workspaceId, sessionId, state: listed === undefined ? { phase: 'error', rows, error: 'The Hub sent an agent list this app cannot read.' } : { phase: 'ready', rows: listed } })
      } catch (error) {
        if (token !== openToken) return
        store.dispatch({ type: 'agents', workspaceId, sessionId, state: { phase: 'error', rows: selected()?.agents.rows ?? rows, error: agentsFailure(error) } })
      } finally {
        if (token === openToken) agentsInFlight = undefined
      }
    })()
    agentsInFlight = run
    return run
  }

  function scheduleAgentsRefresh(): void {
    if (agentsTimer !== undefined) return
    const run = (): void => { agentsTimer = undefined; void loadAgents(); scheduleDetailRefresh() }
    const wait = Math.max(0, agentsLastAt + AGENTS_REFRESH_MS - now())
    if (wait === 0 && agentsInFlight === undefined) run()
    else agentsTimer = timers.setTimeout(run, Math.max(wait, agentsInFlight === undefined ? 0 : AGENTS_REFRESH_MS))
  }

  const openAgentId = (): string | undefined => {
    const detail = selected()?.agentDetail
    return detail?.agentId !== undefined && detail.phase !== 'idle' ? detail.agentId : undefined
  }

  function scheduleDetailRefresh(): void {
    if (detailTimer !== undefined || openAgentId() === undefined) return
    const wait = Math.max(0, detailLastAt + AGENT_DETAIL_REFRESH_MS - now())
    const run = (): void => { detailTimer = undefined; const id = openAgentId(); if (id !== undefined) void inspectAgent(id) }
    if (wait === 0) run()
    else detailTimer = timers.setTimeout(run, wait)
  }

  async function inspectAgent(agentId: string): Promise<void> {
    const current = selected()
    if (!current) return
    const { workspaceId, sessionId } = current, token = (detailToken += 1), open = openToken
    detailLastAt = now()
    const previous = current.agentDetail.agentId === agentId ? current.agentDetail : undefined
    const known = previous?.agent ?? current.agents.rows.find(r => r.id === agentId)
    const base = { agentId, steps: previous?.steps ?? [], ...compactObj({ agent: known }) }
    store.dispatch({ type: 'agentDetail', workspaceId, sessionId, state: { ...base, phase: 'loading', truncated: previous?.truncated ?? false } })
    if (!live()) {
      store.dispatch({ type: 'agentDetail', workspaceId, sessionId, state: { ...base, phase: 'error', truncated: false, error: 'Offline. Reconnect to see this agent.' } })
      return
    }
    try {
      const detail = parseAgentDetail(await call('agents.inspect', { workspace_id: workspaceId, session_id: sessionId, agent_id: agentId, limit: AGENT_STEPS_LIMIT }))
      if (token !== detailToken || open !== openToken) return
      store.dispatch({
        type: 'agentDetail', workspaceId, sessionId,
        state: detail === undefined
          ? { ...base, phase: 'error', truncated: false, error: 'The Hub sent agent details this app cannot read.' }
          : { phase: 'ready', agentId, agent: detail.agent, steps: detail.steps, truncated: detail.truncated },
      })
    } catch (error) {
      if (token !== detailToken || open !== openToken) return
      const message = error instanceof HubRequestError && error.code === 'not_found' ? 'This agent is no longer known to the task.' : agentsFailure(error)
      store.dispatch({ type: 'agentDetail', workspaceId, sessionId, state: { ...base, phase: 'error', truncated: false, error: message } })
    }
  }

  function closeAgent(): void {
    detailTimer = clearTimer(detailTimer); detailToken += 1
    const current = selected()
    if (current) store.dispatch({ type: 'agentDetail', workspaceId: current.workspaceId, sessionId: current.sessionId, state: IDLE_AGENT_DETAIL })
  }

  async function loadOlder(): Promise<void> {
    const current = selected()
    if (!current || current.phase !== 'ready' || current.loadingOlder || !current.hasOlder) return
    const token = openToken
    store.dispatch({ type: 'olderLoading' })
    try {
      const result = await connection.request('hub.history', {
        workspace_id: current.workspaceId, session_id: current.sessionId, limit: HISTORY_PAGE_SIZE,
        ...compactObj({ before: current.olderCursor }),
      })
      if (!currentToken(token)) return
      if (selected()?.olderCursor !== current.olderCursor) {
        store.dispatch({ type: 'olderFailed', message: 'History changed. Try loading earlier history again.' })
        return
      }
      const page = parseHistoryPage(result)
      store.dispatch({
        type: 'olderLoaded', blocks: page.blocks, hasMore: page.hasMore && page.cursor !== current.olderCursor,
        ...compactObj({ cursor: page.cursor, todos: page.todos !== undefined && page.todosCallId !== undefined ? page.todos : undefined, todosCallId: page.todos !== undefined && page.todosCallId !== undefined ? page.todosCallId : undefined }),
      })
    } catch (error) {
      if (currentToken(token)) store.dispatch({ type: 'olderFailed', message: failureMessage(error) })
    }
  }

  // ── commands ───────────────────────────────────────────────────────

  async function run(action: 'turn.submit' | 'turn.steer' | 'turn.cancel', args: Record<string, unknown>): Promise<HubCommandResult | undefined> {
    const current = selected()
    if (!current) return undefined
    const scope = { workspaceId: current.workspaceId, sessionId: current.sessionId }
    const commandId = newCommandId()
    store.dispatch({ type: 'send', state: { phase: 'sending', commandId }, ...scope })
    if (!canMutate(store.getSnapshot(), current.workspaceId)) {
      store.dispatch({ type: 'send', state: { phase: 'failed', message: 'Offline. Nothing was sent.' }, ...scope })
      return undefined
    }
    const result = await connection.command({ ...scope, action, args, commandId })
    if (result.state === 'accepted') store.dispatch({ type: 'send', state: { phase: 'idle' }, ...scope })
    else if (result.state === 'unknown') store.dispatch({ type: 'send', state: { phase: 'unknown', message: UNKNOWN_OUTCOME, commandId }, ...scope })
    else store.dispatch({ type: 'send', state: { phase: 'failed', message: result.error?.message ?? 'The Hub did not accept that.' }, ...scope })
    return result
  }

  function textArgs(text: string, images: readonly PreparedImage[]): Record<string, unknown> | undefined {
    if (images.length === 0) return { text }
    if (!imagesSupported) { store.dispatch({ type: 'send', state: { phase: 'failed', message: IMAGES_UNSUPPORTED } }); return undefined }
    return { ...(text.trim() === '' ? {} : { text }), images: imageArgs(images) }
  }

  const afterSend = (): void => { if (presenceState === 'typing') setPresence('viewing'); scheduleHistoryRefresh() }
  async function sendTurn(action: 'turn.submit' | 'turn.steer', text: string, images: readonly PreparedImage[]): Promise<boolean> {
    const args = textArgs(text, images)
    const ok = args !== undefined && (await run(action, args))?.state === 'accepted'
    if (ok) afterSend()
    return ok
  }
  const submit = (text: string, images: readonly PreparedImage[]): Promise<boolean> => sendTurn('turn.submit', text, images)
  const steer = (text: string, images: readonly PreparedImage[]): Promise<boolean> => sendTurn('turn.steer', text, images)
  const stopTurn = async (): Promise<boolean> => (await run('turn.cancel', {}))?.state === 'accepted'

  async function runSelectedCommand(action: HubCommandAction, args: Readonly<Record<string, unknown>>, fallbackError: string, onAccepted: () => void): Promise<ActionOutcome> {
    const current = selected()
    if (!current) return { ok: false, message: 'No task is open.' }
    if (!canMutate(store.getSnapshot(), current.workspaceId)) return { ok: false, message: 'This workspace is offline or view-only.' }
    const result = await connection.command({ workspaceId: current.workspaceId, sessionId: current.sessionId, action, args })
    if (result.state === 'accepted') { onAccepted(); return { ok: true } }
    return { ok: false, message: result.error?.message ?? fallbackError }
  }

  const reconnectAcp = (): Promise<ActionOutcome> => runSelectedCommand('acp.reconnect', {}, 'Could not reconnect runtime.', () => { void refreshLatest(); void loadTaskOptions() })
  const steerAgent = (agentId: string, message: string): Promise<ActionOutcome> => {
    const trimmed = message.trim()
    if (!trimmed) return Promise.resolve({ ok: false, message: 'Enter a message for this agent.' })
    return runSelectedCommand('subagent.message', { task: agentId, message: trimmed }, 'Could not message this agent.', () => { void inspectAgent(agentId) })
  }
  const interruptAgent = (agentId: string): Promise<ActionOutcome> =>
    runSelectedCommand('subagent.interrupt', { task: agentId }, 'Could not stop this agent.', () => { void loadAgents(); void inspectAgent(agentId) })
  const renameTask = (title: string): Promise<ActionOutcome> => {
    const trimmed = title.trim()
    if (!trimmed) return Promise.resolve({ ok: false, message: 'Enter a task title.' })
    return runSelectedCommand('session.title', { title: trimmed }, 'Could not rename this task.', () => { void loadTaskOptions(); void refreshInbox() })
  }
  const deleteTask = (): Promise<ActionOutcome> =>
    runSelectedCommand('session.delete', {}, 'Could not delete this task.', () => { closeSession(); void refreshInbox() })

  async function loadTaskOptions(): Promise<void> {
    const current = selected()
    if (!current || !live()) return
    const { workspaceId, sessionId } = current, token = openToken, carry = compactObj({ options: current.options.options })
    store.dispatch({ type: 'taskOptions', workspaceId, sessionId, state: { phase: 'loading', ...carry } })
    try {
      const raw = await call('hub.task.options', { workspace_id: workspaceId, session_id: sessionId })
      if (token === openToken) store.dispatch({ type: 'taskOptions', workspaceId, sessionId, state: { phase: 'ready', options: parseTaskOptions(raw) } })
    } catch (error) {
      if (token === openToken) store.dispatch({ type: 'taskOptions', workspaceId, sessionId, state: isCockpitUnsupported(error) ? { phase: 'ready', unsupported: true, ...carry } : { phase: 'error', error: failureMessage(error), ...carry } })
    }
  }

  async function loadWorkspaceDiff(path?: string): Promise<void> {
    const current = selected()
    if (!current || !live()) return
    const { workspaceId, sessionId } = current, token = openToken, carry = compactObj({ result: current.diff.result })
    store.dispatch({ type: 'workspaceDiff', workspaceId, sessionId, state: { phase: 'loading', ...carry } })
    try {
      const raw = await call('hub.workspace.diff', { workspace_id: workspaceId, session_id: sessionId, ...compactObj({ path }) })
      if (token === openToken) store.dispatch({ type: 'workspaceDiff', workspaceId, sessionId, state: { phase: 'ready', result: parseWorkspaceDiff(raw) } })
    } catch (error) {
      if (token === openToken) store.dispatch({ type: 'workspaceDiff', workspaceId, sessionId, state: isCockpitUnsupported(error) ? { phase: 'ready', unsupported: true } : { phase: 'error', error: failureMessage(error), ...carry } })
    }
  }

  interface TaskScope { readonly workspaceId: string; readonly sessionId: string }
  type RespondAction = 'permission.respond' | 'question.respond'

  function publishDecision(scope: TaskScope, interactionId: string, state: DecisionState): void {
    store.dispatch({ type: 'decision', interactionId, state, ...scope })
    store.dispatch({ type: 'requestDecision', interactionId, state, ...scope })
  }

  /** One path for the open task and the home screen, so a decision shows the same state in both. */
  async function respondIn(scope: TaskScope, interactionId: string, decision: DecisionKind, action: RespondAction, args: Record<string, unknown>): Promise<void> {
    const publish = (state: DecisionState): void => publishDecision(scope, interactionId, state)
    publish({ phase: 'sending', decision })
    const result = await connection.command({ ...scope, action, args })
    if (result.state === 'accepted') publish({ phase: 'resolved', decision })
    else if (result.error?.code === 'interaction_already_resolved') publish({ phase: 'resolved', decision, already: true, message: result.error.message })
    else if (result.state === 'unknown') publish({ phase: 'unknown', decision, message: UNKNOWN_OUTCOME })
    else publish({ phase: 'failed', decision, message: result.error?.message ?? 'The decision was not applied.' })
  }

  /** Only answer a request this client has read, and never twice while the first answer is open. */
  function answerable(scope: TaskScope, interactionId: string, decision: DecisionKind): boolean {
    const s = store.getSnapshot(), entry = s.requests[taskKey(scope.workspaceId, scope.sessionId)]
    const open = s.selected?.workspaceId === scope.workspaceId && s.selected.sessionId === scope.sessionId ? s.selected : undefined
    if (!entry?.items.some(i => i.id === interactionId) && !open?.tail.pending.some(i => i.id === interactionId)) return false
    const phases = [entry?.decisions[interactionId]?.phase, open?.decisions[interactionId]?.phase]
    if (phases.some(p => p === 'sending' || p === 'unknown' || p === 'resolved')) return false
    if (canMutate(s, scope.workspaceId)) return true
    publishDecision(scope, interactionId, { phase: 'failed', decision, message: 'Offline. Nothing was sent.' })
    return false
  }

  async function respondFromHome(scope: TaskScope, interactionId: string, decision: DecisionKind, action: RespondAction, args: Record<string, unknown>): Promise<void> {
    if (answerable(scope, interactionId, decision)) await respondIn(scope, interactionId, decision, action, args)
  }

  async function revisePlanFor(workspaceId: string, sessionId: string, interactionId: string, note: string): Promise<void> {
    const scope = { workspaceId, sessionId }, text = note.trim()
    if (text === '' || !answerable(scope, interactionId, 'deny')) return
    // The note goes first: once the plan is declined the task moves on, and it must already have the reason.
    if (sentPlanNotes.get(interactionId) !== text) {
      publishDecision(scope, interactionId, { phase: 'sending', decision: 'deny' })
      const sent = await connection.command({ ...scope, action: 'turn.steer', args: { text } })
      if (sent.state !== 'accepted') {
        const why = sent.state === 'unknown' ? 'Could not confirm that your note was sent.' : sent.error?.message ?? 'Your note was not sent.'
        publishDecision(scope, interactionId, { phase: 'failed', decision: 'deny', message: `${why} The plan is still waiting.` })
        return
      }
      sentPlanNotes.set(interactionId, text)
      while (sentPlanNotes.size > 20) sentPlanNotes.delete(sentPlanNotes.keys().next().value as string)
    }
    await respondIn(scope, interactionId, 'deny', 'permission.respond', { request_id: interactionId, response: DECISION_RESPONSE.deny })
  }

  const decideFor = (workspaceId: string, sessionId: string, interactionId: string, decision: DecisionKind): Promise<void> =>
    respondFromHome({ workspaceId, sessionId }, interactionId, decision, 'permission.respond', { request_id: interactionId, response: DECISION_RESPONSE[decision] })
  const answerFor = (workspaceId: string, sessionId: string, interactionId: string, answers: Readonly<Record<string, string>>): Promise<void> =>
    respondFromHome({ workspaceId, sessionId }, interactionId, 'once', 'question.respond', { request_id: interactionId, answers })

  async function loadRequests(workspaceId: string, sessionId: string): Promise<void> {
    const s = store.getSnapshot(), key = taskKey(workspaceId, sessionId), task = s.tasks[key], previous = s.requests[key]
    if (task === undefined || !live()) return
    const signature = requestSignature(task), items = previous?.items ?? []
    if (previous?.phase === 'loading' && previous.signature === signature) return
    const publish = (state: { readonly phase: 'loading' | 'ready' | 'error'; readonly items: readonly PendingInteraction[]; readonly complete: boolean; readonly error?: string }): void =>
      store.dispatch({ type: 'requests', workspaceId, sessionId, state: { ...state, signature } })
    publish({ phase: 'loading', items, complete: false })
    try {
      const result = await connection.request('hub.history', { workspace_id: workspaceId, session_id: sessionId, limit: 1 })
      if (!Array.isArray(result.pending_interactions)) publish({ phase: 'error', items: [], complete: false, error: REQUESTS_UNSUPPORTED })
      else publish({ phase: 'ready', items: pendingFromHistory(result.pending_interactions), complete: result.pending_complete !== false })
    } catch (error) {
      publish({ phase: 'error', items, complete: false, error: failureMessage(error) })
    }
  }

  async function configure(field: 'model' | 'effort' | 'mode' | 'goal', requested: string, action: 'model.set' | 'effort.set' | 'mode.set' | 'goal.set', args: Record<string, unknown>, expectedRevision?: number): Promise<void> {
    const current = selected()
    if (!current) return
    const scope = { workspaceId: current.workspaceId, sessionId: current.sessionId }
    store.dispatch({ type: 'config', field, value: { requested, phase: 'requested' }, ...scope })
    const result = await connection.command({ ...scope, action, args, ...compactObj({ expectedRevision }) })
    if (result.state === 'accepted') { store.dispatch({ type: 'config', field, value: { phase: 'accepted' }, ...scope }); void loadTaskOptions() }
    else if (result.state === 'unknown') store.dispatch({ type: 'config', field, value: { phase: 'unknown', message: UNKNOWN_OUTCOME }, ...scope })
    else store.dispatch({ type: 'config', field, value: { phase: 'rejected', message: result.error?.message ?? 'The change was not accepted.' }, ...scope })
  }

  const setModel = (profile: string | undefined, model: string): Promise<void> => configure('model', model, 'model.set', { model, ...compactObj({ provider_profile: profile }) })
  const setEffort = (effort: string): Promise<void> => configure('effort', effort, 'effort.set', { effort })
  const setMode = (mode: string): Promise<void> => configure('mode', mode, 'mode.set', { mode })
  const setGoal = (objective: string): Promise<void> => configure('goal', objective, 'goal.set', { input: objective }, selected()?.goal.revision)

  // ── tasks, devices, usage, presence ────────────────────────────────

  async function createTask(workspaceId: string, prompt?: string): Promise<{ readonly ok: true; readonly workspaceId: string; readonly sessionId: string } | { readonly ok: false; readonly message: string }> {
    if (!canMutate(store.getSnapshot(), workspaceId)) return { ok: false, message: 'This workspace is offline or view-only.' }
    const opened = await connection.command({ workspaceId, action: 'session.open', args: {} })
    if (opened.state !== 'accepted') return { ok: false, message: opened.error?.message ?? 'Could not create a new task.' }
    const sessionId = str(rec(opened.result).session_id)
    if (!sessionId) return { ok: false, message: 'The workspace opened a task without returning its id.' }
    const cleanPrompt = prompt?.trim()
    if (cleanPrompt) await connection.command({ workspaceId, sessionId, action: 'turn.submit', args: { text: cleanPrompt } })
    void refreshInbox()
    return { ok: true, workspaceId, sessionId }
  }

  async function loadDevices(includeRevoked = false): Promise<void> {
    if (!live()) return
    const previous = store.getSnapshot().devices
    store.dispatch({ type: 'devices', state: { ...previous, phase: 'loading' } })
    try {
      const result = await connection.request('hub.devices.list', includeRevoked ? { include_revoked: true } : {})
      const devices = mapFiltered<DeviceView>(result.devices, item => {
        const row = rec(item), id = str(row.id)
        if (!id) return undefined
        return {
          id, userId: str(row.user_id) ?? '', displayName: str(row.display_name) ?? '', label: str(row.label) ?? id,
          status: str(row.status) ?? 'unknown', createdAt: str(row.created_at) ?? null, lastSeenAt: str(row.last_seen_at) ?? null,
          revokedAt: str(row.revoked_at) ?? null, current: row.current === true,
        }
      })
      store.dispatch({ type: 'devices', state: { phase: 'ready', list: devices, canRevokeAll: result.can_revoke_all === true } })
    } catch (error) {
      if (error instanceof HubRequestError && (error.code === 'unsupported' || error.code === 'unknown_method')) {
        store.dispatch({ type: 'devices', state: { phase: 'ready', list: [], canRevokeAll: false, unsupported: true } })
      } else store.dispatch({ type: 'devices', state: { ...previous, phase: 'error', error: failureMessage(error) } })
    }
  }

  async function revokeDevice(deviceId: string): Promise<boolean> {
    const { revokeError: _, ...previous } = store.getSnapshot().devices
    store.dispatch({ type: 'devices', state: { ...previous, revokingId: deviceId } })
    try { await connection.request('hub.devices.revoke', { device_id: deviceId }); await loadDevices(); return true }
    catch (error) { store.dispatch({ type: 'devices', state: { ...previous, revokeError: { deviceId, message: failureMessage(error) } } }); return false }
  }

  async function loadUsage(): Promise<void> {
    const previous = store.getSnapshot().usage
    const carry = previous.phase === 'idle' ? {} : compactObj({ report: previous.report, extras: previous.extras })
    store.dispatch({ type: 'usage', state: { phase: 'loading', ...carry } })
    try {
      const result = await connection.request('hub.usage')
      store.dispatch({ type: 'usage', state: { phase: 'ready', report: usageFromResult(result), ...compactObj({ extras: usageExtrasFromResult(result) }) } })
    } catch (error) {
      store.dispatch({ type: 'usage', state: { phase: 'error', message: failureMessage(error), ...carry } })
    }
  }

  function sendPresence(workspaceId: string, sessionId: string, state: PresenceState): void {
    if (live()) void connection.request('hub.presence.update', { workspace_id: workspaceId, session_id: sessionId, state }).catch(() => undefined)
  }

  function setPresence(state: PresenceState): void {
    const current = selected()
    if (!current) return
    typingTimer = clearTimer(typingTimer)
    if (state === 'typing') {
      typingTimer = timers.setTimeout(() => { typingTimer = undefined; if (presenceState === 'typing') setPresence('viewing') }, TYPING_IDLE_MS)
    }
    if (state === presenceState) return
    presenceState = state
    sendPresence(current.workspaceId, current.sessionId, state)
  }

  // ── supervisor, machines, autopilot, watch ─────────────────────────

  function restoreSupervisorSteps(thread: 'shared' | 'autopilot', value: unknown): void {
    for (const raw of arr(value)) { const step = parseSupervisorStep(raw); if (step) store.dispatch({ type: 'supervisorStep', thread, step }) }
  }

  async function supervisorOpen(): Promise<void> {
    const phase = store.getSnapshot().supervisor.phase
    if (phase === 'ready' || phase === 'loading' || phase === 'unsupported') return
    store.dispatch({ type: 'supervisor', patch: { phase: 'loading' } })
    void loadAutopilot(); void loadWatches()
    try {
      const result = await connection.request('supervisor.thread.open', {})
      supervisorThread = str(result.thread_id)
      store.dispatch({ type: 'supervisor', patch: { phase: 'ready', working: result.busy === true, workingSince: parseWorkingSince(result.busy, result.working_since), ...compactObj({ threadId: supervisorThread }) } })
      store.dispatch({ type: 'supervisorMessages', messages: parseMessages(result.messages) })
      store.dispatch({ type: 'supervisorConfirmations', confirmations: parseCards(result.confirmations) })
      restoreSupervisorSteps('shared', result.steps)
      const reported = str(result.config_status)
      if (reported !== undefined && store.getSnapshot().supervisorConfig.phase === 'idle') {
        const known = parseSupervisorConfig({ status: reported })
        if (known.status !== 'invalid') store.dispatch({ type: 'supervisorConfig', patch: { status: known.status } })
      }
      void supervisorConfigGet()
    } catch (error) {
      if (error instanceof HubRequestError && error.code === 'unsupported') store.dispatch({ type: 'supervisor', patch: { phase: 'unsupported' } })
      else store.dispatch({ type: 'supervisor', patch: { phase: 'error', error: failureMessage(error) } })
    }
  }

  async function supervisorSend(text: string, source: 'text' | 'voice' = 'text', explicitId?: string): Promise<boolean> {
    const key = text.trim()
    const messageId = explicitId ?? pendingMessageIds.get(key) ?? newCommandId()
    store.dispatch({ type: 'supervisor', patch: { busy: true } })
    try {
      const result = await connection.request('supervisor.message.submit', { message_id: messageId, text, source, ...compactObj({ thread_id: supervisorThread }) })
      pendingMessageIds.delete(key)
      const messages = parseMessages(result.messages)
      store.dispatch({ type: 'supervisorMessages', messages: messages.length > 0 ? messages : [{ id: messageId, role: 'user', text, at: iso(), source }] })
      store.dispatch({ type: 'supervisorConfirmations', confirmations: parseCards(result.confirmations) })
      store.dispatch({ type: 'supervisor', patch: result.duplicate === true ? { busy: false, error: undefined } : { busy: false, working: true } })
      return true
    } catch (error) {
      if (error instanceof HubRequestError && (error.code as string) === 'unconfigured') {
        pendingMessageIds.delete(key)
        store.dispatch({ type: 'supervisorConfig', patch: { status: 'unconfigured' } })
        store.dispatch({ type: 'supervisor', patch: { busy: false, error: UNCONFIGURED_PROMPT } })
        return false
      }
      const uncertain = error instanceof HubRequestError && error.uncertain
      if (uncertain) {
        pendingMessageIds.set(key, messageId)
        while (pendingMessageIds.size > 20) pendingMessageIds.delete(pendingMessageIds.keys().next().value as string)
      } else pendingMessageIds.delete(key)
      store.dispatch({ type: 'supervisor', patch: { busy: false, error: uncertain ? UNKNOWN_OUTCOME : failureMessage(error) } })
      return false
    }
  }

  async function refreshOneThread(thread: 'shared' | 'autopilot', threadId?: string): Promise<void> {
    try {
      const result = await connection.request('supervisor.thread.open', threadId ? { thread_id: threadId } : {})
      const resolvedId = str(result.thread_id) ?? (thread === 'shared' ? supervisorThread : threadId)
      if (thread === 'shared') supervisorThread = resolvedId
      store.dispatch({
        type: 'threadRefreshed', thread, messages: parseMessages(result.messages), confirmations: parseCards(result.confirmations),
        working: result.busy === true, workingSince: parseWorkingSince(result.busy, result.working_since), ...compactObj({ threadId: resolvedId }),
      })
      restoreSupervisorSteps(thread, result.steps)
      if (thread === 'shared') {
        cardDetailTries = 0
        // The first open failed before it could read the model.
        if (store.getSnapshot().supervisorConfig.phase === 'idle') void supervisorConfigGet()
      }
    } catch (error) {
      if (thread === 'shared' && error instanceof HubRequestError && error.code === 'unsupported') store.dispatch({ type: 'supervisor', patch: { phase: 'unsupported' } })
      else if (thread === 'autopilot' && error instanceof HubRequestError && AUTOPILOT_HIDDEN_CODES.has(error.code)) store.dispatch({ type: 'autopilotThread', patch: { phase: 'hidden' } })
      else if (thread === 'shared' && live() && !(error instanceof HubRequestError && error.code === 'forbidden')
        && store.getSnapshot().supervisor.confirmations.some(c => c.needsDetail && c.state === 'pending' && !(c.expiresAt !== undefined && Date.parse(c.expiresAt) <= now()))) {
        // A card still waits for its full request and cannot be confirmed without it. After a reconnect every thread is read again anyway.
        cardDetailTimer = clearTimer(cardDetailTimer)
        cardDetailTimer = timers.setTimeout(() => { cardDetailTimer = undefined; if (live()) void refreshOneThread('shared') }, Math.min(CARD_DETAIL_RETRY_MAX_MS, CARD_DETAIL_RETRY_MS * 2 ** Math.min(cardDetailTries++, 8)))
      }
    }
  }

  async function refreshThreads(): Promise<void> {
    const s = store.getSnapshot(), jobs: Promise<void>[] = []
    if (s.supervisor.phase === 'ready' || s.supervisor.phase === 'error') jobs.push(refreshOneThread('shared'))
    if (s.selfUserId !== undefined && isHubOwner(s) && (s.autopilotThread.phase === 'ready' || s.autopilotThread.phase === 'error')) {
      jobs.push(refreshOneThread('autopilot', autopilotThreadId(s.selfUserId)))
    }
    await Promise.all(jobs)
    for (const [id, thread] of [...uncheckedCards]) void recheckCard(id, thread)
  }

  async function machinesList(): Promise<void> {
    const previous = store.getSnapshot().machines
    store.dispatch({ type: 'machines', state: { phase: 'loading', list: previous.list } })
    try { store.dispatch({ type: 'machines', state: { phase: 'ready', list: parseMachines(await call('hub.machines.list')) } }) }
    catch (error) {
      store.dispatch({ type: 'machines', state: isLegacyUnsupported(error) ? { phase: 'ready', list: [] } : { phase: 'error', list: previous.list, error: failureMessage(error) } })
    }
  }

  async function supervisorConfigGet(): Promise<void> {
    store.dispatch({ type: 'supervisorConfig', patch: { phase: 'loading' } })
    try { store.dispatch({ type: 'supervisorConfigView', view: parseSupervisorConfig(await call('supervisor.config.get')) }) }
    catch (error) {
      store.dispatch({ type: 'supervisorConfig', patch: isLegacyUnsupported(error) ? { phase: 'ready' } : { phase: 'error', error: failureMessage(error) } })
    }
  }

  async function supervisorConfigOptions(input: SupervisorOptionsInput): Promise<void> {
    const token = (optionsToken += 1), previous = store.getSnapshot().supervisorConfig.options.options
    store.dispatch({ type: 'supervisorConfigOptions', state: { phase: 'loading', ...compactObj({ options: previous }) } })
    try {
      const result = await call('supervisor.config.options', { machine_id: input.machineId, ...compactObj({ profile: input.profile, model: input.model }) })
      if (token !== optionsToken) return
      const opts = parseSupervisorOptions(result)
      store.dispatch({ type: 'supervisorConfigOptions', state: opts ? { phase: 'ready', options: opts } : { phase: 'error', error: 'The Hub sent options this app cannot read.' } })
    } catch (error) {
      if (token === optionsToken) store.dispatch({ type: 'supervisorConfigOptions', state: { phase: 'error', error: failureMessage(error) } })
    }
  }

  async function supervisorConfigSet(input: SupervisorConfigInput): Promise<boolean> {
    store.dispatch({ type: 'supervisorConfig', patch: { saving: true } })
    try {
      const view = parseSupervisorConfig(await call('supervisor.config.set', { machine_id: input.machineId, profile: input.profile, model: input.model, effort: input.effort }))
      if (view.status === 'invalid') {
        store.dispatch({ type: 'supervisorConfig', patch: { saving: false, saveError: view.message ?? 'The Hub did not accept that choice.' } })
        return false
      }
      store.dispatch({ type: 'supervisorConfigView', view })
      return true
    } catch (error) {
      const uncertain = error instanceof HubRequestError && error.uncertain
      store.dispatch({ type: 'supervisorConfig', patch: { saving: false, saveError: uncertain ? UNKNOWN_OUTCOME : failureMessage(error) } })
      if (uncertain) void supervisorConfigGet()
      return false
    }
  }

  async function loadOwnerList<V>(kind: 'autopilot' | 'watch', method: string, parse: (raw: unknown) => V | undefined, label: string, onView: (v: V) => void): Promise<void> {
    store.dispatch({ type: kind, patch: { phase: 'loading' } })
    try {
      const view = parse(await call(method))
      if (!view) store.dispatch({ type: kind, patch: { phase: 'error', error: `The Hub sent ${label} answer this app cannot read.` } })
      else { onView(view); void maybeOpenAutopilotThread() }
    } catch (error) {
      store.dispatch({ type: kind, patch: isLegacyUnsupported(error) ? { phase: 'ready', unsupported: true } : { phase: 'error', error: failureMessage(error) } })
    }
  }

  const loadAutopilot = (): Promise<void> => loadOwnerList('autopilot', 'supervisor.autopilot.get', parseAutopilotView, 'an Autopilot', view => store.dispatch({ type: 'autopilotView', view }))
  const loadWatches = (): Promise<void> => loadOwnerList('watch', 'supervisor.watch.list', parseWatchView, 'a Watch', view => store.dispatch({ type: 'watchView', view }))

  async function setAutopilot(input: AutopilotInput): Promise<boolean> {
    if (input.instruction !== undefined && input.instruction.length > AUTOPILOT_INSTRUCTION_LIMIT) {
      store.dispatch({ type: 'autopilot', patch: { savingId: undefined, saveError: `The instruction can be at most ${AUTOPILOT_INSTRUCTION_LIMIT} characters.` } })
      return false
    }
    store.dispatch({ type: 'autopilot', patch: { savingId: input.workspaceId } })
    try {
      const row = parseAutopilotRow((await call('supervisor.autopilot.set', { workspace_id: input.workspaceId, enabled: input.enabled, ...compactObj({ instruction: input.instruction, expires_at: input.expiresAt, mode: input.mode }) })).workspace)
      if (!row) { store.dispatch({ type: 'autopilot', patch: { savingId: undefined, saveError: 'The Hub sent an answer this app cannot read. Checking what it saved…' } }); void loadAutopilot(); return false }
      store.dispatch({ type: 'autopilotRow', row }); store.dispatch({ type: 'autopilot', patch: { savingId: undefined } }); void maybeOpenAutopilotThread()
      return true
    } catch (error) {
      const uncertain = error instanceof HubRequestError && error.uncertain
      store.dispatch({ type: 'autopilot', patch: { savingId: undefined, saveError: uncertain ? UNKNOWN_OUTCOME : failureMessage(error) } })
      if (uncertain) void loadAutopilot()
      return false
    }
  }

  async function setWatch(input: WatchInput): Promise<boolean> {
    const interval = input.reviewIntervalMinutes
    if (interval !== undefined && interval !== null && (!Number.isInteger(interval) || interval < WATCH_REVIEW_MIN_MINUTES || interval > WATCH_REVIEW_MAX_MINUTES)) {
      store.dispatch({ type: 'watch', patch: { savingKey: undefined, saveError: `The review interval must be a whole number of minutes from ${WATCH_REVIEW_MIN_MINUTES} to ${WATCH_REVIEW_MAX_MINUTES}.` } })
      return false
    }
    store.dispatch({ type: 'watch', patch: { savingKey: watchKey(input.workspaceId, input.taskId) } })
    try {
      const row = parseWatchRow((await call('supervisor.watch.set', { workspace_id: input.workspaceId, task_id: input.taskId, enabled: input.enabled, ...compactObj({ review_interval_minutes: interval, expires_at: input.expiresAt }) })).watch)
      if (!row) { store.dispatch({ type: 'watch', patch: { savingKey: undefined, saveError: 'The Hub sent an answer this app cannot read. Checking what it saved…' } }); void loadWatches(); return false }
      store.dispatch({ type: 'watchRow', row }); store.dispatch({ type: 'watch', patch: { savingKey: undefined } }); void maybeOpenAutopilotThread()
      return true
    } catch (error) {
      const uncertain = error instanceof HubRequestError && error.uncertain
      store.dispatch({ type: 'watch', patch: { savingKey: undefined, saveError: uncertain ? UNKNOWN_OUTCOME : failureMessage(error) } })
      if (uncertain) { await loadWatches(); store.dispatch({ type: 'watch', patch: { saveError: UNKNOWN_OUTCOME } }) }
      return false
    }
  }

  function requestWatchRelist(): void {
    if (relistTimer !== undefined) return
    const wait = Math.max(0, lastRelistAt + WATCH_RELIST_MS - now())
    if (wait === 0) { lastRelistAt = now(); void loadWatches(); return }
    relistTimer = setTimeout(() => { relistTimer = undefined; lastRelistAt = now(); void loadWatches() }, wait)
  }

  const isAutopilotThread = (threadId: unknown): boolean => {
    const self = store.getSnapshot().selfUserId
    return typeof threadId === 'string' && self !== undefined && threadId === autopilotThreadId(self)
  }

  async function maybeOpenAutopilotThread(): Promise<void> {
    const s = store.getSnapshot()
    if (!isHubOwner(s) || s.selfUserId === undefined) return
    if (s.autopilot.all?.active !== true && !s.autopilot.rows.some(r => r.active) && !s.watch.rows.some(r => r.active)) return
    await autopilotThreadOpen()
  }

  async function autopilotThreadOpen(): Promise<void> {
    const s = store.getSnapshot(), self = s.selfUserId, phase = s.autopilotThread.phase
    if (!isHubOwner(s) || self === undefined || phase === 'loading' || phase === 'ready' || phase === 'hidden') return
    const threadId = autopilotThreadId(self)
    store.dispatch({ type: 'autopilotThread', patch: { phase: 'loading', threadId } })
    try {
      const result = await connection.request('supervisor.thread.open', { thread_id: threadId })
      store.dispatch({ type: 'autopilotThread', patch: { phase: 'ready', threadId: str(result.thread_id) ?? threadId, working: result.busy === true } })
      store.dispatch({ type: 'autopilotThreadMessages', messages: parseMessages(result.messages) })
      store.dispatch({ type: 'autopilotThreadConfirmations', confirmations: parseCards(result.confirmations) })
    } catch (error) {
      store.dispatch({
        type: 'autopilotThread',
        patch: error instanceof HubRequestError && AUTOPILOT_HIDDEN_CODES.has(error.code) ? { phase: 'hidden' } : { phase: 'error', error: failureMessage(error) },
      })
    }
  }

  const patchCardIn = (thread: 'shared' | 'autopilot') => (id: string, patch: Partial<SupervisorConfirmation>): void =>
    store.dispatch(thread === 'shared' ? { type: 'supervisorConfirmation', id, patch } : { type: 'autopilotThreadConfirmation', id, patch })

  const autopilotThreadRespond = (confirmationId: string, decision: 'confirm' | 'cancel'): Promise<void> => {
    const self = store.getSnapshot().selfUserId
    return respondToCard(self === undefined ? undefined : autopilotThreadId(self), 'autopilot', confirmationId, decision)
  }
  const supervisorRespond = (confirmationId: string, decision: 'confirm' | 'cancel'): Promise<void> =>
    respondToCard(supervisorThread, 'shared', confirmationId, decision)

  async function supervisorCancel(): Promise<boolean> {
    try { return (await connection.request('supervisor.turn.cancel', supervisorThread ? { thread_id: supervisorThread } : {})).cancelled === true }
    catch (error) { store.dispatch({ type: 'supervisor', patch: { error: failureMessage(error) } }); return false }
  }

  async function readCardOutcome(confirmationId: string, thread: 'shared' | 'autopilot'): Promise<boolean> {
    const status = await connection.request('supervisor.action.status', { confirmation_id: confirmationId })
    const known = parseConfirmation({ id: confirmationId, ...rec(status.confirmation ?? status) })
    if (!known || known.state === 'confirming') return false
    uncheckedCards.delete(confirmationId)
    patchCardIn(thread)(confirmationId, { state: known.state, ...compactObj({ message: known.message }) })
    return true
  }

  /** A live update may settle a card before its answer arrives. Nothing unknown or late may undo that. */
  function cardSettled(confirmationId: string, thread: 'shared' | 'autopilot'): boolean {
    const view = store.getSnapshot(), shown = (thread === 'shared' ? view.supervisor : view.autopilotThread).confirmations.find(c => c.id === confirmationId)
    return shown !== undefined && shown.state !== 'pending' && shown.state !== 'confirming'
  }

  async function recheckCard(confirmationId: string, thread: 'shared' | 'autopilot'): Promise<void> {
    if (cardSettled(confirmationId, thread)) { uncheckedCards.delete(confirmationId); return }
    try { await readCardOutcome(confirmationId, thread) } catch (error) {
      // Anything else is checked again on the next reconnect.
      if (!(error instanceof HubRequestError && error.code === 'not_found') || !uncheckedCards.delete(confirmationId) || cardSettled(confirmationId, thread)) return
      patchCardIn(thread)(confirmationId, { state: 'failed', message: 'This is settled, but its outcome is no longer listed. Check the chat before you ask again.' })
    }
  }

  async function respondToCard(threadId: string | undefined, thread: 'shared' | 'autopilot', confirmationId: string, decision: 'confirm' | 'cancel'): Promise<void> {
    const patchCard = patchCardIn(thread)
    const cards = thread === 'shared' ? store.getSnapshot().supervisor.confirmations : store.getSnapshot().autopilotThread.confirmations
    const before = cards.find(c => c.id === confirmationId)?.state ?? 'pending'
    patchCard(confirmationId, { state: 'confirming' })
    try {
      const result = await connection.request('supervisor.confirmation.respond', { confirmation_id: confirmationId, decision, response_id: newCommandId(), ...compactObj({ thread_id: threadId }) })
      uncheckedCards.delete(confirmationId)
      const fallbackState = decision === 'confirm' ? 'confirmed' : 'cancelled'
      const updated = parseConfirmation(result.confirmation ?? { id: confirmationId, state: fallbackState })
      if (updated?.state === 'confirming' && cardSettled(confirmationId, thread)) return
      patchCard(confirmationId, updated ? { state: updated.state, ...compactObj({ message: updated.message }) } : { state: fallbackState })
      // Not settled yet: ask again after the next reconnect if no update arrives.
      if (updated?.state === 'confirming') uncheckedCards.set(confirmationId, thread)
    } catch (error) {
      if (cardSettled(confirmationId, thread)) return
      if (error instanceof HubRequestError && error.uncertain) {
        try { if (await readCardOutcome(confirmationId, thread)) return } catch { /* fall through */ }
        if (cardSettled(confirmationId, thread)) return
        uncheckedCards.set(confirmationId, thread)
        patchCard(confirmationId, { state: 'confirming', message: 'Checking what happened…' })
        return
      }
      if (error instanceof HubRequestError && TRANSIENT_CARD.has(error.code)) {
        // A card that had already failed keeps its Try again button, for the answer just given.
        patchCard(confirmationId, { state: before === 'confirming' ? 'pending' : before, message: `${failureMessage(error)} Try again.`, ...(before === 'failed' ? { failedDecision: decision } : {}) })
        return
      }
      patchCard(confirmationId, { state: error instanceof HubRequestError && error.code === 'conflict' ? 'expired' : 'failed', message: failureMessage(error), failedDecision: decision })
    }
  }

  // ── resync & lifecycle ─────────────────────────────────────────────

  function refreshAll(reconnected: boolean): void {
    const s = store.getSnapshot()
    void refreshInbox()
    if (s.usage.phase !== 'idle') void loadUsage()
    if (s.machines.phase !== 'loading') void machinesList()
    if (s.supervisorConfig.phase !== 'idle') void supervisorConfigGet()
    if (s.autopilot.phase !== 'idle' && !s.autopilot.unsupported) void loadAutopilot()
    if (s.watch.phase !== 'idle' && !s.watch.unsupported) void loadWatches()
    if (needs.getSnapshot().phase !== 'idle') void needs.load()
    void refreshThreads()
    for (const key of Object.keys(s.requests)) { const task = s.tasks[key]; if (task) void loadRequests(task.workspaceId, task.id) }
    const current = selected()
    if (reconnected && current?.send.phase === 'failed') store.dispatch({ type: 'send', state: { phase: 'idle' }, workspaceId: current.workspaceId, sessionId: current.sessionId })
    if (current && !sessionSub && !startingSelected) void startSelected(current.workspaceId, current.sessionId)
    else if (current && sessionSub) {
      void refreshLatest(); void loadAgents(); void loadTaskOptions()
      if (presenceState !== 'idle') sendPresence(current.workspaceId, current.sessionId, presenceState)
    }
  }

  async function resync(): Promise<void> {
    const state = connection.status().state
    if (state === 'revoked' || state === 'closed') return
    if (state !== 'live') { connection.resume(); return }
    await connection.verifyLink(RESYNC_PROBE_MS, { notify: true })
  }

  function applyThreadEvent(thread: 'shared' | 'autopilot', isConfirmFrame: boolean, payload: Readonly<Record<string, unknown>>): void {
    const messages = parseMessages([payload.message, ...arr(payload.messages)])
    if (messages.length > 0) store.dispatch({ type: thread === 'shared' ? 'supervisorMessages' : 'autopilotThreadMessages', messages })
    const step = parseSupervisorStep(payload.step)
    if (step) store.dispatch({ type: 'supervisorStep', thread, step })
    const stopped = thread === 'shared'
      ? messages.some(m => m.role === 'xerxes' || (m.role === 'system' && /^xerxes stopped/i.test(m.text)))
      : messages.some(m => m.role === 'xerxes')
    const working = payload.activity === 'working'
    if (working || payload.activity === 'idle' || stopped) {
      store.dispatch(thread === 'shared' ? { type: 'supervisor', patch: { working, workingSince: parseWorkingSince(working, payload.working_since) } } : { type: 'autopilotThread', patch: { working } })
    }
    const confirmation = parseConfirmation(isConfirmFrame ? payload.confirmation ?? payload : payload.confirmation)
    if (confirmation) store.dispatch({ type: thread === 'shared' ? 'supervisorConfirmations' : 'autopilotThreadConfirmations', confirmations: [confirmation] })
  }

  function start(): void {
    disposers.push(connection.onStatus(status => {
      store.dispatch({ type: 'connection', status })
      if (status.state !== 'live') { if (status.state !== 'replaying') wasLive = false; return }
      if (wasLive) return
      wasLive = true
      const userId = connection.helloInfo().userId
      if (userId) store.dispatch({ type: 'self', userId })
      inboxRetryTimer = clearTimer(inboxRetryTimer); inboxRetries = 0
      refreshAll(true)
    }))
    const verified = connection.onLinkVerified?.(() => { if (live()) refreshAll(false) })
    if (verified) disposers.push(verified)
    disposers.push(connection.onNotice((type, payload) => {
      if (type === 'hub.presence') {
        const p = parsePresence(payload)
        if (p) store.dispatch({ type: 'presence', workspaceId: p.workspaceId, ...compactObj({ sessionId: p.sessionId }), entries: p.entries })
      } else if (type === 'supervisor.thread_event' && payload.needs_changed === true) {
        // The list is the same whichever thread is on screen.
        void needs.load()
      } else if ((type === 'supervisor.thread_event' || type === 'supervisor.confirmation') && isAutopilotThread(payload.thread_id)) {
        applyThreadEvent('autopilot', type === 'supervisor.confirmation', payload)
      } else if ((type === 'supervisor.thread_event' || type === 'supervisor.confirmation') && typeof payload.thread_id === 'string' && payload.thread_id.startsWith(AUTOPILOT_THREAD_PREFIX)) {
        // Another owner's Autopilot thread, or ours before selfUserId is known; ignore.
      } else if ((type === 'supervisor.thread_event' || type === 'supervisor.confirmation') && supervisorThread !== undefined && typeof payload.thread_id === 'string' && payload.thread_id !== supervisorThread) {
        // A different thread from the one on screen, such as the Hub's Team thread beside the owner's own chat.
      } else if (type === 'supervisor.thread_event') {
        applyThreadEvent('shared', false, payload)
        const { phase } = store.getSnapshot().supervisor
        if (payload.refresh === true && (phase === 'ready' || phase === 'error')) void refreshOneThread('shared')
      } else if ((type as string) === 'supervisor.config_changed') {
        const view = parseSupervisorConfig(payload)
        if (view.status === 'invalid' && payload.status !== 'invalid') void supervisorConfigGet()
        else store.dispatch({ type: 'supervisorConfigView', view })
      } else if ((type as string) === 'supervisor.autopilot_changed') {
        const row = parseAutopilotRow(payload.workspace)
        if (row) { store.dispatch({ type: 'autopilotRow', row }); void maybeOpenAutopilotThread() }
        else void loadAutopilot()
      } else if ((type as string) === 'supervisor.watch_update') {
        const row = parseWatchRow(payload.watch)
        if (row) { store.dispatch({ type: 'watchRow', row }); void maybeOpenAutopilotThread() }
        else requestWatchRelist()
      } else if (type === 'supervisor.confirmation') {
        const c = parseConfirmation(payload.confirmation ?? payload)
        if (c) store.dispatch({ type: 'supervisorConfirmations', confirmations: [c] })
      }
    }))
    store.dispatch({ type: 'connection', status: connection.status() })
    connection.connect()
  }

  function dispose(): void {
    superagentControl.dispose(); needs.dispose()
    stopSelected()
    typingTimer = clearTimer(typingTimer)
    inboxRetryTimer = clearTimer(inboxRetryTimer)
    for (const stop of disposers.splice(0)) stop()
    cardDetailTimer = clearTimer(cardDetailTimer)
    if (relistTimer !== undefined) clearTimeout(relistTimer)
    relistTimer = undefined
    inboxSub?.dispose(); inboxSub = undefined
    interactionReplay?.dispose(); interactionReplay = undefined
    sessionSub?.dispose(); sessionSub = undefined
    connection.close()
  }

  return {
    imagesSupported, superagentControl, needs,
    start, dispose, refreshInbox, openSession, closeSession, loadOlder, loadAgents, inspectAgent, closeAgent, resync,
    reconnectNow: () => { connection.reconnectNow() },
    submit, steer, stopTurn, reconnectAcp, loadRequests, decideFor, answerFor, revisePlanFor,
    setModel, setEffort, setMode, setGoal, loadTaskOptions, loadWorkspaceDiff,
    steerAgent, interruptAgent, renameTask, deleteTask,
    createTask, loadDevices, revokeDevice, loadUsage, setPresence, supervisorOpen, supervisorSend, supervisorRespond, supervisorCancel,
    machinesList, supervisorConfigGet, supervisorConfigOptions, supervisorConfigSet, loadAutopilot, setAutopilot,
    autopilotThreadOpen, autopilotThreadRespond, loadWatches, setWatch,
  }
}
