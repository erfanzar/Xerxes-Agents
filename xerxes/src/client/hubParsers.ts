// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord, type HubEvent, type WorkspaceHealth } from '../hub/protocol.js'
import { asActor } from './hubConnection.js'
import type {
  AutopilotPerson, AutopilotRow, AutopilotView, EffortOption, MachineView, ModeOption, ModelChoice, ModelOption, PresenceChip, ProfileOption, SupervisorChoice, SupervisorConfigStatus, SupervisorConfigView,
  SupervisorOptions, TaskOptions, TaskSummary, WatchAnomaly, WatchAnomalyKind, WatchRow, WatchStats, WatchTests, WatchView, WorkspaceDiffLine, WorkspaceDiffLineKind, WorkspaceDiffResult, WorkspaceView,
} from './hubTypes.js'
import { isImageOmittedPlaceholder, todosOf, toolDetails, toolOutput, toolSummary, userInputOf, type AcpStatus, type Block, type FoldInput } from './sessionFold.js'
import { formatInternalWakeNotice, transcriptContent, userMessageKind } from './transcriptCore.js'
import { NO_ACTIVITY, activityAfter, taskStatusOf, type AgentRow, type AgentStep, type TaskActivity, type TodoItem } from './taskTypes.js'
import { arr, clip, compactObj, dedupeBy, isPlainObject, isoOr, isoOrNull, mapFiltered, nonNegNum, num, oneOf, oneOfOrUndefined, rec, str } from './wireSchema.js'

/** Tolerant readers for Hub payloads. Drops unreadable data instead of guessing; never throws. Browser-safe. */

const HEALTH: ReadonlySet<string> = new Set<WorkspaceHealth>(['online', 'connecting', 'stale', 'offline', 'needs_operator'])
const RESOLVING: ReadonlySet<string> = new Set([
  'permission_resolved', 'question_resolved', 'interaction_resolved', 'permission_response', 'approval_response', 'question_response',
])
const LIVE_STEP_STATES: ReadonlySet<string> = new Set(['running', 'done', 'error'])
const CONFIRMATION_STATES: ReadonlySet<string> = new Set(['pending', 'confirming', 'confirmed', 'cancelled', 'expired', 'failed'])
const WATCH_ANOMALY_KINDS: ReadonlySet<string> = new Set<WatchAnomalyKind>(['loop', 'stall', 'test_fail_repeat', 'error_burst', 'context_high', 'goal_blocked'])
const CONFIG_STATUSES: ReadonlySet<string> = new Set<SupervisorConfigStatus>(['configured', 'unconfigured', 'machine_offline', 'invalid'])
const STEP_KINDS: ReadonlySet<string> = new Set(['text', 'thinking', 'tool', 'notice'])
const STEP_STATES: ReadonlySet<string> = new Set(['working', 'done', 'error'])
const DIFF_LINE_KINDS: ReadonlySet<string> = new Set<WorkspaceDiffLineKind>(['add', 'context', 'del', 'file', 'hunk', 'meta'])
const ACTIVE_AGENT_STATES = new Set(['running', 'queued', 'working'])
const EPOCH_ISO = new Date(0).toISOString()
const AGENT_LIST_LIMIT = 200
const AGENT_STEP_LIMIT = 200

const countOrNull = (value: unknown): number | null | undefined => (value === null ? null : nonNegNum(value))

export function parseWorkspace(raw: unknown): WorkspaceView | undefined {
  const r = rec(raw)
  const id = str(r.workspace_id) ?? str(r.id)
  if (!id) return undefined
  const caps = rec(r.capabilities)
  const models = mapFiltered([...arr(r.models), ...arr(caps.models)], item => {
    const m = rec(item)
    const model = str(m.model)
    const profile = str(m.profile) ?? str(m.provider_profile)
    return model && profile ? { profile, model, label: str(m.label) ?? model } : undefined
  })
  const efforts = [...new Set([...arr(r.efforts), ...arr(caps.efforts)].filter((e): e is string => typeof e === 'string'))]
  return { id, label: str(r.label) ?? str(r.name) ?? id, health: oneOf<WorkspaceHealth>(r.health, HEALTH, 'stale'), ...compactObj({ readOnly: r.read_only === true ? true : undefined }), models, efforts }
}

export function parseWorkspaces(result: Readonly<Record<string, unknown>>): readonly WorkspaceView[] {
  return mapFiltered(result.workspaces, parseWorkspace)
}

function agentCounts(row: Readonly<Record<string, unknown>>): { readonly total: number; readonly active: number } {
  const counts = rec(row.agent_counts)
  if (num(counts.total) !== undefined) return { total: num(counts.total) ?? 0, active: num(counts.active) ?? 0 }
  const list = arr(row.subagent_snapshots ?? row.subagents)
  return { total: list.length, active: list.filter(a => ACTIVE_AGENT_STATES.has(String(rec(a).status))).length }
}

const goalOf = (value: unknown): string => {
  const g = rec(value)
  return str(g.objective) ?? str(g.summary) ?? (typeof value === 'string' ? value : '')
}

export function parseSummary(workspaceId: string, raw: unknown, now: string, previous?: TaskSummary): TaskSummary | undefined {
  const row = rec(raw)
  const id = str(row.id) ?? str(row.session_id)
  if (!id) return undefined
  const pending = arr(row.pending_interactions)
  const interactionIds = mapFiltered(pending, item => { const p = rec(item); return str(p.request_id) ?? str(p.id) })
  const count = num(row.pending_interaction_count) ?? Math.max(pending.length, interactionIds.length)
  const status = count > 0 ? 'needs_you' : taskStatusOf(row.status)
  return {
    workspaceId, id,
    title: str(row.title) ?? str(row.preview) ?? previous?.title ?? 'Untitled task',
    status, model: str(row.model) ?? '', goalSummary: goalOf(row.goal ?? row.goal_summary),
    pendingCount: count, interactionIds, agents: agentCounts(row),
    updatedAt: isoOr(row.updated_at, now), stale: row.stale === true, interrupted: row.interrupted === true,
    activity: previous?.status === 'working' && status === 'working' ? previous.activity : NO_ACTIVITY,
  }
}

export function parseSummaries(workspaceId: string, rows: readonly unknown[], now: string, previous: Readonly<Record<string, TaskSummary>> = {}): readonly TaskSummary[] {
  return mapFiltered(rows, row => {
    const id = str(rec(row).id) ?? str(rec(row).session_id)
    return parseSummary(workspaceId, row, now, id === undefined ? undefined : previous[`${workspaceId}\u001f${id}`])
  })
}

export function foldSummaryEvent(workspaceId: string, previous: TaskSummary | undefined, event: HubEvent): TaskSummary | undefined {
  const sessionId = event.session_id ?? str(event.payload.session_id)
  if (!sessionId) return previous
  const p = event.payload
  const base: TaskSummary = previous ?? {
    workspaceId, id: sessionId, title: 'Untitled task', status: 'unknown', model: '', goalSummary: '', pendingCount: 0,
    interactionIds: [], agents: { total: 0, active: 0 }, updatedAt: event.occurred_at, stale: false, interrupted: false, activity: NO_ACTIVITY,
  }
  if (previous && Date.parse(event.occurred_at) < Date.parse(previous.updatedAt)) return previous
  const next: TaskSummary = { ...base, updatedAt: event.occurred_at, stale: false, activity: activityAfter(event.type, p, base.activity, base.agents.active) }
  switch (event.type) {
    case 'turn_begin': return { ...next, status: 'working', interrupted: false }
    case 'turn_end': return { ...next, status: p.error !== undefined && p.error !== null && p.error !== false ? 'failed' : 'idle', pendingCount: 0, interactionIds: [], activity: NO_ACTIVITY }
    case 'turn_error': case 'error': return { ...next, status: 'failed', activity: NO_ACTIVITY }
    case 'session_title': return str(p.title) ? { ...next, title: str(p.title)! } : next
    case 'session_removed': case 'session_deleted': return undefined
    case 'approval_request': case 'permission_request': case 'question_request': {
      const rid = str(p.request_id) ?? str(p.id) ?? event.event_id
      if (next.interactionIds.includes(rid)) return next
      const ids = [...next.interactionIds, rid]
      return { ...next, interactionIds: ids, pendingCount: Math.max(next.pendingCount, ids.length), status: 'needs_you' }
    }
    case 'status_update': case 'session_updated': case 'session_summary': {
      const s = event.type === 'status_update' ? p : rec(p.session ?? p)
      return {
        ...next,
        ...compactObj({
          model: str(s.model),
          goalSummary: s.goal === undefined ? undefined : goalOf(s.goal),
          title: str(s.title),
          agents: s.subagent_snapshots !== undefined || s.agent_counts !== undefined ? agentCounts(s) : undefined,
          status: s.status !== undefined && event.type !== 'status_update' ? (next.pendingCount > 0 ? 'needs_you' : taskStatusOf(s.status)) : undefined,
        }),
      }
    }
    default: break
  }
  if (RESOLVING.has(event.type)) {
    const rid = str(p.request_id) ?? str(p.id)
    if (!rid) return next
    if (!next.interactionIds.includes(rid)) {
      if (next.interactionIds.length > 0 || next.pendingCount <= 0) return next
      const pendingCount = next.pendingCount - 1
      return { ...next, pendingCount, status: pendingCount > 0 ? 'needs_you' : next.status === 'needs_you' ? 'working' : next.status }
    }
    const ids = next.interactionIds.filter(i => i !== rid)
    const pendingCount = Math.max(ids.length, next.pendingCount - 1)
    return { ...next, interactionIds: ids, pendingCount, status: pendingCount > 0 ? 'needs_you' : 'working' }
  }
  return next
}

// ── presence ──────────────────────────────────────────────────────────

export interface PresenceEntry {
  readonly userId: string
  readonly name: string
  readonly deviceId: string
  readonly state: 'watching' | 'typing'
}

export function parsePresence(payload: Readonly<Record<string, unknown>>): { readonly workspaceId: string; readonly sessionId?: string; readonly entries: readonly PresenceEntry[] } | undefined {
  const workspaceId = str(payload.workspace_id)
  if (!workspaceId) return undefined
  const entries = mapFiltered<PresenceEntry>(payload.entries ?? payload.participants, raw => {
    const e = rec(raw)
    const userId = str(e.user_id) ?? str(e.principal_id)
    if (!userId || e.state === 'idle') return undefined
    return { userId, name: str(e.display_name) ?? str(e.name) ?? 'Someone', deviceId: str(e.device_id) ?? '', state: e.state === 'typing' ? 'typing' : 'watching' }
  })
  return { workspaceId, ...compactObj({ sessionId: str(payload.session_id) }), entries }
}

export function presenceChips(entries: readonly PresenceEntry[], selfUserId?: string): readonly PresenceChip[] {
  const byUser = new Map<string, { name: string; state: 'watching' | 'typing'; devices: Set<string> }>()
  for (const e of entries) {
    if (e.userId === selfUserId) continue
    const found = byUser.get(e.userId) ?? { name: e.name, state: 'watching' as const, devices: new Set<string>() }
    found.devices.add(e.deviceId)
    if (e.state === 'typing') found.state = 'typing'
    byUser.set(e.userId, found)
  }
  return [...byUser.entries()].map(([userId, v]) => ({ userId, name: v.name, state: v.state, devices: v.devices.size }))
}

// ── session snapshots and history ─────────────────────────────────────

export function asFoldInput(raw: unknown, index: number): FoldInput | undefined {
  const e = rec(raw)
  const type = str(e.type)
  if (!type) return undefined
  return { id: str(e.event_id) ?? str(e.id) ?? `h${index}`, type, payload: isRecord(e.payload) ? e.payload : {}, ...compactObj({ actor: asActor(e.actor) }) }
}

export function parseFoldInputs(value: unknown): readonly FoldInput[] {
  return mapFiltered(value, asFoldInput)
}

export function snapshotSessions(result: Readonly<Record<string, unknown>>, workspaceId: string): readonly unknown[] {
  for (const raw of arr(result.workspaces)) {
    const w = rec(raw)
    if (str(w.id) === workspaceId) return arr(w.sessions)
  }
  return []
}

export interface HistoryPage {
  readonly blocks: readonly Block[]
  readonly actionIds: readonly string[]
  readonly cursor?: string | number
  readonly hasMore: boolean
  readonly acp?: AcpStatus
  readonly todos?: readonly TodoItem[]
  readonly todosCallId?: string
}

const isPlaceholderPart = (part: unknown): boolean => { const { text } = rec(part); return typeof text === 'string' && isImageOmittedPlaceholder(text) }

/** The whole text of a stored message, without the stand-ins for its images. */
const messageText = (content: unknown): string => typeof content === 'string' ? content : mapFiltered(content, part => {
  const p = rec(part)
  return p.type === 'text' && typeof p.text === 'string' && p.text !== '' && !isPlaceholderPart(p) ? p.text : undefined
}).join('\n')

export function parseHistoryPage(result: Readonly<Record<string, unknown>>): HistoryPage {
  const history = rec(result.history)
  if (!Array.isArray(history.actions)) throw new Error('The Hub did not return a history page. Try opening this task again.')
  const blocks: Block[] = []
  const actionIds: string[] = []
  let todos: { readonly items: readonly TodoItem[]; readonly callId: string } | undefined
  for (const raw of arr(history.actions)) {
    const action = rec(raw)
    const base = str(action.id)
    if (!base) continue
    actionIds.push(base)
    let n = 0
    const identity = (): { id: string; historyActionId: string } => ({ id: `${base}:${n++}`, historyActionId: base })
    for (const item of arr(action.thinking)) {
      const text = typeof item === 'string' ? item : str(rec(item).text) ?? str(rec(item).think)
      if (text?.trim()) blocks.push({ kind: 'thinking', ...identity(), text, streaming: false })
    }
    const executions = new Map<string, Readonly<Record<string, unknown>>>()
    const results = new Map<string, Readonly<Record<string, unknown>>>()
    const calls = new Map<string, Readonly<Record<string, unknown>>>()
    for (const rawExec of arr(action.executions)) {
      const exec = rec(rawExec)
      executions.set(str(exec.toolCallId) ?? str(exec.tool_call_id) ?? `${base}:execution:${executions.size}`, exec)
    }
    for (const rawMessage of arr(action.messages)) {
      const message = rec(rawMessage)
      if (message.role === 'tool') { const id = str(message.tool_call_id); if (id) results.set(id, message); continue }
      const { text, images, imageUrls } = userInputOf(message.content)
      if (message.role === 'user') {
        const content = Array.isArray(message.content) ? message.content.filter(part => !isPlaceholderPart(part)) : message.content
        const shown = messageText(transcriptContent({ ...message, content })), kind = userMessageKind(message.origin, shown)
        if (message.xerxes_compaction_summary === true) blocks.push({ kind: 'notice', ...identity(), text: 'Earlier messages were summarized', error: false })
        else if (kind === 'note' && shown.trim()) blocks.push({ kind: 'notice', ...identity(), text: formatInternalWakeNotice(shown), error: false })
        else if (kind === 'person' && (shown.trim() || images > 0)) blocks.push({ kind: 'user', ...identity(), text: shown, images, ...compactObj({ imageUrls: imageUrls.length > 0 ? imageUrls : undefined }), steer: false })
      } else if (message.role === 'assistant' && text) {
        blocks.push({ kind: 'assistant', ...identity(), text: messageText(message.content), streaming: false })
      }
      for (const rawCall of arr(message.tool_calls)) {
        const call = rec(rawCall)
        const id = str(call.id)
        if (id) calls.set(id, rec(call.function))
      }
    }
    for (const id of new Set([...calls.keys(), ...executions.keys()])) {
      const call = calls.get(id) ?? {}
      const exec = executions.get(id) ?? {}
      const res = results.get(id)
      const out = exec.result ?? exec.output ?? exec.error ?? res?.content
      const failed = exec.is_error === true || res?.is_error === true || exec.error != null || exec.permitted === false || exec.status === 'error' || (typeof out === 'string' && out.startsWith('Tool execution failed:'))
      const name = str(call.name) ?? str(exec.name) ?? str(exec.toolName) ?? str(exec.tool_name) ?? 'tool'
      const rawArgs = call.arguments ?? exec.arguments ?? exec.args ?? exec.inputs ?? exec.input
      blocks.push({
        kind: 'tool', ...identity(), callId: id, name, summary: toolSummary(rawArgs),
        state: failed ? 'error' : out !== undefined || executions.has(id) ? 'done' : 'working',
        ...toolDetails(name, rawArgs),
        ...compactObj({ output: toolOutput(out), durationMs: num(exec.duration_ms) ?? num(exec.durationMs) }),
      })
      const listed = todosOf(name, rawArgs)
      if (listed) todos = { items: listed, callId: id }
    }
  }
  const before = history.before
  const cursor = typeof before === 'string' && before.length > 0 ? before : num(before)
  const rawAcp = rec(result.acp)
  const acpAgentId = str(rawAcp.agent_id)
  const acp: AcpStatus | undefined = acpAgentId && acpAgentId !== 'xerxes' ? { agentId: acpAgentId, name: str(rawAcp.name) ?? acpAgentId, connected: rawAcp.connected === true } : undefined
  return {
    blocks, actionIds, hasMore: history.has_more === true && cursor !== undefined,
    ...compactObj({ cursor, acp, todos: todos?.items, todosCallId: todos?.callId }),
  }
}

// ── supervisor ────────────────────────────────────────────────────────

/** Stored as the message text when the owner sends only attachments. */
export const ATTACHMENT_ONLY_TEXT = 'See the attached media.'
export interface SupervisorAttachment {
  readonly id: string
  readonly kind: 'image' | 'video'
  readonly name: string
}

export interface SupervisorMessage {
  readonly attachments?: readonly SupervisorAttachment[]
  readonly id: string
  readonly role: 'user' | 'xerxes' | 'system'
  readonly text: string
  readonly at: string
  readonly author?: string
  readonly source: 'text' | 'voice'
  readonly threadId?: string
  readonly causalMessageId?: string
  readonly origin?: 'wake'
}

export type ConfirmationState = 'pending' | 'confirming' | 'confirmed' | 'cancelled' | 'expired' | 'failed'

/** Server-authored detail for a typed risk card (never model prose). */
export type RiskPreview =
  | {
    readonly kind: 'app_update'
    readonly from: { readonly version: string; readonly build: string }; readonly to: { readonly version: string; readonly build: string }
    readonly impact: readonly string[]; readonly rollback: string
    readonly trust: { readonly signer?: string; readonly sameIdentity: boolean; readonly signatureValid: boolean; readonly gatekeeper: string; readonly quarantined: boolean }
  }
  | { readonly kind: 'computer_use'; readonly app: string; readonly action: string; readonly detail: string }

const versionPair = (v: unknown): { readonly version: string; readonly build: string } | undefined => {
  const r = rec(v), version = str(r.version), build = str(r.build)
  return version && build && /^[a-f0-9]{8,64}$/.test(build) ? { version: clip(version, 40), build } : undefined
}

export function parseRiskPreview(raw: unknown): RiskPreview | undefined {
  const r = rec(raw)
  if (r.ok !== true) return undefined
  if (r.kind === 'app_update') {
    const u = rec(r.update), t = rec(u.trust), from = versionPair(u.from), to = versionPair(u.to), rollback = str(u.rollback)
    if (!from || !to || !rollback || typeof t.same_identity !== 'boolean' || typeof t.signature_valid !== 'boolean') return undefined
    const signer = str(t.signer)
    return {
      kind: 'app_update', from, to, rollback: clip(rollback, 400),
      impact: mapFiltered(u.impact, i => (typeof i === 'string' ? clip(i, 300) : undefined)).slice(0, 6),
      trust: { ...(signer ? { signer: clip(signer, 120) } : {}), sameIdentity: t.same_identity, signatureValid: t.signature_valid, gatekeeper: str(t.gatekeeper) ?? 'unknown', quarantined: t.quarantined === true },
    }
  }
  if (r.kind === 'computer_use') {
    const c = rec(r.computer_use), step = rec(c.step), app = str(c.app), action = str(step.action)
    if (!app || !action) return undefined
    const detail = action === 'observe' ? 'Read the accessibility text of its front window (no screenshot)'
      : action === 'click' ? `Click element ${String(step.element)}`
        : action === 'type' ? `Type ${JSON.stringify(clip(str(step.text) ?? '', 200))} into element ${String(step.element)}`
          : action === 'key' ? `Press ${clip(str(step.key) ?? '', 40)}`
            : action === 'scroll' ? `Scroll element ${String(step.element)} by ${String(step.dx)}, ${String(step.dy)}` : ''
    return detail ? { kind: 'computer_use', app: clip(app, 64), action, detail } : undefined
  }
  return undefined
}

export interface SupervisorConfirmation {
  readonly runPreview?: { readonly text: string; readonly kind: 'script' | 'argv'; readonly cwd?: string }
  readonly riskPreview?: RiskPreview
  readonly id: string
  readonly tool: string
  readonly summary: string
  readonly targets: readonly string[]
  readonly requestedBy?: string
  readonly expiresAt?: string
  readonly state: ConfirmationState
  readonly message?: string
  readonly auto?: boolean
  readonly confirmedBy?: string
  readonly createdAt?: string
  /** The whole request, when the summary may be shortened. */
  readonly detail?: string
  /** The whole request has not arrived yet, so it cannot be confirmed. */
  readonly needsDetail?: true
  /** Only Xerxes on the owner's computer can confirm this one. */
  readonly localOnly?: true
  /** The answer that did not go through, so trying again repeats it. */
  readonly failedDecision?: 'confirm' | 'cancel'
}

export function parseSupervisorMessage(raw: unknown): SupervisorMessage | undefined {
  const m = rec(raw)
  const id = str(m.id) ?? str(m.message_id)
  if (!id || typeof m.text !== 'string') return undefined
  const role = m.role === 'user' || m.role === 'system' ? m.role : 'xerxes'
  const actor = asActor(m.actor)
  return {
    id, role, text: clip(role === 'system' && /^xerxes stopped: it could not reach its model/i.test(m.text)
      ? m.text.replace(/did not answer within Infinity seconds(?:; raise XERXES_HUB_MODEL_TIMEOUT_MS or choose a faster model)?/, 'timed out')
      : m.text, 8000),
    at: isoOr(m.at ?? m.occurred_at ?? m.created_at ?? m.createdAt, EPOCH_ISO),
    source: m.source === 'voice' ? 'voice' : 'text',
    ...compactObj({
      origin: m.origin === 'wake' ? ('wake' as const) : undefined,
      threadId: str(m.thread_id),
      causalMessageId: str(m.causal_message_id),
      author: actor?.display_name ?? str(m.author),
    }),
  }
}

export type SupervisorStepState = 'running' | 'done' | 'error'

export interface SupervisorStep {
  readonly id: string
  readonly turnId: string
  readonly kind: 'say' | 'tool'
  readonly text: string
  readonly tool?: string
  readonly state: SupervisorStepState
  readonly at: string
}

export function parseSupervisorStep(raw: unknown): SupervisorStep | undefined {
  const s = rec(raw)
  const id = str(s.id)
  const turnId = str(s.turn_id)
  const text = typeof s.text === 'string' ? s.text.trim() : ''
  const kind = s.kind === 'say' || s.kind === 'tool' ? s.kind : undefined
  if (!id || !turnId || !text || !kind) return undefined
  return {
    id, turnId, kind, text: clip(text, 400),
    state: oneOf<SupervisorStepState>(s.state, LIVE_STEP_STATES, 'done'),
    at: isoOr(s.at ?? s.created_at ?? s.createdAt, EPOCH_ISO),
    ...compactObj({ tool: str(s.tool) }),
  }
}

export function parseWorkingSince(working: unknown, since: unknown): number | null {
  return working === true && typeof since === 'number' && Number.isSafeInteger(since) && since > 0 ? since : null
}

export function parseConfirmation(raw: unknown): SupervisorConfirmation | undefined {
  const c = rec(raw)
  const id = str(c.id) ?? str(c.confirmation_id)
  if (!id) return undefined
  const actor = rec(c.actor)
  return {
    id,
    tool: str(c.tool) ?? str(c.action) ?? 'action',
    summary: str(c.summary) ?? str(c.description) ?? 'Xerxes proposes an action.',
    targets: mapFiltered(c.targets, t => (typeof t === 'string' ? t : str(rec(t).label))),
    state: oneOf<ConfirmationState>(c.state, CONFIRMATION_STATES, 'pending'),
    ...compactObj({
      createdAt: isoOr(c.created_at ?? c.createdAt, '') || undefined,
      auto: c.auto === true ? true : undefined,
      confirmedBy: str(c.confirmed_by) ?? str(actor.confirmed_by),
      requestedBy: str(c.requested_by) ?? str(actor.requested_by),
      expiresAt: isoOr(c.expires_at, '') || undefined,
      message: str(c.message),
      detail: typeof c.detail === 'string' && c.detail !== '' ? c.detail : undefined,
      needsDetail: c.needs_detail === true ? (true as const) : undefined,
      localOnly: c.local_only === true ? (true as const) : undefined,
    }),
  }
}

// ── autopilot & watch (strict) ────────────────────────────────────────

function parseAutopilotPerson(value: unknown): AutopilotPerson | null | undefined {
  if (value === null) return null
  if (!isPlainObject(value)) return undefined
  const id = str(value.id)
  const name = str(value.name)
  return id && name ? { id, name } : undefined
}

export function parseAutopilotRow(raw: unknown): AutopilotRow | undefined {
  if (!isPlainObject(raw)) return undefined
  const workspaceId = str(raw.workspace_id)
  if (!workspaceId || typeof raw.label !== 'string' || typeof raw.enabled !== 'boolean' || typeof raw.active !== 'boolean' || typeof raw.instruction !== 'string') return undefined
  const expiresAt = isoOrNull(raw.expires_at)
  const updatedAt = isoOrNull(raw.updated_at)
  const enabledBy = parseAutopilotPerson(raw.enabled_by)
  if (expiresAt === undefined || updatedAt === undefined || enabledBy === undefined) return undefined
  if (raw.mode !== undefined && raw.mode !== 'auto' && raw.mode !== 'observe') return undefined
  return {
    workspaceId, label: raw.label || workspaceId, enabled: raw.enabled, instruction: raw.instruction,
    expiresAt, enabledBy, updatedAt, active: raw.active, mode: raw.mode === 'observe' ? 'observe' : 'auto',
    ...compactObj({ viaAll: raw.via_all === true ? (true as const) : undefined }),
  }
}

export function parseAutopilotView(raw: unknown): AutopilotView | undefined {
  if (!isPlainObject(raw) || typeof raw.can_edit !== 'boolean' || !Array.isArray(raw.workspaces)) return undefined
  const rows: AutopilotRow[] = []
  const seen = new Set<string>()
  for (const item of raw.workspaces) {
    const row = parseAutopilotRow(item)
    if (!row || seen.has(row.workspaceId)) return undefined
    seen.add(row.workspaceId)
    rows.push(row)
  }
  if (raw.all === undefined) return { canEdit: raw.can_edit, workspaces: rows }
  const all = parseAutopilotRow(raw.all)
  return all ? { canEdit: raw.can_edit, workspaces: rows, all } : undefined
}

function parseWatchTests(raw: unknown): WatchTests | undefined {
  if (!isPlainObject(raw)) return undefined
  const runs = nonNegNum(raw.runs), passed = nonNegNum(raw.passed), failed = nonNegNum(raw.failed)
  if (runs === undefined || passed === undefined || failed === undefined) return undefined
  if (raw.last !== null && raw.last !== 'pass' && raw.last !== 'fail') return undefined
  if (!Array.isArray(raw.last_failing) || !raw.last_failing.every((name): name is string => typeof name === 'string')) return undefined
  return { runs, passed, failed, last: raw.last, lastFailing: raw.last_failing }
}

function parseWatchAnomaly(raw: unknown): WatchAnomaly | undefined {
  if (!isPlainObject(raw)) return undefined
  const kind = oneOfOrUndefined<WatchAnomalyKind>(raw.kind, WATCH_ANOMALY_KINDS)
  const since = isoOrNull(raw.since)
  return kind && typeof since === 'string' && typeof raw.detail === 'string' ? { kind, since, detail: raw.detail } : undefined
}

function parseWatchStats(raw: unknown): WatchStats | undefined {
  if (!isPlainObject(raw)) return undefined
  const since = isoOrNull(raw.since), lastActivityAt = isoOrNull(raw.last_activity_at)
  if (typeof since !== 'string' || lastActivityAt === undefined || typeof raw.status !== 'string' || typeof raw.summary_line !== 'string') return undefined
  const turns = nonNegNum(raw.turns), toolCalls = nonNegNum(raw.tool_calls), toolFailures = nonNegNum(raw.tool_failures)
  const errors = nonNegNum(raw.errors), edits = nonNegNum(raw.edits), filesTouched = nonNegNum(raw.files_touched)
  const tests = parseWatchTests(raw.tests)
  const contextTokens = countOrNull(raw.context_tokens), maxContext = countOrNull(raw.max_context), totalTokens = countOrNull(raw.total_tokens)
  if (turns === undefined || toolCalls === undefined || toolFailures === undefined || errors === undefined || edits === undefined || filesTouched === undefined || !tests || contextTokens === undefined || maxContext === undefined || totalTokens === undefined) return undefined
  let repeatedCall: WatchStats['repeatedCall'] = null
  if (raw.repeated_call !== null) {
    if (!isPlainObject(raw.repeated_call)) return undefined
    const repeats = nonNegNum(raw.repeated_call.count)
    if (typeof raw.repeated_call.name !== 'string' || repeats === undefined) return undefined
    repeatedCall = { name: raw.repeated_call.name, count: repeats }
  }
  if (!isPlainObject(raw.agents) || !Array.isArray(raw.anomalies) || !isPlainObject(raw.reviews)) return undefined
  const running = nonNegNum(raw.agents.running), total = nonNegNum(raw.agents.total)
  const wakesThisHour = nonNegNum(raw.reviews.wakes_this_hour), lastWakeAt = isoOrNull(raw.reviews.last_wake_at)
  if (running === undefined || total === undefined || wakesThisHour === undefined || lastWakeAt === undefined) return undefined
  const anomalies: WatchAnomaly[] = []
  for (const item of raw.anomalies) {
    const anomaly = parseWatchAnomaly(item)
    if (!anomaly) return undefined
    anomalies.push(anomaly)
  }
  return {
    since, lastActivityAt, status: raw.status, turns, toolCalls, toolFailures, errors, edits, filesTouched, tests,
    repeatedCall, contextTokens, maxContext, totalTokens, agents: { running, total }, anomalies,
    reviews: { wakesThisHour, lastWakeAt }, summaryLine: raw.summary_line,
  }
}

export function parseWatchRow(raw: unknown): WatchRow | undefined {
  if (!isPlainObject(raw)) return undefined
  const workspaceId = str(raw.workspace_id), taskId = str(raw.task_id)
  if (!workspaceId || !taskId || typeof raw.title !== 'string' || typeof raw.workspace_label !== 'string' || typeof raw.enabled !== 'boolean' || typeof raw.active !== 'boolean') return undefined
  const interval = raw.review_interval_minutes
  if (interval !== null && !(typeof interval === 'number' && Number.isInteger(interval) && interval > 0)) return undefined
  const expiresAt = isoOrNull(raw.expires_at), updatedAt = isoOrNull(raw.updated_at), enabledBy = parseAutopilotPerson(raw.enabled_by)
  if (expiresAt === undefined || updatedAt === undefined || enabledBy === undefined) return undefined
  const stats = raw.stats === null ? null : parseWatchStats(raw.stats)
  if (stats === undefined) return undefined
  return {
    workspaceId, taskId, title: raw.title || taskId, workspaceLabel: raw.workspace_label || workspaceId,
    enabled: raw.enabled, active: raw.active, reviewIntervalMinutes: interval, expiresAt, enabledBy, updatedAt, stats,
  }
}

export function parseWatchView(raw: unknown): WatchView | undefined {
  if (!isPlainObject(raw) || typeof raw.can_edit !== 'boolean' || !Array.isArray(raw.watches)) return undefined
  const rows: WatchRow[] = []
  const seen = new Set<string>()
  for (const item of raw.watches) {
    const row = parseWatchRow(item)
    if (!row) return undefined
    const k = `${row.workspaceId}\u001f${row.taskId}`
    if (seen.has(k)) return undefined
    seen.add(k)
    rows.push(row)
  }
  return { canEdit: raw.can_edit, watches: rows }
}

// ── machines & supervisor config ──────────────────────────────────────

export function parseMachine(raw: unknown): MachineView | undefined {
  const m = rec(raw)
  const id = str(m.id) ?? str(m.machine_id)
  if (!id) return undefined
  return {
    id, label: str(m.label) ?? id, health: oneOf<WorkspaceHealth>(m.health, HEALTH, 'stale'),
    readOnly: m.read_only === true, modelsSupported: m.models_supported === true,
    workspaceIds: arr(m.workspace_ids).filter((w): w is string => typeof w === 'string' && w.length > 0),
  }
}

export function parseMachines(result: Readonly<Record<string, unknown>>): readonly MachineView[] {
  return dedupeBy(mapFiltered(result.machines, parseMachine), m => m.id)
}

function parseChoice(raw: unknown): SupervisorChoice | undefined {
  const c = rec(raw)
  const machineId = str(c.machine_id), profile = str(c.profile), model = str(c.model)
  return machineId && profile && model ? { machineId, machineLabel: str(c.machine_label) ?? machineId, profile, model, effort: str(c.effort) ?? null } : undefined
}

export function parseSupervisorConfig(raw: unknown): SupervisorConfigView {
  const r = rec(raw)
  return {
    status: oneOf<SupervisorConfigStatus>(r.status, CONFIG_STATUSES, 'invalid'),
    canEdit: r.can_edit === true,
    ...compactObj({ config: parseChoice(r.config), message: str(r.message) }),
  }
}

export function parseSupervisorOptions(result: Readonly<Record<string, unknown>>): SupervisorOptions | undefined {
  const machineId = str(result.machine_id)
  if (!machineId) return undefined
  const profiles = dedupeBy(mapFiltered<ProfileOption>(result.profiles, item => {
    const p = rec(item), name = str(p.name)
    return name ? { name, label: str(p.label) ?? name, provider: str(p.provider) ?? '', defaultModel: str(p.default_model) ?? '' } : undefined
  }), p => p.name)
  const models = dedupeBy(mapFiltered<ModelOption>(result.models, item => {
    const m = rec(item), id = str(m.id)
    return id ? { id, label: str(m.label) ?? id } : undefined
  }), m => m.id)
  const efforts = dedupeBy(mapFiltered<EffortOption>(result.efforts, item => {
    const e = typeof item === 'string' ? { effort: item } : rec(item)
    const effort = str(e.effort)
    return effort ? { effort, ...compactObj({ description: str((e as Readonly<Record<string, unknown>>).description) }) } : undefined
  }), e => e.effort)
  return {
    machineId, profiles, models, efforts, defaultEffort: str(result.default_effort) ?? null,
    ...compactObj({ profile: str(result.profile), model: str(result.model) }),
  }
}

// ── subagents ─────────────────────────────────────────────────────────

export function parseAgentRow(raw: unknown): AgentRow | undefined {
  const row = rec(raw)
  const id = str(row.id) ?? str(row.agent_id)
  if (!id) return undefined
  const name = str(row.name) ?? str(row.agent_name) ?? id
  const toolCalls = num(row.tool_calls), summary = str(row.summary), error = str(row.error)
  return {
    id, name: clip(name, 200), title: clip(str(row.title) ?? name, 300), status: str(row.status) ?? 'unknown',
    ...compactObj({
      model: str(row.model), startedAt: str(row.started_at), updatedAt: str(row.updated_at),
      toolCalls: toolCalls === undefined ? undefined : Math.max(0, Math.floor(toolCalls)),
      summary: summary ? clip(summary, 4000) : undefined,
      error: error ? clip(error, 4000) : undefined,
    }),
  }
}

export function parseAgentList(result: Readonly<Record<string, unknown>>): readonly AgentRow[] | undefined {
  return Array.isArray(result.agents) ? mapFiltered(result.agents, parseAgentRow, AGENT_LIST_LIMIT) : undefined
}

export function parseAgentStep(raw: unknown): AgentStep | undefined {
  const step = rec(raw)
  const kind = oneOfOrUndefined<AgentStep['kind']>(step.kind, STEP_KINDS)
  if (!kind) return undefined
  const text = typeof step.text === 'string' ? step.text : undefined
  const name = str(step.name)
  const args = typeof step.args === 'string' ? step.args : step.args === undefined ? undefined : JSON.stringify(step.args, null, 2)
  const output = typeof step.output === 'string' ? step.output : step.output === undefined ? undefined : JSON.stringify(step.output)
  if (kind === 'tool' ? name === undefined && args === undefined : text === undefined || text === '') return undefined
  return {
    kind,
    ...compactObj({
      text: text !== undefined ? clip(text, 8000) : undefined,
      name,
      args: args ? clip(args, 8000) : undefined,
      output: output ? clip(output, 16000) : undefined,
      state: oneOfOrUndefined<NonNullable<AgentStep['state']>>(step.state, STEP_STATES),
    }),
  }
}

export function parseAgentDetail(result: Readonly<Record<string, unknown>>): { readonly agent: AgentRow; readonly steps: readonly AgentStep[]; readonly truncated: boolean } | undefined {
  const agent = parseAgentRow(result.agent)
  if (!agent) return undefined
  const steps = mapFiltered(result.steps, parseAgentStep, AGENT_STEP_LIMIT)
  return { agent, steps, truncated: result.truncated === true || arr(result.steps).length > AGENT_STEP_LIMIT }
}

export function parseTaskOptions(result: Readonly<Record<string, unknown>>): TaskOptions {
  const models = mapFiltered<ModelChoice>(result.models, item => {
    const m = rec(item), model = str(m.model) ?? str(m.id)
    return model ? { profile: str(m.profile) ?? str(m.provider_profile) ?? 'default', model, label: str(m.label) ?? str(m.name) ?? model } : undefined
  })
  const efforts = mapFiltered<EffortOption>(result.efforts, item => {
    if (typeof item === 'string' && item) return { effort: item, label: item }
    const e = rec(item), effort = str(e.effort) ?? str(e.id)
    return effort ? { effort, ...compactObj({ label: str(e.label) ?? str(e.name), description: str(e.description) }) } : undefined
  })
  const modes = mapFiltered<ModeOption>(result.modes, item => {
    const m = rec(item), id = str(m.id)
    return id ? { id, label: str(m.label) ?? str(m.name) ?? id, ...compactObj({ description: str(m.description) }) } : undefined
  })
  const eff = rec(result.effective), acpRaw = rec(result.acp), acpAgentId = str(acpRaw.agent_id)
  return {
    models, efforts, modes,
    ...compactObj({ effortNote: str(result.effort_note) }),
    effective: compactObj({
      model: str(eff.model), effort: str(eff.effort), mode: str(eff.mode),
      planMode: typeof eff.plan_mode === 'boolean' ? eff.plan_mode : undefined,
      goal: typeof eff.goal === 'string' ? eff.goal : undefined, title: str(eff.title),
    }),
    ...compactObj({
      acp: acpAgentId ? {
        agentId: acpAgentId, name: str(acpRaw.name) ?? acpAgentId, connected: acpRaw.connected === true,
        ...compactObj({ currentModel: str(acpRaw.current_model), currentMode: str(acpRaw.current_mode), thoughtLevel: str(acpRaw.thought_level) }),
      } : undefined,
    }),
  }
}

export function parseWorkspaceDiff(result: Readonly<Record<string, unknown>>): WorkspaceDiffResult {
  if (result.kind === 'clean') return { kind: 'clean' }
  if (result.kind === 'error') return { kind: 'error', message: str(result.message) ?? 'Could not read workspace changes.' }
  const raw = rec(result.diff)
  const lines = mapFiltered<WorkspaceDiffLine>(raw.lines, item => {
    const row = rec(item), kind = oneOfOrUndefined<WorkspaceDiffLineKind>(row.kind, DIFF_LINE_KINDS)
    return kind && typeof row.text === 'string' ? { kind, text: row.text, ...compactObj({ oldLine: num(row.oldLine), newLine: num(row.newLine) }) } : undefined
  })
  return {
    kind: 'ok',
    diff: {
      files: num(raw.files) ?? 0, insertions: num(raw.insertions) ?? 0, deletions: num(raw.deletions) ?? 0,
      lines, truncated: raw.truncated === true,
      untracked: arr(raw.untracked).filter((item): item is string => typeof item === 'string'),
      untrackedTruncated: raw.untracked_truncated === true || raw.untrackedTruncated === true,
    },
  }
}

export type { TaskActivity }
