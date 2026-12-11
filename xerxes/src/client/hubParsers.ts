// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord, type HubEvent, type WorkspaceHealth } from '../hub/protocol.js'
import { asActor } from './hubConnection.js'
import type {
  AutopilotPerson, AutopilotRow, AutopilotView, EffortOption, MachineView, ModeOption, ModelChoice, ModelOption, PresenceChip, ProfileOption, SupervisorChoice, SupervisorConfigStatus, SupervisorConfigView,
  SupervisorOptions, TaskOptions, TaskSummary, WatchAnomaly, WatchAnomalyKind, WatchRow, WatchStats, WatchTests, WatchView, WorkspaceDiffLine, WorkspaceDiffLineKind, WorkspaceDiffResult, WorkspaceView,
} from './hubTypes.js'
import { arr, clip, isoOr, num, rec, str } from './parse.js'
import { isImageOmittedPlaceholder, todosOf, toolDetails, toolOutput, toolSummary, userInputOf, withoutTurnContext, type AcpStatus, type Block, type FoldInput } from './sessionFold.js'
import { NO_ACTIVITY, activityAfter, taskStatusOf, type AgentRow, type AgentStep, type TaskActivity, type TodoItem } from './taskTypes.js'

/**
 * Tolerant readers for Hub payloads. Every reader drops what it cannot
 * understand instead of guessing; none of them throws. Browser-safe.
 */

const HEALTH: ReadonlySet<string> = new Set<WorkspaceHealth>(['online', 'connecting', 'stale', 'offline', 'needs_operator'])

export function parseWorkspace(raw: unknown): WorkspaceView | undefined {
  const r = rec(raw)
  const id = str(r.workspace_id) ?? str(r.id)
  if (!id) return undefined
  const health = typeof r.health === 'string' && HEALTH.has(r.health) ? (r.health as WorkspaceHealth) : 'stale'
  const caps = rec(r.capabilities)
  const models: ModelChoice[] = []
  for (const item of [...arr(r.models), ...arr(caps.models)]) {
    const m = rec(item)
    const model = str(m.model)
    const profile = str(m.profile) ?? str(m.provider_profile)
    if (model && profile) models.push({ profile, model, label: str(m.label) ?? model })
  }
  const efforts = [...arr(r.efforts), ...arr(caps.efforts)].filter((e): e is string => typeof e === 'string')
  return { id, label: str(r.label) ?? str(r.name) ?? id, health, ...(r.read_only === true ? { readOnly: true } : {}), models, efforts: [...new Set(efforts)] }
}

export function parseWorkspaces(result: Readonly<Record<string, unknown>>): readonly WorkspaceView[] {
  return arr(result.workspaces).flatMap(item => {
    const w = parseWorkspace(item)
    return w ? [w] : []
  })
}

function agentCounts(row: Readonly<Record<string, unknown>>): { readonly total: number; readonly active: number } {
  const counts = rec(row.agent_counts)
  if (num(counts.total) !== undefined) return { total: num(counts.total) ?? 0, active: num(counts.active) ?? 0 }
  const list = arr(row.subagent_snapshots ?? row.subagents)
  return { total: list.length, active: list.filter(a => ['running', 'queued', 'working'].includes(String(rec(a).status))).length }
}

function goalOf(value: unknown): string {
  const g = rec(value)
  return str(g.objective) ?? str(g.summary) ?? (typeof value === 'string' ? value : '')
}

/** One session summary row from a snapshot. */
export function parseSummary(workspaceId: string, raw: unknown, now: string, previous?: TaskSummary): TaskSummary | undefined {
  const row = rec(raw)
  const id = str(row.id) ?? str(row.session_id)
  if (!id) return undefined
  const pending = arr(row.pending_interactions)
  const interactionIds = pending.flatMap(item => {
    const p = rec(item)
    const pid = str(p.request_id) ?? str(p.id)
    return pid ? [pid] : []
  })
  const count = num(row.pending_interaction_count) ?? Math.max(pending.length, interactionIds.length)
  const status = count > 0 ? 'needs_you' : taskStatusOf(row.status)
  return {
    workspaceId,
    id,
    title: str(row.title) ?? str(row.preview) ?? previous?.title ?? 'Untitled task',
    status,
    model: str(row.model) ?? '',
    goalSummary: goalOf(row.goal ?? row.goal_summary),
    pendingCount: count,
    interactionIds,
    agents: agentCounts(row),
    updatedAt: isoOr(row.updated_at, now),
    stale: row.stale === true,
    interrupted: row.interrupted === true,
    activity: previous && previous.status === 'working' && status === 'working' ? previous.activity : NO_ACTIVITY,
  }
}

export function parseSummaries(workspaceId: string, rows: readonly unknown[], now: string, previous: Readonly<Record<string, TaskSummary>> = {}): readonly TaskSummary[] {
  return rows.flatMap(row => {
    const id = str(rec(row).id) ?? str(rec(row).session_id)
    const s = parseSummary(workspaceId, row, now, id === undefined ? undefined : previous[`${workspaceId}\u001f${id}`])
    return s ? [s] : []
  })
}

const RESOLVING: ReadonlySet<string> = new Set([
  'permission_resolved', 'question_resolved', 'interaction_resolved', 'permission_response', 'approval_response', 'question_response',
])

/** Fold one daemon-vocabulary event into a task summary. Idempotent per interaction id. */
export function foldSummaryEvent(workspaceId: string, previous: TaskSummary | undefined, event: HubEvent): TaskSummary | undefined {
  const sessionId = event.session_id ?? str(event.payload.session_id)
  if (!sessionId) return previous
  const p = event.payload
  const base: TaskSummary = previous ?? {
    workspaceId, id: sessionId, title: 'Untitled task', status: 'unknown', model: '', goalSummary: '', pendingCount: 0,
    interactionIds: [], agents: { total: 0, active: 0 }, updatedAt: event.occurred_at, stale: false, interrupted: false, activity: NO_ACTIVITY,
  }
  if (previous && Date.parse(event.occurred_at) < Date.parse(previous.updatedAt)) return previous
  let next: TaskSummary = { ...base, updatedAt: event.occurred_at, stale: false, activity: activityAfter(event.type, p, base.activity, base.agents.active) }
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
      const model = str(s.model)
      const goal = s.goal === undefined ? undefined : goalOf(s.goal)
      const title = str(s.title)
      next = {
        ...next,
        ...(model ? { model } : {}),
        ...(goal !== undefined ? { goalSummary: goal } : {}),
        ...(title ? { title } : {}),
        ...(s.subagent_snapshots !== undefined || s.agent_counts !== undefined ? { agents: agentCounts(s) } : {}),
        ...(s.status !== undefined && event.type !== 'status_update' ? { status: next.pendingCount > 0 ? 'needs_you' : taskStatusOf(s.status) } : {}),
      }
      return next
    }
    default:
      break
  }
  if (RESOLVING.has(event.type)) {
    const rid = str(p.request_id) ?? str(p.id)
    if (!rid) return next
    if (!next.interactionIds.includes(rid)) {
      // A snapshot gave only a count (no ids): the Hub's reducer decrements it the same way.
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
  const sessionId = str(payload.session_id)
  const entries = arr(payload.entries ?? payload.participants).flatMap((raw): PresenceEntry[] => {
    const e = rec(raw)
    const userId = str(e.user_id) ?? str(e.principal_id)
    // Someone who left the task reports `idle`: they are no longer there.
    if (!userId || e.state === 'idle') return []
    return [{ userId, name: str(e.display_name) ?? str(e.name) ?? 'Someone', deviceId: str(e.device_id) ?? '', state: e.state === 'typing' ? 'typing' : 'watching' }]
  })
  return { workspaceId, ...(sessionId ? { sessionId } : {}), entries }
}

/** Several devices of one person collapse into one chip; the person's own entry is dropped. */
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
  const actor = asActor(e.actor)
  return { id: str(e.event_id) ?? str(e.id) ?? `h${index}`, type, payload: isRecord(e.payload) ? e.payload : {}, ...(actor ? { actor } : {}) }
}

export function parseFoldInputs(value: unknown): readonly FoldInput[] {
  return arr(value).flatMap((raw, index) => {
    const input = asFoldInput(raw, index)
    return input ? [input] : []
  })
}

/** Session rows of one workspace out of a `hub.snapshot` result (`workspaces[].sessions[]`). */
export function snapshotSessions(result: Readonly<Record<string, unknown>>, workspaceId: string): readonly unknown[] {
  for (const raw of arr(result.workspaces)) {
    const w = rec(raw)
    if (str(w.id) === workspaceId) return arr(w.sessions)
  }
  return []
}

function partsText(content: unknown): { readonly text: string; readonly images: number; readonly imageUrls: readonly string[] } {
  return userInputOf(content)
}

/**
 * One page of `hub.history`: the daemon's chronological "actions"
 * (`{id, messages, executions, thinking}`) turned into display blocks. A
 * malformed action is skipped, never guessed at.
 */
export interface HistoryPage {
  readonly blocks: readonly Block[]
  readonly actionIds: readonly string[]
  readonly cursor?: string | number
  readonly hasMore: boolean
  /** External ACP binding status for this session, when pinned to Antigravity / Claude Code / Codex / custom ACP. */
  readonly acp?: AcpStatus
  /** The newest todo list set by a TodoWriteTool / todo_write call on this page. */
  readonly todos?: readonly TodoItem[]
  readonly todosCallId?: string
}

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
      if (text && text.trim()) blocks.push({ kind: 'thinking', ...identity(), text, streaming: false })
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
      if (message.role === 'tool') {
        const id = str(message.tool_call_id)
        if (id) results.set(id, message)
        continue
      }
      const { text, images, imageUrls } = partsText(message.content)
      // History is already frame-bounded; unlike the live preview, conversation text is not clipped.
      const fullText = typeof message.content === 'string' ? message.content : arr(message.content).flatMap(part => {
        const p = rec(part)
        return p.type === 'text' && typeof p.text === 'string' && !isImageOmittedPlaceholder(p.text) ? [p.text] : []
      }).join('\n')
      if (message.role === 'user') {
        blocks.push({
          kind: 'user', ...identity(), text: withoutTurnContext(fullText), images,
          ...(imageUrls.length > 0 ? { imageUrls } : {}),
          steer: false,
        })
      }
      else if (message.role === 'assistant' && text) blocks.push({ kind: 'assistant', ...identity(), text: fullText, streaming: false })
      for (const rawCall of arr(message.tool_calls)) {
        const call = rec(rawCall)
        const id = str(call.id)
        if (id) calls.set(id, rec(call.function))
      }
    }
    // An in-flight call may exist in messages before toolExecutions is populated.
    for (const id of new Set([...calls.keys(), ...executions.keys()])) {
      const call = calls.get(id) ?? {}
      const exec = executions.get(id) ?? {}
      const result = results.get(id)
      const out = exec.result ?? exec.output ?? exec.error ?? result?.content
      const failed = exec.is_error === true || result?.is_error === true || exec.error != null || exec.permitted === false || exec.status === 'error' || (typeof out === 'string' && out.startsWith('Tool execution failed:'))
      const output = toolOutput(out)
      const name = str(call.name) ?? str(exec.name) ?? str(exec.toolName) ?? str(exec.tool_name) ?? 'tool'
      const rawArgs = call.arguments ?? exec.arguments ?? exec.args ?? exec.inputs ?? exec.input
      const durationMs = num(exec.duration_ms) ?? num(exec.durationMs)
      blocks.push({
        kind: 'tool', ...identity(), callId: id,
        name,
        summary: toolSummary(rawArgs),
        state: failed ? 'error' : out !== undefined || executions.has(id) ? 'done' : 'working',
        ...(output ? { output } : {}),
        ...toolDetails(name, rawArgs),
        ...(durationMs === undefined ? {} : { durationMs }),
      })
      const listed = todosOf(name, rawArgs)
      if (listed) todos = { items: listed, callId: id }
    }
  }
  const before = history.before
  const cursor = typeof before === 'string' && before.length > 0 ? before : typeof before === 'number' && Number.isFinite(before) ? before : undefined
  const rawAcp = rec(result.acp)
  const acpAgentId = str(rawAcp.agent_id)
  const acp: AcpStatus | undefined = acpAgentId && acpAgentId !== 'xerxes'
    ? { agentId: acpAgentId, name: str(rawAcp.name) ?? acpAgentId, connected: rawAcp.connected === true }
    : undefined
  return {
    blocks, actionIds, ...(cursor === undefined ? {} : { cursor }), hasMore: history.has_more === true && cursor !== undefined,
    ...(acp !== undefined ? { acp } : {}),
    ...(todos ? { todos: todos.items, todosCallId: todos.callId } : {}),
  }
}

// ── supervisor ────────────────────────────────────────────────────────

export interface SupervisorMessage {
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

export interface SupervisorConfirmation {
  readonly id: string
  readonly tool: string
  readonly summary: string
  readonly targets: readonly string[]
  readonly requestedBy?: string
  readonly expiresAt?: string
  readonly state: ConfirmationState
  readonly message?: string
  /** Created by Autopilot: it runs without a Confirm tap, so the card has no buttons. */
  readonly auto?: boolean
  /** The person Autopilot acted for (`confirmed_by` on the wire). */
  readonly confirmedBy?: string
  /** When XERXES proposed or ran it; places a settled card in the timeline. Absent from older Hubs. */
  readonly createdAt?: string
}

export function parseSupervisorMessage(raw: unknown): SupervisorMessage | undefined {
  const m = rec(raw)
  const id = str(m.id) ?? str(m.message_id)
  const text = typeof m.text === 'string' ? m.text : undefined
  if (!id || text === undefined) return undefined
  const role = m.role === 'user' || m.role === 'system' ? m.role : 'xerxes'
  const actor = asActor(m.actor)
  const threadId = str(m.thread_id)
  const causalMessageId = str(m.causal_message_id)
  return { id, role, text: clip(text, 8000), at: isoOr(m.at ?? m.occurred_at ?? m.created_at ?? m.createdAt, new Date(0).toISOString()), source: m.source === 'voice' ? 'voice' : 'text', ...(m.origin === 'wake' ? { origin: 'wake' as const } : {}), ...(threadId ? { threadId } : {}), ...(causalMessageId ? { causalMessageId } : {}), ...(actor ? { author: actor.display_name } : str(m.author) ? { author: str(m.author)! } : {}) }
}

export type SupervisorStepState = 'running' | 'done' | 'error'

/**
 * One step of a XERXES turn (`supervisor.thread_event.step` or thread.open):
 * a line XERXES says before it acts, or one tool call. A tool's `running`
 * and `done` records share one id; the Hub retains only a bounded,
 * audience-scoped recent-turn projection.
 */
export interface SupervisorStep {
  readonly id: string
  readonly turnId: string
  readonly kind: 'say' | 'tool'
  readonly text: string
  readonly tool?: string
  readonly state: SupervisorStepState
  readonly at: string
}

const LIVE_STEP_STATES: ReadonlySet<string> = new Set(['running', 'done', 'error'])

export function parseSupervisorStep(raw: unknown): SupervisorStep | undefined {
  const s = rec(raw)
  const id = str(s.id)
  const turnId = str(s.turn_id)
  const text = typeof s.text === 'string' ? s.text.trim() : ''
  const kind = s.kind === 'say' ? 'say' : s.kind === 'tool' ? 'tool' : undefined
  if (!id || !turnId || text === '' || kind === undefined) return undefined
  const state = typeof s.state === 'string' && LIVE_STEP_STATES.has(s.state) ? (s.state as SupervisorStepState) : 'done'
  const tool = str(s.tool)
  return { id, turnId, kind, text: clip(text, 400), state, at: isoOr(s.at ?? s.created_at ?? s.createdAt, new Date(0).toISOString()), ...(tool ? { tool } : {}) }
}

const CONFIRMATION_STATES: ReadonlySet<string> = new Set(['pending', 'confirming', 'confirmed', 'cancelled', 'expired', 'failed'])

export function parseConfirmation(raw: unknown): SupervisorConfirmation | undefined {
  const c = rec(raw)
  const id = str(c.id) ?? str(c.confirmation_id)
  if (!id) return undefined
  const state = typeof c.state === 'string' && CONFIRMATION_STATES.has(c.state) ? (c.state as ConfirmationState) : 'pending'
  const requestedBy = str(c.requested_by) ?? str(rec(c.actor).requested_by)
  const expiresAt = str(c.expires_at)
  const message = str(c.message)
  const confirmedBy = str(c.confirmed_by) ?? str(rec(c.actor).confirmed_by)
  const createdAt = str(c.created_at)
  return {
    id,
    ...(createdAt && Number.isFinite(Date.parse(createdAt)) ? { createdAt } : {}),
    ...(c.auto === true ? { auto: true } : {}),
    ...(confirmedBy ? { confirmedBy } : {}),
    tool: str(c.tool) ?? str(c.action) ?? 'action',
    summary: str(c.summary) ?? str(c.description) ?? 'XERXES proposes an action.',
    targets: arr(c.targets).flatMap(t => (typeof t === 'string' ? [t] : str(rec(t).label) ? [str(rec(t).label)!] : [])),
    state,
    ...(requestedBy ? { requestedBy } : {}),
    ...(expiresAt ? { expiresAt } : {}),
    ...(message ? { message } : {}),
  }
}

// ── autopilot ─────────────────────────────────────────────────────────

/** An ISO timestamp string that parses, or null for an explicit JSON null. Anything else is malformed (undefined). */
function isoOrNull(value: unknown): string | null | undefined {
  if (value === null) return null
  return typeof value === 'string' && value.length > 0 && Number.isFinite(Date.parse(value)) ? value : undefined
}

function parseAutopilotPerson(value: unknown): AutopilotPerson | null | undefined {
  if (value === null) return null
  if (typeof value !== 'object' || Array.isArray(value)) return undefined
  const person = rec(value)
  const id = str(person.id)
  const name = str(person.name)
  return id && name ? { id, name } : undefined
}

/**
 * One row of `supervisor.autopilot.get`, `supervisor.autopilot.set` or the
 * `supervisor.autopilot_changed` event. Strict: a row with a missing or wrongly
 * typed field is rejected whole, because a guessed `active` could show
 * Autopilot as on when the Hub has it off.
 */
export function parseAutopilotRow(raw: unknown): AutopilotRow | undefined {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return undefined
  const r = rec(raw)
  const workspaceId = str(r.workspace_id)
  if (!workspaceId || typeof r.label !== 'string') return undefined
  if (typeof r.enabled !== 'boolean' || typeof r.active !== 'boolean' || typeof r.instruction !== 'string') return undefined
  const expiresAt = isoOrNull(r.expires_at)
  const updatedAt = isoOrNull(r.updated_at)
  const enabledBy = parseAutopilotPerson(r.enabled_by)
  if (expiresAt === undefined || updatedAt === undefined || enabledBy === undefined) return undefined
  // A Hub from before watch-only mode sends no `mode`: it always acted. Any other value is malformed.
  if (r.mode !== undefined && r.mode !== 'auto' && r.mode !== 'observe') return undefined
  return {
    workspaceId,
    label: r.label === '' ? workspaceId : r.label,
    enabled: r.enabled,
    instruction: r.instruction,
    expiresAt,
    enabledBy,
    updatedAt,
    active: r.active,
    mode: r.mode === 'observe' ? 'observe' : 'auto',
    ...(r.via_all === true ? { viaAll: true as const } : {}),
  }
}

/** `supervisor.autopilot.get`. Any malformed row or a missing `can_edit` rejects the whole answer; a repeated workspace is malformed. */
export function parseAutopilotView(raw: unknown): AutopilotView | undefined {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return undefined
  const r = rec(raw)
  if (typeof r.can_edit !== 'boolean' || !Array.isArray(r.workspaces)) return undefined
  const rows: AutopilotRow[] = []
  for (const item of r.workspaces) {
    const row = parseAutopilotRow(item)
    if (!row || rows.some(known => known.workspaceId === row.workspaceId)) return undefined
    rows.push(row)
  }
  if (r.all === undefined) return { canEdit: r.can_edit, workspaces: rows }
  const all = parseAutopilotRow(r.all)
  if (all === undefined) return undefined
  return { canEdit: r.can_edit, workspaces: rows, all }
}

// ── watch ─────────────────────────────────────────────────────────────

const WATCH_ANOMALY_KINDS: ReadonlySet<string> = new Set<WatchAnomalyKind>(['loop', 'stall', 'test_fail_repeat', 'error_burst', 'context_high', 'goal_blocked'])

/** A finite, non-negative number, or undefined. Counts are never negative. */
function count(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : undefined
}

/** A count, or null for an explicit JSON null. Anything else is malformed (undefined). */
function countOrNull(value: unknown): number | null | undefined {
  return value === null ? null : count(value)
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function parseWatchTests(raw: unknown): WatchTests | undefined {
  if (!isObject(raw)) return undefined
  const runs = count(raw.runs)
  const passed = count(raw.passed)
  const failed = count(raw.failed)
  if (runs === undefined || passed === undefined || failed === undefined) return undefined
  if (raw.last !== null && raw.last !== 'pass' && raw.last !== 'fail') return undefined
  if (!Array.isArray(raw.last_failing) || !raw.last_failing.every((name): name is string => typeof name === 'string')) return undefined
  return { runs, passed, failed, last: raw.last, lastFailing: raw.last_failing }
}

function parseWatchAnomaly(raw: unknown): WatchAnomaly | undefined {
  if (!isObject(raw)) return undefined
  const kind = raw.kind
  if (typeof kind !== 'string' || !WATCH_ANOMALY_KINDS.has(kind)) return undefined
  const since = isoOrNull(raw.since)
  if (typeof since !== 'string' || typeof raw.detail !== 'string') return undefined
  return { kind: kind as WatchAnomalyKind, since, detail: raw.detail }
}

function parseWatchStats(raw: unknown): WatchStats | undefined {
  if (!isObject(raw)) return undefined
  const since = isoOrNull(raw.since)
  const lastActivityAt = isoOrNull(raw.last_activity_at)
  if (typeof since !== 'string' || lastActivityAt === undefined) return undefined
  if (typeof raw.status !== 'string' || typeof raw.summary_line !== 'string') return undefined
  const turns = count(raw.turns)
  const toolCalls = count(raw.tool_calls)
  const toolFailures = count(raw.tool_failures)
  const errors = count(raw.errors)
  const edits = count(raw.edits)
  const filesTouched = count(raw.files_touched)
  if (turns === undefined || toolCalls === undefined || toolFailures === undefined || errors === undefined || edits === undefined || filesTouched === undefined) return undefined
  const tests = parseWatchTests(raw.tests)
  if (tests === undefined) return undefined
  let repeatedCall: WatchStats['repeatedCall'] = null
  if (raw.repeated_call !== null) {
    if (!isObject(raw.repeated_call)) return undefined
    const repeats = count(raw.repeated_call.count)
    if (typeof raw.repeated_call.name !== 'string' || repeats === undefined) return undefined
    repeatedCall = { name: raw.repeated_call.name, count: repeats }
  }
  const contextTokens = countOrNull(raw.context_tokens)
  const maxContext = countOrNull(raw.max_context)
  const totalTokens = countOrNull(raw.total_tokens)
  if (contextTokens === undefined || maxContext === undefined || totalTokens === undefined) return undefined
  if (!isObject(raw.agents)) return undefined
  const running = count(raw.agents.running)
  const total = count(raw.agents.total)
  if (running === undefined || total === undefined) return undefined
  if (!Array.isArray(raw.anomalies)) return undefined
  const anomalies: WatchAnomaly[] = []
  for (const item of raw.anomalies) {
    const anomaly = parseWatchAnomaly(item)
    if (!anomaly) return undefined
    anomalies.push(anomaly)
  }
  if (!isObject(raw.reviews)) return undefined
  const wakesThisHour = count(raw.reviews.wakes_this_hour)
  const lastWakeAt = isoOrNull(raw.reviews.last_wake_at)
  if (wakesThisHour === undefined || lastWakeAt === undefined) return undefined
  return {
    since,
    lastActivityAt,
    status: raw.status,
    turns,
    toolCalls,
    toolFailures,
    errors,
    edits,
    filesTouched,
    tests,
    repeatedCall,
    contextTokens,
    maxContext,
    totalTokens,
    agents: { running, total },
    anomalies,
    reviews: { wakesThisHour, lastWakeAt },
    summaryLine: raw.summary_line,
  }
}

/**
 * One row of `supervisor.watch.list`, `supervisor.watch.set` or the
 * `supervisor.watch_update` event. Strict: a row with a missing or wrongly
 * typed field, an unknown anomaly kind or a date that does not parse is
 * rejected whole, because a guessed `active` or a dropped anomaly would show a
 * run as healthy or watched when the Hub says otherwise. `stats` may be null.
 */
export function parseWatchRow(raw: unknown): WatchRow | undefined {
  if (!isObject(raw)) return undefined
  const workspaceId = str(raw.workspace_id)
  const taskId = str(raw.task_id)
  if (!workspaceId || !taskId || typeof raw.title !== 'string' || typeof raw.workspace_label !== 'string') return undefined
  if (typeof raw.enabled !== 'boolean' || typeof raw.active !== 'boolean') return undefined
  const interval = raw.review_interval_minutes
  if (interval !== null && !(typeof interval === 'number' && Number.isInteger(interval) && interval > 0)) return undefined
  const expiresAt = isoOrNull(raw.expires_at)
  const updatedAt = isoOrNull(raw.updated_at)
  const enabledBy = parseAutopilotPerson(raw.enabled_by)
  if (expiresAt === undefined || updatedAt === undefined || enabledBy === undefined) return undefined
  let stats: WatchStats | null = null
  if (raw.stats !== null) {
    const parsed = parseWatchStats(raw.stats)
    if (!parsed) return undefined
    stats = parsed
  }
  return {
    workspaceId,
    taskId,
    title: raw.title === '' ? taskId : raw.title,
    workspaceLabel: raw.workspace_label === '' ? workspaceId : raw.workspace_label,
    enabled: raw.enabled,
    active: raw.active,
    reviewIntervalMinutes: interval,
    expiresAt,
    enabledBy,
    updatedAt,
    stats,
  }
}

/** `supervisor.watch.list`. Any malformed row or a missing `can_edit` rejects the whole answer; a repeated task is malformed. */
export function parseWatchView(raw: unknown): WatchView | undefined {
  if (!isObject(raw)) return undefined
  if (typeof raw.can_edit !== 'boolean' || !Array.isArray(raw.watches)) return undefined
  const rows: WatchRow[] = []
  for (const item of raw.watches) {
    const row = parseWatchRow(item)
    if (!row || rows.some(known => known.workspaceId === row.workspaceId && known.taskId === row.taskId)) return undefined
    rows.push(row)
  }
  return { canEdit: raw.can_edit, watches: rows }
}

// ── machines and the supervisor's model ───────────────────────────────

const CONFIG_STATUSES: ReadonlySet<string> = new Set<SupervisorConfigStatus>(['configured', 'unconfigured', 'machine_offline', 'invalid'])

export function parseMachine(raw: unknown): MachineView | undefined {
  const m = rec(raw)
  const id = str(m.id) ?? str(m.machine_id)
  if (!id) return undefined
  const health = typeof m.health === 'string' && HEALTH.has(m.health) ? (m.health as WorkspaceHealth) : 'stale'
  return {
    id,
    label: str(m.label) ?? id,
    health,
    readOnly: m.read_only === true,
    modelsSupported: m.models_supported === true,
    workspaceIds: arr(m.workspace_ids).filter((w): w is string => typeof w === 'string' && w.length > 0),
  }
}

/** Rows that cannot be read are dropped; a repeated id keeps its first row. */
export function parseMachines(result: Readonly<Record<string, unknown>>): readonly MachineView[] {
  const seen = new Set<string>()
  const out: MachineView[] = []
  for (const item of arr(result.machines)) {
    const machine = parseMachine(item)
    if (!machine || seen.has(machine.id)) continue
    seen.add(machine.id)
    out.push(machine)
  }
  return out
}

function parseChoice(raw: unknown): SupervisorChoice | undefined {
  const c = rec(raw)
  const machineId = str(c.machine_id)
  const profile = str(c.profile)
  const model = str(c.model)
  if (!machineId || !profile || !model) return undefined
  return { machineId, machineLabel: str(c.machine_label) ?? machineId, profile, model, effort: str(c.effort) ?? null }
}

/**
 * The shape of `supervisor.config.get`, `supervisor.config.set` and the
 * `supervisor.config_changed` event. An unknown status is `invalid`; editing
 * is allowed only when the Hub said so explicitly.
 */
export function parseSupervisorConfig(raw: unknown): SupervisorConfigView {
  const r = rec(raw)
  const status = typeof r.status === 'string' && CONFIG_STATUSES.has(r.status) ? (r.status as SupervisorConfigStatus) : 'invalid'
  const config = parseChoice(r.config)
  const message = str(r.message)
  return {
    status,
    canEdit: r.can_edit === true,
    ...(config ? { config } : {}),
    ...(message ? { message } : {}),
  }
}

export function parseSupervisorOptions(result: Readonly<Record<string, unknown>>): SupervisorOptions | undefined {
  const machineId = str(result.machine_id)
  if (!machineId) return undefined
  const profiles: ProfileOption[] = []
  for (const item of arr(result.profiles)) {
    const p = rec(item)
    const name = str(p.name)
    if (!name || profiles.some(known => known.name === name)) continue
    profiles.push({ name, label: str(p.label) ?? name, provider: str(p.provider) ?? '', defaultModel: str(p.default_model) ?? '' })
  }
  const models: ModelOption[] = []
  for (const item of arr(result.models)) {
    const m = rec(item)
    const id = str(m.id)
    if (!id || models.some(known => known.id === id)) continue
    models.push({ id, label: str(m.label) ?? id })
  }
  const efforts: EffortOption[] = []
  for (const item of arr(result.efforts)) {
    const e = typeof item === 'string' ? { effort: item } : rec(item)
    const effort = str(e.effort)
    if (!effort || efforts.some(known => known.effort === effort)) continue
    const description = str((e as Readonly<Record<string, unknown>>).description)
    efforts.push({ effort, ...(description ? { description } : {}) })
  }
  const profile = str(result.profile)
  const model = str(result.model)
  return { machineId, profiles, models, efforts, defaultEffort: str(result.default_effort) ?? null, ...(profile ? { profile } : {}), ...(model ? { model } : {}) }
}

// ── subagents ─────────────────────────────────────────────────────────

const AGENT_LIST_LIMIT = 200
const AGENT_STEP_LIMIT = 200
const STEP_KINDS: ReadonlySet<string> = new Set(['text', 'thinking', 'tool', 'notice'])
const STEP_STATES: ReadonlySet<string> = new Set(['working', 'done', 'error'])

/** One `agents.list` / `agents.inspect` row. A row without an id is dropped, never guessed at. */
export function parseAgentRow(raw: unknown): AgentRow | undefined {
  const row = rec(raw)
  const id = str(row.id) ?? str(row.agent_id)
  if (!id) return undefined
  const name = str(row.name) ?? str(row.agent_name) ?? id
  const model = str(row.model)
  const startedAt = str(row.started_at)
  const updatedAt = str(row.updated_at)
  const toolCalls = num(row.tool_calls)
  const summary = str(row.summary)
  const error = str(row.error)
  return {
    id,
    name: clip(name, 200),
    title: clip(str(row.title) ?? name, 300),
    status: str(row.status) ?? 'unknown',
    ...(model ? { model } : {}),
    ...(startedAt ? { startedAt } : {}),
    ...(updatedAt ? { updatedAt } : {}),
    ...(toolCalls === undefined ? {} : { toolCalls: Math.max(0, Math.floor(toolCalls)) }),
    ...(summary ? { summary: clip(summary, 4000) } : {}),
    ...(error ? { error: clip(error, 4000) } : {}),
  }
}

/** The `agents.list` answer. A missing `agents` array is an unreadable answer, not an empty list. */
export function parseAgentList(result: Readonly<Record<string, unknown>>): readonly AgentRow[] | undefined {
  if (!Array.isArray(result.agents)) return undefined
  return result.agents.slice(0, AGENT_LIST_LIMIT).flatMap(raw => {
    const row = parseAgentRow(raw)
    return row ? [row] : []
  })
}

export function parseAgentStep(raw: unknown): AgentStep | undefined {
  const step = rec(raw)
  if (typeof step.kind !== 'string' || !STEP_KINDS.has(step.kind)) return undefined
  const text = typeof step.text === 'string' ? step.text : undefined
  const name = str(step.name)
  const args = typeof step.args === 'string' ? step.args : step.args === undefined ? undefined : JSON.stringify(step.args, null, 2)
  const output = typeof step.output === 'string' ? step.output : step.output === undefined ? undefined : JSON.stringify(step.output)
  const state = typeof step.state === 'string' && STEP_STATES.has(step.state) ? (step.state as AgentStep['state']) : undefined
  if (step.kind === 'tool' ? name === undefined && args === undefined : text === undefined || text === '') return undefined
  return {
    kind: step.kind as AgentStep['kind'],
    ...(text !== undefined ? { text: clip(text, 8000) } : {}),
    ...(name ? { name } : {}),
    ...(args ? { args: clip(args, 8000) } : {}),
    ...(output ? { output: clip(output, 16000) } : {}),
    ...(state ? { state } : {}),
  }
}

/** The `agents.inspect` answer, or undefined when it has no readable agent row. */
export function parseAgentDetail(result: Readonly<Record<string, unknown>>): { readonly agent: AgentRow; readonly steps: readonly AgentStep[]; readonly truncated: boolean } | undefined {
  const agent = parseAgentRow(result.agent)
  if (!agent) return undefined
  const steps = arr(result.steps).slice(0, AGENT_STEP_LIMIT).flatMap(raw => {
    const step = parseAgentStep(raw)
    return step ? [step] : []
  })
  return { agent, steps, truncated: result.truncated === true || arr(result.steps).length > AGENT_STEP_LIMIT }
}

const DIFF_LINE_KINDS: ReadonlySet<string> = new Set<WorkspaceDiffLineKind>(['add', 'context', 'del', 'file', 'hunk', 'meta'])

/** Parse `hub.task.options`: models, reasoning efforts, modes, effective values, and ACP status. */
export function parseTaskOptions(result: Readonly<Record<string, unknown>>): TaskOptions {
  const models: ModelChoice[] = []
  for (const item of arr(result.models)) {
    const m = rec(item)
    const model = str(m.model) ?? str(m.id)
    if (!model) continue
    const profile = str(m.profile) ?? str(m.provider_profile) ?? 'default'
    models.push({ profile, model, label: str(m.label) ?? str(m.name) ?? model })
  }
  const efforts: EffortOption[] = []
  for (const item of arr(result.efforts)) {
    if (typeof item === 'string' && item) {
      efforts.push({ effort: item, label: item })
      continue
    }
    const e = rec(item)
    const effort = str(e.effort) ?? str(e.id)
    if (!effort) continue
    const label = str(e.label) ?? str(e.name)
    const description = str(e.description)
    efforts.push({
      effort,
      ...(label ? { label } : {}),
      ...(description ? { description } : {}),
    })
  }
  const modes: ModeOption[] = []
  for (const item of arr(result.modes)) {
    const m = rec(item)
    const id = str(m.id)
    if (!id) continue
    const label = str(m.label) ?? str(m.name) ?? id
    const description = str(m.description)
    modes.push({ id, label, ...(description ? { description } : {}) })
  }
  const eff = rec(result.effective)
  const effModel = str(eff.model)
  const effEffort = str(eff.effort)
  const effMode = str(eff.mode)
  const effGoal = typeof eff.goal === 'string' ? eff.goal : undefined
  const effTitle = str(eff.title)
  const acpRaw = rec(result.acp)
  const acpAgentId = str(acpRaw.agent_id)
  const acpModel = str(acpRaw.current_model)
  const acpMode = str(acpRaw.current_mode)
  const acpThought = str(acpRaw.thought_level)
  const effortNote = str(result.effort_note)
  return {
    models,
    efforts,
    modes,
    ...(effortNote ? { effortNote } : {}),
    effective: {
      ...(effModel ? { model: effModel } : {}),
      ...(effEffort ? { effort: effEffort } : {}),
      ...(effMode ? { mode: effMode } : {}),
      ...(typeof eff.plan_mode === 'boolean' ? { planMode: eff.plan_mode } : {}),
      ...(effGoal !== undefined ? { goal: effGoal } : {}),
      ...(effTitle ? { title: effTitle } : {}),
    },
    ...(acpAgentId
      ? {
          acp: {
            agentId: acpAgentId,
            name: str(acpRaw.name) ?? acpAgentId,
            connected: acpRaw.connected === true,
            ...(acpModel ? { currentModel: acpModel } : {}),
            ...(acpMode ? { currentMode: acpMode } : {}),
            ...(acpThought ? { thoughtLevel: acpThought } : {}),
          },
        }
      : {}),
  }
}

/** Parse `hub.workspace.diff`: bounded unified diff lines and untracked files. */
export function parseWorkspaceDiff(result: Readonly<Record<string, unknown>>): WorkspaceDiffResult {
  if (result.kind === 'clean') return { kind: 'clean' }
  if (result.kind === 'error') {
    return { kind: 'error', message: str(result.message) ?? 'Could not read workspace changes.' }
  }
  const raw = rec(result.diff)
  const lines: WorkspaceDiffLine[] = []
  for (const item of arr(raw.lines)) {
    const row = rec(item)
    const kind = typeof row.kind === 'string' && DIFF_LINE_KINDS.has(row.kind) ? (row.kind as WorkspaceDiffLineKind) : undefined
    if (!kind || typeof row.text !== 'string') continue
    const oldLine = num(row.oldLine)
    const newLine = num(row.newLine)
    lines.push({
      kind,
      text: row.text,
      ...(oldLine !== undefined ? { oldLine } : {}),
      ...(newLine !== undefined ? { newLine } : {}),
    })
  }
  const untracked = arr(raw.untracked).filter((item): item is string => typeof item === 'string')
  return {
    kind: 'ok',
    diff: {
      files: num(raw.files) ?? 0,
      insertions: num(raw.insertions) ?? 0,
      deletions: num(raw.deletions) ?? 0,
      lines,
      truncated: raw.truncated === true,
      untracked,
      untrackedTruncated: raw.untracked_truncated === true || raw.untrackedTruncated === true,
    },
  }
}

export type { TaskActivity }
