// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { createHash, randomUUID } from 'node:crypto'
import { mkdirSync } from 'node:fs'
import { createConnection } from 'node:net'
import { hostname as osHostname } from 'node:os'
import { basename, dirname } from 'node:path'

import type { ProfileStore, ProviderProfile } from '../bridge/profiles.js'
import { COMMAND_SPECS, resolveSessionKey } from '../hub/commandRouter.js'
import type { HubEventReverseRead, HubEventStore } from '../hub/eventStore.js'
import type { AuthenticatedContext, HubIdentityPort } from '../hub/identityPort.js'
import { emptyProjection, replaceSessionSummaries, type WorkspaceProjection } from '../hub/projections.js'
import {
  HubProtocolError, isHubCommandAction, isRecord, utf8ByteLength,
  type HubCommandAction, type HubCommandResult, type HubErrorCode, type HubEvent,
} from '../hub/protocol.js'
import type { HubWorkspaceView } from '../hub/server.js'
import { extractMemoryCandidates } from '../hub/supervisor/abilities/autoDistill.js'
import { createProductionRiskHost } from '../hub/supervisor/abilities/riskHost.js'
import {
  dotToWire,
  inboxToWire,
  watchToWire,
  type AbilityWebResearchPorts,
  type DotWire,
} from '../hub/supervisor/abilities/service.js'
import {
  SupervisorGrantOverlay,
  createHubSupervisor,
  type HubSupervisor,
  type SupervisorModelPort,
} from '../hub/supervisor/index.js'
import type { UserPrincipal } from '../hub/supervisor/threads.js'
import type { WatchEvent } from '../hub/supervisor/watch.js'
import { resolveEffort, selectableEfforts, type ReasoningLevelSet } from '../llms/reasoningLevels.js'
import type { JsonRpcPayload } from '../protocol/jsonRpc.js'
import type { HubGrant } from '../security/principal.js'
import { redactString } from '../security/redact.js'
import { parseToolArguments, type ToolCall } from '../types/toolCalls.js'
import { profileAcceptsModel } from './sessionProvider.js'

const LOCAL_OWNER_ID = 'local-owner'
const LOCAL_OWNER_PRINCIPAL: UserPrincipal = Object.freeze({
  kind: 'user',
  id: LOCAL_OWNER_ID,
  displayName: 'You',
  deviceId: 'local-daemon',
  hubOwner: true,
})
const LOCAL_OWNER_GRANTS: readonly HubGrant[] = Object.freeze([
  Object.freeze({
    principalId: LOCAL_OWNER_ID,
    effect: 'allow',
    resource: Object.freeze({ type: 'hub' as const }),
    role: 'owner' as const,
  }),
])
const LOCAL_OWNER_CONTEXT: AuthenticatedContext = Object.freeze({
  principal: LOCAL_OWNER_PRINCIPAL,
  actor: Object.freeze({
    principal_kind: 'user' as const,
    principal_id: LOCAL_OWNER_ID,
    display_name: LOCAL_OWNER_PRINCIPAL.displayName,
    device_id: LOCAL_OWNER_PRINCIPAL.deviceId,
  }),
  grants: LOCAL_OWNER_GRANTS,
  deviceId: LOCAL_OWNER_PRINCIPAL.deviceId,
  browserSessionId: 'local-daemon',
  origin: 'local',
})

export interface LocalSuperagentConfig {
  readonly profile: string
  readonly model: string
  readonly effort: string | null
}

export interface LocalSuperagentWorkspaceInfo {
  readonly id: string
  readonly label: string
  readonly projectDir: string
  readonly sessions: readonly Record<string, unknown>[]
  /** True when federated from a connected Desktop SSH workspace tunnel. */
  readonly isRemote?: boolean
  readonly remoteHost?: string
  readonly socketPath?: string
}

interface RemoteWorkspaceEntry {
  readonly id: string
  readonly label: string
  readonly host: string
  readonly projectDir: string
  readonly socketPath: string
  sessions: readonly Record<string, unknown>[]
  fetchedOnce: boolean
}

const MAX_REMOTE_WORKSPACES = 32
const REMOTE_RPC_DEFAULT_TIMEOUT_MS = 15_000
const REMOTE_POLL_TIMEOUT_MS = 3_000
const REMOTE_MAX_FRAME_BYTES = 4 * 1024 * 1024

/** Send one NDJSON JSON-RPC 2.0 call over a local SSH-forwarded daemon Unix socket. */
async function callUnixSocketDaemonRpc(
  socketPath: string,
  method: string,
  params: Readonly<Record<string, unknown>>,
  timeoutMs = REMOTE_RPC_DEFAULT_TIMEOUT_MS,
): Promise<JsonRpcPayload> {
  return new Promise((resolve, reject) => {
    const socket = createConnection(socketPath)
    let settled = false
    let buffer = ''
    const finish = (err?: Error, value?: JsonRpcPayload) => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      try { socket.destroy() } catch { /* ignore */ }
      if (err) reject(err)
      else resolve(value ?? { ok: false, error: 'Empty daemon response' })
    }
    const timer = setTimeout(() => finish(new Error(`Remote daemon RPC ${method} timed out`)), timeoutMs)
    timer.unref?.()
    socket.on('error', err => finish(err instanceof Error ? err : new Error(String(err))))
    socket.on('close', () => {
      if (!settled) finish(new Error(`Remote daemon socket closed before ${method} answered`))
    })
    socket.on('connect', () => {
      const initReq = JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { client_protocol: 35, client_name: 'local-superagent-remote-bridge' } })
      const callReq = JSON.stringify({ jsonrpc: '2.0', id: 2, method, params })
      socket.write(`${initReq}\n${callReq}\n`)
    })
    socket.on('data', chunk => {
      buffer += chunk.toString('utf8')
      if (Buffer.byteLength(buffer, 'utf8') > REMOTE_MAX_FRAME_BYTES) {
        finish(new Error('Remote daemon response exceeded size limit'))
        return
      }
      let nl = buffer.indexOf('\n')
      while (nl !== -1) {
        const line = buffer.slice(0, nl).trim()
        buffer = buffer.slice(nl + 1)
        if (line) {
          try {
            const parsed: unknown = JSON.parse(line)
            if (isRecord(parsed) && parsed.id === 2) {
              if (isRecord(parsed.error)) {
                const msg = typeof parsed.error.message === 'string' ? parsed.error.message : `Remote RPC ${method} failed`
                finish(undefined, { ok: false, error: msg })
                return
              }
              finish(undefined, isRecord(parsed.result) ? parsed.result : { ok: true })
              return
            }
          } catch {
            // Ignore malformed or partial notification lines.
          }
        }
        nl = buffer.indexOf('\n')
      }
    })
  })
}

export interface LocalSuperagentMessageWire {
  readonly id: string
  readonly role: 'user' | 'xerxes' | 'system'
  readonly text: string
  readonly created_at: number
  readonly author_name?: string
}

export interface LocalSuperagentConfirmationWire {
  readonly id: string
  readonly tool: string
  readonly summary: string
  readonly targets: string[]
  readonly state: string
  readonly expires_at: number
}

export interface LocalSuperagentStepWire {
  readonly id?: string
  readonly kind?: 'say' | 'tool'
  readonly tool?: string
  readonly text: string
  readonly state?: 'running' | 'done' | 'error'
  readonly at: number
}

export type LocalSuperagentTaskRelation =
  | 'started'
  | 'steered'
  | 'stopped'
  | 'goal'
  | 'model'
  | 'messaged'
  | 'job'

export interface LocalSuperagentTaskSnapshot {
  readonly id: string
  readonly workspace_id: string
  readonly workspace_label: string
  readonly title: string
  readonly status: 'working' | 'idle' | 'blocked' | 'waiting' | 'failed'
  readonly model: string
  readonly activity?: string
  readonly active_subagents: number
  readonly total_subagents: number
  readonly pending_count: number
  readonly updated_at: string
  readonly relation?: LocalSuperagentTaskRelation
  readonly touched_at?: number
}

export interface LocalSuperagentControlWire {
  readonly revision: number
  readonly paused: boolean
  readonly killed: boolean
  readonly limits: Record<string, number>
  readonly usage: {
    readonly actions: number
    readonly wakes: number
    readonly modelCalls: number
    readonly tokens: number | null
    readonly usd: number | null
  }
}

export interface LocalSessionRecord {
  readonly type: 'user_message' | 'assistant_message' | 'tool_call' | 'tool_result'
  readonly occurred_at: string
  readonly payload: Readonly<Record<string, unknown>>
}

export interface LocalSuperagentSavedSessionSummary {
  readonly title?: string
  readonly model?: string
  readonly updated_at?: string
}

export interface LocalSuperagentHost {
  readonly databasePath: string
  readonly hostname?: string
  readonly profiles: Pick<ProfileStore, 'get' | 'list' | 'active'>
  readonly activeSessionModel?: (sessionKey?: string) => {
    readonly profile?: string
    readonly model?: string
    readonly effort?: string | null
  } | undefined
  readonly listWorkspaces: () => readonly LocalSuperagentWorkspaceInfo[]
  readonly lookupSessionSummary?: (sessionId: string) => LocalSuperagentSavedSessionSummary | undefined
  readonly readSessionRecords?: (workspaceId: string, sessionId: string) => readonly LocalSessionRecord[]
  readonly callLocalRpc: (
    method: string,
    params: Readonly<Record<string, unknown>>,
    projectDir?: string,
  ) => Promise<JsonRpcPayload>
  /** Optional override for federated SSH remote daemon Unix-socket RPCs (for tests). */
  readonly callRemoteRpc?: (
    socketPath: string,
    method: string,
    params: Readonly<Record<string, unknown>>,
    timeoutMs?: number,
  ) => Promise<JsonRpcPayload>
  readonly completeModel: (params: JsonRpcPayload, signal?: AbortSignal) => Promise<JsonRpcPayload>
  readonly reasoningLevels?: (model: string, profile: ProviderProfile) => Promise<ReasoningLevelSet>
  readonly broadcast: (type: 'superagent_event', payload: JsonRpcPayload) => void
  readonly webResearch?: AbilityWebResearchPorts
  readonly persona?: string
  readonly taskPollMs?: number
  readonly clock?: () => number
  readonly onError?: (error: unknown, context: string) => void
}

interface ConfigRow {
  profile: string
  model: string
  effort: string | null
  updated_at: number
}

function parseTimestampMs(raw: unknown, fallback: number): number {
  if (typeof raw === 'number' && Number.isFinite(raw)) return raw
  if (typeof raw === 'string') {
    const parsed = Date.parse(raw)
    if (Number.isFinite(parsed)) return parsed
  }
  return fallback
}

function normalizeMessageWire(raw: Readonly<Record<string, unknown>>, fallbackNow: number): LocalSuperagentMessageWire | undefined {
  const id = typeof raw.id === 'string' && raw.id ? raw.id : undefined
  const text = typeof raw.text === 'string' ? raw.text : undefined
  if (id === undefined || text === undefined) return undefined
  const role: 'user' | 'xerxes' | 'system' =
    raw.role === 'user' || raw.role === 'system' ? raw.role : 'xerxes'
  const createdAt = parseTimestampMs(raw.at ?? raw.created_at, fallbackNow)
  const authorName = typeof raw.author === 'string' && raw.author.trim()
    ? raw.author.trim()
    : typeof raw.author_name === 'string' && raw.author_name.trim()
      ? raw.author_name.trim()
      : undefined
  return {
    id,
    role,
    text,
    created_at: createdAt,
    ...(authorName === undefined ? {} : { author_name: authorName }),
  }
}

function normalizeStepWire(raw: Readonly<Record<string, unknown>>, fallbackNow: number): LocalSuperagentStepWire | undefined {
  const text = typeof raw.text === 'string' ? raw.text : undefined
  if (text === undefined) return undefined
  const id = typeof raw.id === 'string' && raw.id.trim() !== '' ? raw.id.trim() : undefined
  const kind = raw.kind === 'say' || raw.kind === 'tool' ? raw.kind : undefined
  const tool = typeof raw.tool === 'string' && raw.tool.trim() !== '' ? raw.tool.trim() : undefined
  const state = raw.state === 'running' || raw.state === 'done' || raw.state === 'error' ? raw.state : undefined
  return {
    ...(id === undefined ? {} : { id }),
    ...(kind === undefined ? {} : { kind }),
    ...(tool === undefined ? {} : { tool }),
    text,
    ...(state === undefined ? {} : { state }),
    at: parseTimestampMs(raw.at, fallbackNow),
  }
}

const MAX_LIVE_STEPS = 64

function upsertStepList(target: LocalSuperagentStepWire[], step: LocalSuperagentStepWire): void {
  if (step.id !== undefined) {
    const existingIndex = target.findIndex(entry => entry.id === step.id)
    if (existingIndex >= 0) {
      target[existingIndex] = step
      return
    }
  }
  target.push(step)
  if (target.length > MAX_LIVE_STEPS) {
    target.splice(0, target.length - MAX_LIVE_STEPS)
  }
}

function normalizeConfirmationWire(raw: Readonly<Record<string, unknown>>, fallbackNow: number): LocalSuperagentConfirmationWire | undefined {
  const id = typeof raw.id === 'string' && raw.id
    ? raw.id
    : typeof raw.confirmation_id === 'string' && raw.confirmation_id
      ? raw.confirmation_id
      : undefined
  const tool = typeof raw.tool === 'string' ? raw.tool : undefined
  const summary = typeof raw.summary === 'string' ? raw.summary : undefined
  const state = typeof raw.state === 'string' ? raw.state : undefined
  if (id === undefined || tool === undefined || summary === undefined || state === undefined) return undefined
  const targets = Array.isArray(raw.targets)
    ? raw.targets.filter((item): item is string => typeof item === 'string')
    : []
  return {
    id,
    tool,
    summary,
    targets,
    state,
    expires_at: parseTimestampMs(raw.expires_at, fallbackNow),
  }
}

function normalizeControlWire(raw: Readonly<Record<string, unknown>>): LocalSuperagentControlWire {
  const control = isRecord(raw.control) ? raw.control : {}
  const usage = isRecord(raw.usage) ? raw.usage : {}
  const rawLimits = isRecord(control.limits) ? control.limits : {}
  const limits: Record<string, number> = {}
  for (const [key, value] of Object.entries(rawLimits)) {
    if (typeof value === 'number' && Number.isFinite(value)) limits[key] = value
  }
  return {
    revision: typeof control.revision === 'number' && Number.isFinite(control.revision) ? control.revision : 0,
    paused: control.paused === true,
    killed: control.killed === true,
    limits,
    usage: {
      actions: typeof usage.actions === 'number' && Number.isFinite(usage.actions) ? usage.actions : 0,
      wakes: typeof usage.wakes === 'number' && Number.isFinite(usage.wakes) ? usage.wakes : 0,
      modelCalls: typeof usage.modelCalls === 'number' && Number.isFinite(usage.modelCalls) ? usage.modelCalls : 0,
      tokens: typeof usage.tokens === 'number' && Number.isFinite(usage.tokens) ? usage.tokens : null,
      usd: typeof usage.usd === 'number' && Number.isFinite(usage.usd) ? usage.usd : null,
    },
  }
}

function optionalText(value: unknown): string | undefined {
  return typeof value === 'string' && value.trim() ? value.trim() : undefined
}

const MAX_TOUCHED_SESSIONS = 32
const DEFAULT_TASK_POLL_MS = 1500

interface TouchedSessionRecord {
  readonly workspaceId: string
  readonly relation: LocalSuperagentTaskRelation
  readonly touchedAt: number
  readonly title?: string
}

function cleanActionSummaryTitle(summary: string | null | undefined): string | undefined {
  if (typeof summary !== 'string') return undefined
  const stripped = summary
    .replace(/^Start a new (?:(?:claude-code|codex) )?task:\s*/i, '')
    .replace(/^Start a new (?:(?:claude-code|codex) )?turn in [^:]+:\s*/i, '')
    .replace(/^Steer [^:]+:\s*/i, '')
    .replace(/^Set the goal of [^:]+:\s*/i, '')
    .replace(/^Message agent [^:]+:\s*/i, '')
    .replace(/\s+/g, ' ')
    .trim()
  if (!stripped) return undefined
  return stripped.length <= 120 ? stripped : `${stripped.slice(0, 119)}…`
}

function taskStatusRank(status: LocalSuperagentTaskSnapshot['status']): number {
  if (status === 'working') return 0
  if (status === 'waiting' || status === 'blocked') return 1
  if (status === 'failed') return 2
  return 3
}

function resolveTaskStatus(
  row: Readonly<Record<string, unknown>>,
  pendingCount: number,
): LocalSuperagentTaskSnapshot['status'] {
  if (pendingCount > 0) return 'waiting'
  const raw = typeof row.status === 'string' ? row.status.trim().toLowerCase() : ''
  if (raw === 'waiting' || raw === 'waiting_permission' || raw === 'waiting_question' || raw === 'needs_you') return 'waiting'
  if (raw === 'working' || raw === 'running' || raw === 'busy' || raw === 'streaming' || raw === 'starting') return 'working'
  if (typeof row.active_turn_id === 'string' && row.active_turn_id.trim() !== '') return 'working'
  if (raw === 'blocked' || (isRecord(row.goal) && row.goal.phase === 'blocked')) return 'blocked'
  if (raw === 'failed' || raw === 'error') return 'failed'
  return 'idle'
}

function resolveTaskTitle(row: Readonly<Record<string, unknown>>): string {
  for (const key of ['title', 'first_user_message', 'preview', 'last_user_message'] as const) {
    const val = row[key]
    if (typeof val === 'string' && val.trim() !== '') {
      const cleaned = val.replace(/\s+/g, ' ').trim()
      return cleaned.length <= 120 ? cleaned : `${cleaned.slice(0, 119)}…`
    }
  }
  return 'Untitled task'
}

function resolveTaskUpdatedAt(row: Readonly<Record<string, unknown>>, fallbackNow: number): string {
  if (typeof row.updated_at === 'string' && Number.isFinite(Date.parse(row.updated_at))) return row.updated_at
  if (typeof row.last_active === 'number' && Number.isFinite(row.last_active)) {
    const ms = row.last_active > 1e12 ? row.last_active : row.last_active * 1000
    return new Date(ms).toISOString()
  }
  return new Date(fallbackNow).toISOString()
}

function resolveTaskActivity(row: Readonly<Record<string, unknown>>): string | undefined {
  for (const key of ['activity', 'status_text', 'current_tool'] as const) {
    const val = row[key]
    if (typeof val === 'string' && val.trim() !== '') {
      const cleaned = val.replace(/\s+/g, ' ').trim()
      return cleaned.length <= 120 ? cleaned : `${cleaned.slice(0, 119)}…`
    }
  }
  return undefined
}

function relationForTool(tool: string): LocalSuperagentTaskRelation | undefined {
  switch (tool) {
    case 'task.start':
      return 'started'
    case 'task.steer':
      return 'steered'
    case 'task.stop':
      return 'stopped'
    case 'goal.set':
      return 'goal'
    case 'model.set':
      return 'model'
    case 'agent.message':
      return 'messaged'
    default:
      return undefined
  }
}

const LOCAL_RECORD_CURSOR_PREFIX = 'local-rec:'
const MAX_LOCAL_RECORD_TEXT_BYTES = 16 * 1024

function parseLocalRecordCursor(before: string | undefined, total: number): number {
  if (before === undefined || before === '') return total
  if (!before.startsWith(LOCAL_RECORD_CURSOR_PREFIX)) {
    throw new HubProtocolError('invalid_request', 'Invalid local task_records cursor')
  }
  const raw = before.slice(LOCAL_RECORD_CURSOR_PREFIX.length)
  if (!/^\d+$/.test(raw)) throw new HubProtocolError('invalid_request', 'Invalid local task_records cursor')
  const value = Number(raw)
  if (!Number.isSafeInteger(value) || value < 0 || value > total) {
    throw new HubProtocolError('invalid_request', 'Local task_records cursor is out of range')
  }
  return value
}

function sanitizeLocalRecordPayload(payload: Readonly<Record<string, unknown>>): { readonly payload: Readonly<Record<string, unknown>>; readonly truncated: boolean } {
  const out: Record<string, unknown> = {}
  let truncated = false
  for (const [key, value] of Object.entries(payload)) {
    if (typeof value === 'string') {
      const safe = redactString(value)
      const buf = Buffer.from(safe, 'utf8')
      if (buf.length > MAX_LOCAL_RECORD_TEXT_BYTES) {
        out[key] = buf.subarray(0, MAX_LOCAL_RECORD_TEXT_BYTES).toString('utf8')
        truncated = true
      } else {
        out[key] = safe
      }
    } else if (typeof value === 'number' || typeof value === 'boolean' || value === null) {
      out[key] = value
    }
  }
  if (truncated) out.truncated = true
  return { payload: out, truncated }
}

function relationForAction(action: HubCommandAction): LocalSuperagentTaskRelation | undefined {
  switch (action) {
    case 'session.open':
    case 'turn.submit':
    case 'acp.connect':
      return 'started'
    case 'turn.steer':
      return 'steered'
    case 'turn.cancel':
      return 'stopped'
    case 'goal.set':
      return 'goal'
    case 'model.set':
      return 'model'
    case 'subagent.message':
      return 'messaged'
    default:
      return undefined
  }
}

/**
 * Local-First Superagent runtime embedded directly inside the local Bun daemon.
 * Reuses `createHubSupervisor` (all 52 God Agent tools, operator memory, cron
 * schedules, multi-workspace job DAGs, production risk host, and safety controls)
 * backed by the local daemon's own `ProfileStore` and local workspaces — zero
 * remote Hub required.
 */
export class LocalSuperagent {
  private readonly clock: () => number
  private readonly machineHostname: string
  private readonly taskPollMs: number
  private readonly db: Database
  private readonly supervisor: HubSupervisor
  private readonly threadId: string
  private readonly touchedSessions = new Map<string, TouchedSessionRecord>()
  private readonly remoteWorkspaces = new Map<string, RemoteWorkspaceEntry>()
  private remoteRefreshInFlight = false
  private readonly eventObservers = new Set<(events: readonly WatchEvent[]) => void>()
  private readonly lastTaskStates = new Map<string, { readonly status: LocalSuperagentTaskSnapshot['status']; readonly pendingCount: number; readonly workspaceId: string }>()
  private liveSteps: LocalSuperagentStepWire[] = []
  private eventSeq = 0
  private taskWatcher: ReturnType<typeof setInterval> | undefined
  private lastTasksDigest = ''
  private opened = false
  private currentConfig: LocalSuperagentConfig | null
  private closed = false

  constructor(private readonly host: LocalSuperagentHost) {
    this.clock = host.clock ?? Date.now
    this.machineHostname = host.hostname?.trim() || osHostname() || 'local'
    this.taskPollMs = host.taskPollMs !== undefined && Number.isFinite(host.taskPollMs) && host.taskPollMs >= 20
      ? Math.trunc(host.taskPollMs)
      : DEFAULT_TASK_POLL_MS
    if (host.databasePath !== ':memory:') {
      mkdirSync(dirname(host.databasePath), { recursive: true })
    }
    this.db = new Database(host.databasePath, { create: true, strict: true })
    this.db.exec('PRAGMA journal_mode = WAL; PRAGMA synchronous = FULL; PRAGMA busy_timeout = 5000;')
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS local_superagent_config (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        profile TEXT NOT NULL,
        model TEXT NOT NULL,
        effort TEXT,
        updated_at INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS local_superagent_audit (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at INTEGER NOT NULL,
        actor TEXT NOT NULL,
        action TEXT NOT NULL,
        workspace_id TEXT,
        session_id TEXT,
        request_hash TEXT NOT NULL,
        decision TEXT NOT NULL,
        outcome TEXT NOT NULL
      );
    `)
    this.currentConfig = this.loadStoredConfig()

    const identity: Pick<HubIdentityPort, 'grantsFor' | 'audit'> = {
      grantsFor: (principalId: string) => (principalId === LOCAL_OWNER_ID ? LOCAL_OWNER_GRANTS : []),
      audit: async record => {
        this.db.query(
          `INSERT INTO local_superagent_audit
            (created_at, actor, action, workspace_id, session_id, request_hash, decision, outcome)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
        ).run(
          this.clock(),
          JSON.stringify(record.actor),
          record.action,
          record.workspaceId ?? null,
          record.sessionId ?? null,
          record.requestHash,
          record.decision,
          record.outcome,
        )
      },
    }

    const resolveWorkspace = (workspaceId: string): LocalSuperagentWorkspaceInfo | undefined => {
      const list = this.workspacesSnapshot()
      return list.find(ws => ws.id === workspaceId) ?? list[0]
    }

    const workspaces: Pick<HubWorkspaceView, 'list' | 'projection' | 'health'> = {
      list: () => this.workspacesSnapshot().map(ws => ({ id: ws.id, label: ws.label })),
      health: workspaceId => {
        const ws = this.workspacesSnapshot().find(item => item.id === workspaceId)
        if (!ws) return undefined
        return { state: 'online', degraded: false, stale: false, interrupted: false }
      },
      projection: workspaceId => {
        const ws = this.workspacesSnapshot().find(item => item.id === workspaceId)
        if (!ws) return undefined
        const observedAt = new Date(this.clock()).toISOString()
        return replaceSessionSummaries(emptyProjection(ws.id), ws.sessions, observedAt) as WorkspaceProjection
      },
    }

    const backend = {
      call: async (
        workspaceId: string,
        method: string,
        params: Readonly<Record<string, unknown>> = {},
      ) => {
        const ws = resolveWorkspace(workspaceId)
        const projectDir = ws?.projectDir
        try {
          const swarmSessionKey =
            method.startsWith('swarm.') &&
            typeof params.session_id !== 'string' &&
            typeof params.session_key !== 'string'
              ? (workspaceId === 'local' ? 'local-superagent' : `local-superagent:${workspaceId}`)
              : undefined
          const merged = {
            ...(projectDir === undefined ? {} : { project_dir: projectDir }),
            ...(swarmSessionKey === undefined ? {} : { session_key: swarmSessionKey }),
            ...params,
          }
          const response = await this.callWorkspaceRpc(ws, method, merged)
          if (response.ok === false) {
            return {
              state: 'rejected' as const,
              error: {
                code: typeof response.code === 'string' ? response.code : 'daemon_error',
                message: typeof response.error === 'string' ? response.error : `${method} failed`,
              },
            }
          }
          const result = method === 'superagent.observe' && isRecord(response.observation)
            ? response.observation
            : response
          return { state: 'accepted' as const, result }
        } catch (error) {
          return {
            state: 'rejected' as const,
            error: {
              code: 'daemon_error',
              message: error instanceof Error ? error.message : String(error),
            },
          }
        }
      },
    }

    const execute = async (_context: AuthenticatedContext, params: Readonly<Record<string, unknown>>): Promise<HubCommandResult> => {
      const commandId = typeof params.command_id === 'string' && params.command_id ? params.command_id : randomUUID()
      const workspaceId = typeof params.workspace_id === 'string' && params.workspace_id ? params.workspace_id : 'local'
      const sessionId = optionalText(params.session_id)
      const action = optionalText(params.action) ?? ''
      const args = isRecord(params.args) ? params.args : {}
      const ws = resolveWorkspace(workspaceId)
      const projectDir = ws?.projectDir

      if (!isHubCommandAction(action)) {
        return {
          ok: false,
          command_id: commandId,
          state: 'rejected',
          error: { code: 'unsupported', message: `Unsupported local action: ${action}` },
        }
      }
      const spec = COMMAND_SPECS[action]
      if (spec.needsSession && sessionId === undefined) {
        return {
          ok: false,
          command_id: commandId,
          state: 'rejected',
          error: { code: 'invalid_request', message: `session_id is required for ${action}` },
        }
      }

      const safeCommandId = createHash('sha256').update(commandId).digest('hex')
      let forwarded: Record<string, unknown>
      try {
        // Local owner-only Antigravity delegation (Antigravity Additional Terms §6):
        // allow unmodified built-in `antigravity` without widening remote Hub `COMMAND_SPECS`.
        if (action === 'acp.connect' && args.agent_id === 'antigravity') {
          if (ws?.isRemote) {
            throw new Error('Antigravity delegation is only available on local Mac workspaces')
          }
          const keys = Object.keys(args)
          if (keys.length !== 1 || keys[0] !== 'agent_id') {
            throw new Error('local acp.connect for antigravity only accepts agent_id')
          }
          forwarded = { agent_id: 'antigravity' }
        } else {
          forwarded = spec.build(args, safeCommandId)
        }
      } catch (error) {
        return {
          ok: false,
          command_id: commandId,
          state: 'rejected',
          error: { code: 'invalid_request', message: error instanceof Error ? error.message : String(error) },
        }
      }

      let targetSessionKey: string
      if (sessionId === undefined) {
        const suffix = createHash('sha256').update(commandId).digest('hex').slice(0, 24)
        targetSessionKey = `local-sa:${suffix}`
      } else {
        const resolved = await resolveSessionKey(backend, workspaceId, sessionId)
        if (resolved !== undefined) {
          targetSessionKey = resolved
        } else if (action === 'session.open') {
          targetSessionKey = sessionId
        } else if (action === 'turn.submit') {
          // Allow starting a new turn on an existing saved/idle session id by opening it first.
          const reopened = await this.callWorkspaceRpc(
            ws,
            'session.open',
            {
              session_key: sessionId,
              ...(projectDir === undefined ? {} : { project_dir: projectDir }),
              history_limit: 0,
            },
          )
          const reopenedKey = isRecord(reopened.session) && typeof reopened.session.key === 'string' && reopened.session.key
            ? reopened.session.key
            : undefined
          if (reopened.ok === false || reopenedKey === undefined) {
            return {
              ok: false,
              command_id: commandId,
              state: 'rejected',
              error: { code: 'not_found', message: 'the session is not active in this workspace; open it first' },
            }
          }
          targetSessionKey = reopenedKey
        } else {
          return {
            ok: false,
            command_id: commandId,
            state: 'rejected',
            error: { code: 'not_found', message: 'the session is not active in this workspace; open it first' },
          }
        }
      }

      const rpcParams: Record<string, unknown> = {
        ...forwarded,
        session_key: targetSessionKey,
        ...(projectDir === undefined ? {} : { project_dir: projectDir }),
        ...(spec.method === 'session.open' ? { history_limit: 0 } : {}),
        ...(action === 'model.set' ? { session_only: true } : {}),
      }

      try {
        const response = await this.callWorkspaceRpc(ws, spec.method, rpcParams)
        // `turn.cancel` returns `{ ok: false }` (with no error string) when the session was already idle.
        if (action === 'turn.cancel' && response.ok === false && typeof response.error !== 'string') {
          return {
            ok: true,
            command_id: commandId,
            state: 'accepted',
            result: { cancelled: false },
          }
        }
        if (response.ok === false) {
          return {
            ok: false,
            command_id: commandId,
            state: 'rejected',
            error: mapLocalCommandError(action, response),
          }
        }
        const normalized = normalizeCommandResult(action, response, sessionId)
        if (action === 'session.open' && typeof normalized.session_id !== 'string') {
          return {
            ok: false,
            command_id: commandId,
            state: 'rejected',
            error: { code: 'internal', message: 'The local daemon did not report the created session id.' },
          }
        }
        const touchedId = typeof normalized.session_id === 'string' && normalized.session_id
          ? normalized.session_id
          : sessionId
        const relation = relationForAction(action)
        if (touchedId !== undefined && relation !== undefined) {
          const hintTitle = relation === 'started'
            ? cleanActionSummaryTitle(
              typeof args.text === 'string' ? args.text
                : typeof args.title === 'string' ? args.title
                  : undefined,
            )
            : undefined
          this.recordTouchedSession(touchedId, workspaceId, relation, this.clock(), hintTitle)
          this.emitTasksIfChanged(true)
        }
        return { ok: true, command_id: commandId, state: 'accepted', result: normalized }
      } catch (error) {
        return {
          ok: false,
          command_id: commandId,
          state: 'rejected',
          error: { code: 'internal', message: error instanceof Error ? error.message : String(error) },
        }
      }
    }

    const modelPort: SupervisorModelPort = {
      get id() {
        const cfg = self.currentConfig
        return cfg === null ? 'unconfigured' : `${cfg.profile}/${cfg.model}`
      },
      reportsCost: false,
      complete: async request => {
        const cfg = this.currentConfig
        if (cfg === null) {
          throw new Error('No model is configured for local Superagent. Type /model to pick one.')
        }
        request.signal?.throwIfAborted()
        const response = await this.host.completeModel({
          profile: cfg.profile,
          model: cfg.model,
          ...(cfg.effort === null ? {} : { effort: cfg.effort }),
          system: request.system,
          messages: request.messages,
          tools: request.tools,
          max_tokens: Math.min(Math.max(1, Math.trunc(request.maxTokens)), 8192),
        }, request.signal)
        request.signal?.throwIfAborted()
        if (response.ok !== true) {
          throw new Error(typeof response.error === 'string' ? response.error : 'Local Superagent model call failed')
        }
        const toolCalls: ToolCall[] = Array.isArray(response.tool_calls)
          ? response.tool_calls.flatMap((raw): ToolCall[] => {
            if (!isRecord(raw) || typeof raw.id !== 'string' || typeof raw.name !== 'string') return []
            return [{
              id: raw.id,
              type: 'function',
              function: {
                name: raw.name,
                arguments: parseToolArguments(typeof raw.arguments === 'string' ? raw.arguments : undefined),
              },
            }]
          })
          : []
        const rawUsage = isRecord(response.usage) ? response.usage : undefined
        const usage = rawUsage === undefined
          ? undefined
          : {
            inputTokens: typeof rawUsage.input_tokens === 'number' ? rawUsage.input_tokens : 0,
            outputTokens: typeof rawUsage.output_tokens === 'number' ? rawUsage.output_tokens : 0,
          }
        return {
          text: typeof response.text === 'string' ? response.text : '',
          toolCalls,
          ...(usage === undefined ? {} : { usage }),
        }
      },
    }
    const self = this

    const journal: Pick<HubEventStore, 'readLatest'> = {
      readLatest: (before, filter, limit = 100, maxBytes = 48 * 1024): HubEventReverseRead => {
        const safeLimit = Math.max(1, Math.min(100, Math.trunc(limit)))
        const safeMaxBytes = Math.max(256, Math.min(48 * 1024, Math.trunc(maxBytes)))
        const workspaceIds = filter.workspaceIds
        const sessionIds = filter.sessionIds ?? []
        const rawEntries: Array<{ readonly workspaceId: string; readonly sessionId: string; readonly record: LocalSessionRecord }> = []
        if (this.host.readSessionRecords !== undefined) {
          for (const wsId of workspaceIds) {
            const targetSessions = sessionIds.length > 0
              ? sessionIds
              : (this.workspacesSnapshot().find(ws => ws.id === wsId)?.sessions ?? [])
                .flatMap(row => (isRecord(row) && typeof row.id === 'string' && row.id ? [row.id] : []))
            for (const sid of targetSessions) {
              for (const record of this.host.readSessionRecords(wsId, sid)) {
                rawEntries.push({ workspaceId: wsId, sessionId: sid, record })
              }
            }
          }
        }
        const upper = parseLocalRecordCursor(before, rawEntries.length)
        const events: HubEvent[] = []
        let bytes = 2
        let hasMore = false
        let nextUpper = upper
        for (let index = upper - 1; index >= 0; index -= 1) {
          if (events.length >= safeLimit) {
            hasMore = true
            break
          }
          const entry = rawEntries[index]!
          const sanitized = sanitizeLocalRecordPayload(entry.record.payload)
          const seq = index + 1
          const cursor = `${LOCAL_RECORD_CURSOR_PREFIX}${index}`
          let event: HubEvent = {
            sequence: seq,
            event_id: `local-rec-${entry.sessionId}-${seq}`,
            workspace_id: entry.workspaceId,
            session_id: entry.sessionId,
            type: entry.record.type,
            payload: sanitized.payload,
            occurred_at: entry.record.occurred_at,
            cursor,
          }
          let size = utf8ByteLength(JSON.stringify(event)) + 1
          if (size > safeMaxBytes) {
            // Oversized individual record never wedges paging: emit bounded stub with truncated:true.
            event = {
              ...event,
              payload: { truncated: true, text: '[record exceeded page byte budget]' },
            }
            size = utf8ByteLength(JSON.stringify(event)) + 1
          }
          if (events.length > 0 && bytes + size > safeMaxBytes) {
            hasMore = true
            break
          }
          events.push(event)
          bytes += size
          nextUpper = index
        }
        if (nextUpper > 0 && !hasMore && events.length >= safeLimit) hasMore = true
        return {
          events,
          ...(hasMore ? { before: `${LOCAL_RECORD_CURSOR_PREFIX}${nextUpper}` } : {}),
          hasMore,
          retentionGap: false,
          bytes,
        }
      },
    }

    const overlay = new SupervisorGrantOverlay()
    this.supervisor = createHubSupervisor({
      databasePath: host.databasePath,
      identity,
      overlay,
      execute,
      risk: createProductionRiskHost({
        resolveWorkspaceRoot: workspaceId => {
          const resolved = resolveWorkspace(workspaceId)
          return resolved?.isRemote ? undefined : resolved?.projectDir
        },
        serviceControl: {
          hubStatus: async () => ({
            mode: 'local',
            hostname: this.machineHostname,
            workspaces: this.workspacesSnapshot().map(ws => ({ id: ws.id, label: ws.label, project_dir: ws.projectDir, ...(ws.isRemote ? { remote_host: ws.remoteHost } : {}) })),
          }),
        },
      }),
      resolveWorkspaceRoot: workspaceId => {
        const resolved = resolveWorkspace(workspaceId)
        return resolved?.isRemote ? undefined : resolved?.projectDir
      },
      ...(host.webResearch === undefined ? {} : { webResearch: host.webResearch }),
      onDotsChanged: (_owner, dots) => {
        if (!this.closed) this.host.broadcast('superagent_event', { kind: 'dots', dots })
      },
      onInboxPosted: (_owner, item, unreadCount) => {
        if (!this.closed) this.host.broadcast('superagent_event', { kind: 'inbox', item, unread_count: unreadCount })
      },
      workspaces,
      backend,
      journal,
      events: {
        read: () => ({ events: [], throughSequence: this.eventSeq, hasMore: false }),
        watermark: () => this.eventSeq,
        onEvents: observer => {
          this.eventObservers.add(observer)
          return () => { this.eventObservers.delete(observer) }
        },
      },
      model: modelPort,
      modelSetSessionOnly: true,
      configStatus: () => (this.currentConfig === null
        ? { status: 'unconfigured', message: 'Choose a model first with /model.' }
        : { status: 'configured' }),
      ...(host.persona === undefined ? {} : { persona: host.persona }),
      isHubOwner: userId => userId === LOCAL_OWNER_ID,
      autopilot: { checkInMs: 0 },
      clock: this.clock,
      ...(host.onError === undefined ? {} : { onError: host.onError }),
    })

    const privateThread = this.supervisor.threads.privateFor(LOCAL_OWNER_PRINCIPAL)
    this.threadId = privateThread.id
    this.supervisor.threads.access(this.threadId, LOCAL_OWNER_PRINCIPAL)
    this.hydrateTouchedSessions()

    this.supervisor.attachSink({
      send: (_principalIds, _type, payload) => {
        if (this.closed) return
        const now = this.clock()
        if (isRecord(payload.message)) {
          const message = normalizeMessageWire(payload.message, now)
          if (message !== undefined) {
            this.host.broadcast('superagent_event', { kind: 'message', message })
            if (message.role === 'xerxes') this.emitTasksIfChanged(false)
          }
        }
        if (isRecord(payload.step)) {
          const step = normalizeStepWire(payload.step, now)
          if (step !== undefined) {
            upsertStepList(this.liveSteps, step)
            this.host.broadcast('superagent_event', { kind: 'step', step })
          }
        }
        if (payload.activity === 'working' || payload.activity === 'idle') {
          if (payload.activity === 'working') {
            this.liveSteps = []
          }
          this.host.broadcast('superagent_event', { kind: 'status', working: payload.activity === 'working' })
          if (payload.activity === 'idle') {
            // Pick up any job_attach or session state changes that occurred during the turn.
            this.emitTasksIfChanged(false)
          }
        }
        if (isRecord(payload.confirmation)) {
          const confirmation = normalizeConfirmationWire(payload.confirmation, now)
          if (confirmation !== undefined) this.host.broadcast('superagent_event', { kind: 'confirmation', confirmation })
        }
      },
    })
  }

  private ownerCtx() {
    return { context: LOCAL_OWNER_CONTEXT, grants: LOCAL_OWNER_GRANTS }
  }

  private callWorkspaceRpc(
    ws: LocalSuperagentWorkspaceInfo | undefined,
    method: string,
    params: Readonly<Record<string, unknown>>,
    timeoutMs?: number,
  ): Promise<JsonRpcPayload> {
    if (ws?.isRemote && ws.socketPath) {
      const remoteCaller = this.host.callRemoteRpc ?? callUnixSocketDaemonRpc
      return remoteCaller(ws.socketPath, method, params, timeoutMs)
    }
    return this.host.callLocalRpc(method, params, ws?.projectDir)
  }

  private workspacesSnapshot(): readonly LocalSuperagentWorkspaceInfo[] {
    const listed = this.host.listWorkspaces()
    const base: LocalSuperagentWorkspaceInfo[] = listed.length > 0
      ? [...listed]
      : [{ id: 'local', label: basename(process.cwd()) || 'local', projectDir: process.cwd(), sessions: [] }]
    for (const remote of this.remoteWorkspaces.values()) {
      base.push({
        id: remote.id,
        label: remote.label,
        projectDir: remote.projectDir,
        sessions: remote.sessions,
        isRemote: true,
        remoteHost: remote.host,
        socketPath: remote.socketPath,
      })
    }
    return base
  }

  async refreshRemoteSessions(): Promise<void> {
    if (this.closed || this.remoteRefreshInFlight || this.remoteWorkspaces.size === 0) return
    this.remoteRefreshInFlight = true
    try {
      const remoteCaller = this.host.callRemoteRpc ?? callUnixSocketDaemonRpc
      const entries = [...this.remoteWorkspaces.values()]
      await Promise.all(entries.map(async entry => {
        try {
          let res = await remoteCaller(entry.socketPath, 'session.active_list', { project_dir: entry.projectDir, history_limit: 0 }, REMOTE_POLL_TIMEOUT_MS)
          if (res.ok === false && !Array.isArray(res.sessions)) {
            res = await remoteCaller(entry.socketPath, 'session.list', { project_dir: entry.projectDir }, REMOTE_POLL_TIMEOUT_MS)
          }
          if (this.closed) return
          const rawSessions = Array.isArray(res.sessions) ? res.sessions : []
          entry.sessions = rawSessions.filter((row): row is Record<string, unknown> => isRecord(row))
          entry.fetchedOnce = true
        } catch {
          // Keep last known sessions if the SSH tunnel hiccups transiently.
          entry.fetchedOnce = true
        }
      }))
      if (!this.closed) this.emitTasksIfChanged(false)
    } finally {
      this.remoteRefreshInFlight = false
    }
  }

  /**
   * Register currently connected Desktop SSH remote workspaces so this Mac's
   * Local Superagent can inspect and control remote sessions directly over
   * Desktop's live forwarded Unix sockets.
   */
  syncRemoteWorkspaces(params: Readonly<Record<string, unknown>> = {}): JsonRpcPayload {
    const raw = params.workspaces
    if (!Array.isArray(raw)) throw new Error('workspaces must be an array')
    if (raw.length > MAX_REMOTE_WORKSPACES) throw new Error(`at most ${MAX_REMOTE_WORKSPACES} remote workspaces may be synced`)
    const nextIds = new Set<string>()
    for (const item of raw) {
      if (!isRecord(item)) throw new Error('each remote workspace must be an object')
      const id = optionalText(item.id)
      const label = optionalText(item.label)
      const host = optionalText(item.host)
      const projectDir = optionalText(item.project_dir)
      const socketPath = optionalText(item.socket_path)
      if (!id || !/^[A-Za-z0-9_.:-]{1,128}$/.test(id)) throw new Error('invalid remote workspace id')
      if (!label || label.length > 160 || /[\x00-\x1f\x7f]/.test(label)) throw new Error('invalid remote workspace label')
      if (!host || host.length > 64 || /[\x00-\x1f\x7f]/.test(host)) throw new Error('invalid remote workspace host')
      if (!projectDir || !projectDir.startsWith('/') || projectDir.length > 4096 || /[\x00-\x1f\x7f]/.test(projectDir)) {
        throw new Error('invalid remote workspace project_dir')
      }
      if (!socketPath || !socketPath.startsWith('/') || socketPath.includes('..') || socketPath.length > 4096 || /[\x00-\x1f\x7f]/.test(socketPath)) {
        throw new Error('invalid remote workspace socket_path')
      }
      nextIds.add(id)
      const existing = this.remoteWorkspaces.get(id)
      if (existing && existing.socketPath === socketPath && existing.projectDir === projectDir) {
        this.remoteWorkspaces.set(id, { ...existing, label, host })
      } else {
        this.remoteWorkspaces.set(id, {
          id,
          label,
          host,
          projectDir,
          socketPath,
          sessions: [],
          fetchedOnce: false,
        })
      }
    }
    for (const existingId of [...this.remoteWorkspaces.keys()]) {
      if (!nextIds.has(existingId)) this.remoteWorkspaces.delete(existingId)
    }
    if (this.remoteWorkspaces.size > 0) {
      void this.refreshRemoteSessions()
    } else {
      this.emitTasksIfChanged(false)
    }
    return { ok: true, count: this.remoteWorkspaces.size }
  }

  private loadStoredConfig(): LocalSuperagentConfig | null {
    const row = this.db
      .query<ConfigRow, []>('SELECT profile, model, effort, updated_at FROM local_superagent_config WHERE id = 1')
      .get()
    if (!row) return null
    if (!this.host.profiles.get(row.profile)) return null
    const model = row.model.trim()
    if (!model) return null
    return { profile: row.profile, model, effort: row.effort ?? null }
  }

  private persistConfig(config: LocalSuperagentConfig): void {
    this.db.query(
      `INSERT INTO local_superagent_config (id, profile, model, effort, updated_at)
       VALUES (1, ?, ?, ?, ?)
       ON CONFLICT(id) DO UPDATE SET
         profile = excluded.profile,
         model = excluded.model,
         effort = excluded.effort,
         updated_at = excluded.updated_at`,
    ).run(config.profile, config.model, config.effort, this.clock())
    this.currentConfig = config
  }

  private ensureConfig(sessionKey?: string): LocalSuperagentConfig | null {
    if (this.currentConfig !== null) {
      if (this.host.profiles.get(this.currentConfig.profile)) return this.currentConfig
      this.currentConfig = null
    }
    const stored = this.loadStoredConfig()
    if (stored !== null) {
      this.currentConfig = stored
      return stored
    }
    // 1. Active session's (profile, model)
    const activeSession = this.host.activeSessionModel?.(sessionKey)
    if (activeSession?.profile && activeSession.model?.trim() && this.host.profiles.get(activeSession.profile)) {
      const chosen: LocalSuperagentConfig = {
        profile: activeSession.profile,
        model: activeSession.model.trim(),
        effort: activeSession.effort ?? null,
      }
      this.persistConfig(chosen)
      return chosen
    }
    // 2. Daemon's default active profile/model
    const activeProfile = this.host.profiles.active()
    if (activeProfile && activeProfile.model.trim()) {
      const chosen: LocalSuperagentConfig = {
        profile: activeProfile.name,
        model: activeProfile.model.trim(),
        effort: null,
      }
      this.persistConfig(chosen)
      return chosen
    }
    // 3. First profile in profileStore.list() with a non-empty model
    for (const profile of this.host.profiles.list()) {
      if (profile.model.trim()) {
        const chosen: LocalSuperagentConfig = {
          profile: profile.name,
          model: profile.model.trim(),
          effort: null,
        }
        this.persistConfig(chosen)
        return chosen
      }
    }
    return null
  }

  private readControl(): LocalSuperagentControlWire {
    const raw = this.supervisor.handlers['supervisor.control.get']!(this.ownerCtx(), {}) as Record<string, unknown>
    return normalizeControlWire(raw)
  }

  private readAutopilot(): { readonly enabled: boolean; readonly mode: 'auto' | 'observe' } {
    const raw = this.supervisor.handlers['supervisor.autopilot.get']!(this.ownerCtx(), {}) as Record<string, unknown>
    const allRow = isRecord(raw.all) ? raw.all : undefined
    if (allRow !== undefined && allRow.enabled === true) {
      return {
        enabled: true,
        mode: allRow.mode === 'observe' ? 'observe' : 'auto',
      }
    }
    const rows = Array.isArray(raw.workspaces) ? raw.workspaces : []
    const enabledWorkspace = rows.find(row => isRecord(row) && row.enabled === true)
    if (isRecord(enabledWorkspace)) {
      return {
        enabled: true,
        mode: enabledWorkspace.mode === 'observe' ? 'observe' : 'auto',
      }
    }
    if (allRow !== undefined) {
      return {
        enabled: allRow.enabled === true,
        mode: allRow.mode === 'observe' ? 'observe' : 'auto',
      }
    }
    return { enabled: false, mode: 'auto' }
  }

  private hydrateTouchedSessions(): void {
    try {
      const rows = this.db
        .query<
          { tool: string; workspace_id: string; session_id: string | null; summary: string | null; outcome: string | null; updated_at: number },
          []
        >(
          `SELECT tool, workspace_id, session_id, summary, outcome, updated_at
           FROM hub_supervisor_actions
           WHERE state IN ('accepted', 'confirmed')
           ORDER BY updated_at ASC
           LIMIT 200`,
        )
        .all()
      for (const row of rows) {
        const relation = relationForTool(row.tool)
        if (relation === undefined) continue
        let targetId = typeof row.session_id === 'string' && row.session_id.trim() ? row.session_id.trim() : undefined
        if (targetId === undefined && typeof row.outcome === 'string' && row.outcome.trim()) {
          try {
            const parsed: unknown = JSON.parse(row.outcome)
            if (isRecord(parsed)) {
              if (typeof parsed.session_id === 'string' && parsed.session_id.trim()) targetId = parsed.session_id.trim()
              else if (typeof parsed.task_id === 'string' && parsed.task_id.trim()) targetId = parsed.task_id.trim()
            }
          } catch {
            // Ignore malformed outcome JSON.
          }
        }
        if (targetId === undefined) continue
        const summaryTitle = relation === 'started' ? cleanActionSummaryTitle(row.summary) : undefined
        this.recordTouchedSession(targetId, row.workspace_id, relation, row.updated_at, summaryTitle)
      }
    } catch {
      // Table may not exist yet or be unreadable; start with empty cache.
    }
  }

  private recordTouchedSession(
    sessionId: string,
    workspaceId: string,
    relation: LocalSuperagentTaskRelation,
    touchedAt = this.clock(),
    title?: string,
  ): void {
    const previous = this.touchedSessions.get(sessionId)
    // Preserve an existing task.start title when later actions (task.stop, task.steer, goal.set, model.set) run.
    const effectiveTitle = relation === 'started' && title !== undefined
      ? title
      : previous?.title ?? title
    this.touchedSessions.delete(sessionId)
    this.touchedSessions.set(sessionId, {
      workspaceId,
      relation,
      touchedAt,
      ...(effectiveTitle === undefined ? {} : { title: effectiveTitle }),
    })
    while (this.touchedSessions.size > MAX_TOUCHED_SESSIONS) {
      const oldestKey = this.touchedSessions.keys().next().value
      if (oldestKey === undefined) break
      this.touchedSessions.delete(oldestKey)
    }
  }

  private jobTaskTouches(): ReadonlyMap<string, { readonly workspaceId: string; readonly relation: 'job'; readonly touchedAt: number; readonly title?: string }> {
    const map = new Map<string, { readonly workspaceId: string; readonly relation: 'job'; readonly touchedAt: number; readonly title?: string }>()
    try {
      for (const job of this.supervisor.abilities.jobs.listForOwner(LOCAL_OWNER_ID, 200)) {
        const objective = cleanActionSummaryTitle(job.objective)
        for (const id of [job.taskId, job.verifierTaskId]) {
          if (typeof id !== 'string' || !id) continue
          const prev = map.get(id)
          if (prev === undefined || job.updatedAt > prev.touchedAt) {
            map.set(id, {
              workspaceId: job.workspace,
              relation: 'job',
              touchedAt: job.updatedAt,
              ...(objective === undefined ? {} : { title: objective }),
            })
          }
        }
      }
    } catch {
      // Best-effort enrichment; never break open/broadcast if DB is closing.
    }
    return map
  }

  private tasksSnapshot(): readonly LocalSuperagentTaskSnapshot[] {
    const now = this.clock()
    const jobTouches = this.jobTaskTouches()
    const workspaces = this.workspacesSnapshot()
    const wsLabelById = new Map(workspaces.map(ws => [ws.id, ws.label]))
    const defaultWs = workspaces[0]
    const seenIds = new Set<string>()
    const items: LocalSuperagentTaskSnapshot[] = []
    for (const ws of workspaces) {
      for (const row of ws.sessions) {
        if (!isRecord(row) || typeof row.id !== 'string' || !row.id) continue
        seenIds.add(row.id)
        const pendingList = Array.isArray(row.pending_interactions) ? row.pending_interactions : []
        const pendingCount = typeof row.pending_interaction_count === 'number' && Number.isFinite(row.pending_interaction_count) && row.pending_interaction_count >= 0
          ? Math.trunc(row.pending_interaction_count)
          : pendingList.length
        const agents = Array.isArray(row.subagent_snapshots)
          ? row.subagent_snapshots
          : Array.isArray(row.subagents)
            ? row.subagents
            : []
        const activeSubagents = agents.filter(
          agent => isRecord(agent) && (agent.status === 'running' || agent.status === 'queued'),
        ).length
        const status = resolveTaskStatus(row, pendingCount)
        const activity = resolveTaskActivity(row)
        const directTouch = this.touchedSessions.get(row.id)
        const jobTouch = jobTouches.get(row.id)
        const relation = directTouch?.relation ?? jobTouch?.relation
        const touchedAt = directTouch?.touchedAt ?? jobTouch?.touchedAt
        items.push({
          id: row.id,
          workspace_id: ws.id,
          workspace_label: ws.label,
          title: resolveTaskTitle(row),
          status,
          model: typeof row.model === 'string' ? row.model : '',
          ...(activity === undefined ? {} : { activity }),
          active_subagents: activeSubagents,
          total_subagents: agents.length,
          pending_count: pendingCount,
          updated_at: resolveTaskUpdatedAt(row, now),
          ...(relation === undefined ? {} : { relation }),
          ...(touchedAt === undefined ? {} : { touched_at: touchedAt }),
        })
      }
    }
    // Include persisted interacted sessions and job-attached sessions even when not currently open in memory (e.g. after daemon restart).
    for (const [sessionId, touch] of this.touchedSessions.entries()) {
      if (seenIds.has(sessionId)) continue
      seenIds.add(sessionId)
      const saved = this.host.lookupSessionSummary?.(sessionId)
      const wsId = touch.workspaceId || defaultWs?.id || 'local'
      const wsLabel = wsLabelById.get(wsId) ?? defaultWs?.label ?? wsId
      const title = (saved?.title?.trim() ? saved.title.trim() : undefined)
        ?? touch.title
        ?? sessionId.slice(0, 12)
      items.push({
        id: sessionId,
        workspace_id: wsId,
        workspace_label: wsLabel,
        title,
        status: 'idle',
        model: saved?.model ?? '',
        active_subagents: 0,
        total_subagents: 0,
        pending_count: 0,
        updated_at: saved?.updated_at ?? new Date(touch.touchedAt).toISOString(),
        relation: touch.relation,
        touched_at: touch.touchedAt,
      })
    }
    for (const [sessionId, jobTouch] of jobTouches.entries()) {
      if (seenIds.has(sessionId)) continue
      seenIds.add(sessionId)
      const saved = this.host.lookupSessionSummary?.(sessionId)
      const wsId = jobTouch.workspaceId || defaultWs?.id || 'local'
      const wsLabel = wsLabelById.get(wsId) ?? defaultWs?.label ?? wsId
      const title = (saved?.title?.trim() ? saved.title.trim() : undefined)
        ?? jobTouch.title
        ?? sessionId.slice(0, 12)
      items.push({
        id: sessionId,
        workspace_id: wsId,
        workspace_label: wsLabel,
        title,
        status: 'idle',
        model: saved?.model ?? '',
        active_subagents: 0,
        total_subagents: 0,
        pending_count: 0,
        updated_at: saved?.updated_at ?? new Date(jobTouch.touchedAt).toISOString(),
        relation: jobTouch.relation,
        touched_at: jobTouch.touchedAt,
      })
    }
    items.sort((a, b) => {
      const rankDiff = taskStatusRank(a.status) - taskStatusRank(b.status)
      if (rankDiff !== 0) return rankDiff
      const aTime = a.touched_at ?? Date.parse(a.updated_at)
      const bTime = b.touched_at ?? Date.parse(b.updated_at)
      if (bTime !== aTime) return bTime - aTime
      return a.id.localeCompare(b.id)
    })
    return items
  }

  private syncTaskWatcher(tasks: readonly LocalSuperagentTaskSnapshot[]): void {
    const needsWatch = !this.closed && this.opened && tasks.some(task => task.status === 'working' || task.status === 'waiting')
    if (!needsWatch) {
      if (this.taskWatcher !== undefined) {
        clearInterval(this.taskWatcher)
        this.taskWatcher = undefined
      }
      return
    }
    if (this.taskWatcher !== undefined) return
    const timer = setInterval(() => {
      if (this.closed) {
        clearInterval(timer)
        if (this.taskWatcher === timer) this.taskWatcher = undefined
        return
      }
      this.emitTasksIfChanged(false)
      if (this.remoteWorkspaces.size > 0) void this.refreshRemoteSessions()
    }, this.taskPollMs)
    timer.unref?.()
    this.taskWatcher = timer
  }

  /** Forward a local daemon session event directly into supervisor event observers (job_review, task_idle, etc.). */
  notifyWorkspaceEvent(event: WatchEvent): void {
    if (this.closed) return
    const enriched: WatchEvent & { readonly event_id: string } = {
      ...event,
      occurred_at: event.occurred_at ?? new Date(this.clock()).toISOString(),
      event_id: `local-ev-${++this.eventSeq}`,
    }
    // Sync lastTaskStates BEFORE refreshing task snapshots so emitLifecycleTransitions
    // never fires a duplicate lifecycle event for one already delivered directly here.
    const sessionId = event.session_id
    const refreshesTasks =
      event.type === 'turn_begin' ||
      event.type === 'turn_end' ||
      event.type === 'question_request' ||
      event.type === 'approval_request' ||
      event.type === 'permission_request' ||
      (event.type === 'status_update' && 'goal_phase' in event.payload)
    if (sessionId) {
      const prev = this.lastTaskStates.get(sessionId)
      if (event.type === 'turn_end') {
        const failed = event.payload.error !== undefined || event.payload.failed === true
        this.lastTaskStates.set(sessionId, {
          status: failed ? 'failed' : 'idle',
          pendingCount: 0,
          workspaceId: event.workspace_id,
        })
      } else if (
        event.type === 'question_request' ||
        event.type === 'approval_request' ||
        event.type === 'permission_request'
      ) {
        const liveTask = this.tasksSnapshot().find(task => task.id === sessionId)
        this.lastTaskStates.set(sessionId, {
          status: liveTask?.status ?? prev?.status ?? 'waiting',
          pendingCount: Math.max(prev?.pendingCount ?? 0, liveTask?.pending_count ?? 1),
          workspaceId: event.workspace_id,
        })
      } else if (event.type === 'status_update' && 'goal_phase' in event.payload) {
        const phase = event.payload.goal_phase
        this.lastTaskStates.set(sessionId, {
          status: phase === 'blocked' ? 'blocked' : (prev?.status === 'blocked' ? 'idle' : (prev?.status ?? 'idle')),
          pendingCount: prev?.pendingCount ?? 0,
          workspaceId: event.workspace_id,
        })
      }
    }
    for (const observer of [...this.eventObservers]) {
      try { observer([enriched]) } catch (error) { this.host.onError?.(error, 'local superagent event observer') }
    }
    if (refreshesTasks) {
      this.emitTasksIfChanged(false)
    }
  }

  private emitLifecycleTransitions(tasks: readonly LocalSuperagentTaskSnapshot[]): void {
    const occurredAt = new Date(this.clock()).toISOString()
    const batch: Array<WatchEvent & { readonly event_id: string }> = []
    for (const task of tasks) {
      const prev = this.lastTaskStates.get(task.id)
      if (prev !== undefined) {
        if (prev.status === 'working' && (task.status === 'idle' || task.status === 'failed')) {
          batch.push({
            event_id: `local-ev-${++this.eventSeq}`,
            workspace_id: task.workspace_id,
            session_id: task.id,
            type: 'turn_end',
            payload: task.status === 'failed' ? { failed: true } : {},
            occurred_at: occurredAt,
          })
        }
        if (task.pending_count > prev.pendingCount) {
          batch.push({
            event_id: `local-ev-${++this.eventSeq}`,
            workspace_id: task.workspace_id,
            session_id: task.id,
            type: 'question_request',
            payload: {},
            occurred_at: occurredAt,
          })
        }
        if (task.status === 'blocked' && prev.status !== 'blocked') {
          batch.push({
            event_id: `local-ev-${++this.eventSeq}`,
            workspace_id: task.workspace_id,
            session_id: task.id,
            type: 'status_update',
            payload: { goal_phase: 'blocked' },
            occurred_at: occurredAt,
          })
        } else if (prev.status === 'blocked' && task.status !== 'blocked') {
          batch.push({
            event_id: `local-ev-${++this.eventSeq}`,
            workspace_id: task.workspace_id,
            session_id: task.id,
            type: 'status_update',
            payload: { goal_phase: 'active' },
            occurred_at: occurredAt,
          })
        }
      }
      this.lastTaskStates.set(task.id, { status: task.status, pendingCount: task.pending_count, workspaceId: task.workspace_id })
    }
    if (batch.length === 0) return
    for (const observer of [...this.eventObservers]) {
      try { observer(batch) } catch (error) { this.host.onError?.(error, 'local superagent lifecycle event') }
    }
  }

  private emitTasksIfChanged(force: boolean): void {
    if (this.closed) return
    const tasks = this.tasksSnapshot()
    this.emitLifecycleTransitions(tasks)
    const digest = JSON.stringify(tasks)
    if (force || digest !== this.lastTasksDigest) {
      this.lastTasksDigest = digest
      this.host.broadcast('superagent_event', { kind: 'tasks', tasks })
    }
    this.syncTaskWatcher(tasks)
  }

  private readDots(includeRetired = false): DotWire[] {
    return this.supervisor.abilities.dots
      .list(LOCAL_OWNER_ID, includeRetired)
      .map(dot => dotToWire(dot, this.supervisor.abilities.dots.listMemory(LOCAL_OWNER_ID, dot.id).length))
  }

  private distillOwnerMemory(userText: string): void {
    try {
      const candidates = extractMemoryCandidates(userText)
      for (const candidate of candidates) {
        this.supervisor.abilities.memory.put(LOCAL_OWNER_ID, {
          key: candidate.key,
          kind: candidate.kind,
          text: candidate.text,
          tags: candidate.tags,
          source: candidate.source,
        })
      }
    } catch (error) {
      this.host.onError?.(error, 'local superagent auto-distill')
    }
  }

  open(params: Readonly<Record<string, unknown>> = {}): JsonRpcPayload {
    this.opened = true
    if (this.remoteWorkspaces.size > 0) {
      void this.refreshRemoteSessions()
    }
    const sessionKey = optionalText(params.session_key)
    const config = this.ensureConfig(sessionKey)
    const now = this.clock()
    const requestedDotId = optionalText(params.dot_id)
    let activeDot: DotWire | null = null
    let targetThreadId = this.threadId
    if (requestedDotId !== undefined) {
      const dot = this.supervisor.abilities.dots.get(LOCAL_OWNER_ID, requestedDotId)
      if (dot === undefined) {
        throw new Error(`Dot not found: ${requestedDotId}`)
      }
      this.supervisor.threads.dotFor(LOCAL_OWNER_ID, dot.threadId, dot.name)
      this.supervisor.threads.access(dot.threadId, LOCAL_OWNER_PRINCIPAL)
      targetThreadId = dot.threadId
      activeDot = dotToWire(dot, this.supervisor.abilities.dots.listMemory(LOCAL_OWNER_ID, dot.id).length)
    }
    const snapshot = this.supervisor.handlers['supervisor.thread.open']!(
      this.ownerCtx(),
      { thread_id: targetThreadId },
    ) as Record<string, unknown>

    const messages = (Array.isArray(snapshot.messages) ? snapshot.messages : [])
      .flatMap(item => (isRecord(item) ? [normalizeMessageWire(item, now)].filter((m): m is LocalSuperagentMessageWire => m !== undefined) : []))
    const confirmations = (Array.isArray(snapshot.confirmations) ? snapshot.confirmations : [])
      .flatMap(item => (isRecord(item) ? [normalizeConfirmationWire(item, now)].filter((c): c is LocalSuperagentConfirmationWire => c !== undefined) : []))
    const steps: LocalSuperagentStepWire[] = []
    if (targetThreadId === this.threadId && this.liveSteps.length > 0) {
      steps.push(...this.liveSteps)
    } else if (Array.isArray(snapshot.steps)) {
      for (const item of snapshot.steps) {
        if (!isRecord(item)) continue
        const normalized = normalizeStepWire(item, now)
        if (normalized !== undefined) upsertStepList(steps, normalized)
      }
    }
    const workspaces = this.workspacesSnapshot().map(ws => ({
      id: ws.id,
      label: ws.label,
      health: 'online' as const,
      project_dir: ws.projectDir,
      session_count: ws.sessions.length,
    }))
    const tasks = this.tasksSnapshot()
    for (const task of tasks) {
      if (!this.lastTaskStates.has(task.id)) {
        this.lastTaskStates.set(task.id, { status: task.status, pendingCount: task.pending_count, workspaceId: task.workspace_id })
      }
    }
    this.lastTasksDigest = JSON.stringify(tasks)
    this.syncTaskWatcher(tasks)

    return {
      ok: true,
      hostname: this.machineHostname,
      config,
      messages,
      confirmations,
      working: snapshot.busy === true,
      steps,
      workspaces,
      tasks,
      dots: this.readDots(false),
      inbox_unread: this.supervisor.abilities.dots.unreadInboxCount(LOCAL_OWNER_ID),
      active_dot: activeDot,
      autopilot: this.readAutopilot(),
      control: this.readControl(),
    }
  }

  async send(params: Readonly<Record<string, unknown>>): Promise<JsonRpcPayload> {
    const text = optionalText(params.text)
    if (!text) return { ok: true, accepted: false, error: 'Message text is required.' }
    const sessionKey = optionalText(params.session_key)
    const config = this.ensureConfig(sessionKey)
    if (config === null) {
      return { ok: true, accepted: false, error: 'No local model is configured. Type /model to pick one.' }
    }
    const requestedDotId = optionalText(params.dot_id)
    if (requestedDotId !== undefined) {
      const dot = this.supervisor.abilities.dots.get(LOCAL_OWNER_ID, requestedDotId)
      if (dot === undefined) {
        return { ok: true, accepted: false, error: `Dot not found: ${requestedDotId}` }
      }
      if (dot.status === 'retired') {
        return { ok: true, accepted: false, error: `Dot "${dot.name}" is retired.` }
      }
      void this.supervisor
        .runDotTurn(dot, text, { trigger: false, requester: LOCAL_OWNER_PRINCIPAL })
        .catch(error => this.host.onError?.(error, 'local superagent dot turn'))
      return { ok: true, accepted: true, dot_id: dot.id }
    }
    try {
      const result = await this.supervisor.handlers['supervisor.message.submit']!(this.ownerCtx(), {
        thread_id: this.threadId,
        text,
        message_id: randomUUID(),
        source: 'text',
      }) as Record<string, unknown>
      this.distillOwnerMemory(text)
      const message = isRecord(result.message) ? result.message : undefined
      const messageId = typeof message?.id === 'string' ? message.id : undefined
      return {
        ok: true,
        accepted: true,
        ...(messageId === undefined ? {} : { message_id: messageId }),
      }
    } catch (error) {
      return {
        ok: true,
        accepted: false,
        error: error instanceof Error ? error.message : String(error),
      }
    }
  }

  async cancel(params: Readonly<Record<string, unknown>> = {}): Promise<JsonRpcPayload> {
    const requestedDotId = optionalText(params.dot_id)
    let targetThreadId = this.threadId
    if (requestedDotId !== undefined) {
      const dot = this.supervisor.abilities.dots.get(LOCAL_OWNER_ID, requestedDotId)
      if (dot !== undefined) targetThreadId = dot.threadId
    }
    const result = await this.supervisor.handlers['supervisor.turn.cancel']!(this.ownerCtx(), {
      thread_id: targetThreadId,
    }) as Record<string, unknown>
    return { ok: true, cancelled: result.cancelled === true }
  }

  async respond(params: Readonly<Record<string, unknown>>): Promise<JsonRpcPayload> {
    const confirmationId = optionalText(params.confirmation_id)
    const decision = params.decision
    if (!confirmationId) throw new Error('confirmation_id is required')
    if (decision !== 'confirm' && decision !== 'cancel') throw new Error("decision must be 'confirm' or 'cancel'")
    const result = await this.supervisor.handlers['supervisor.confirmation.respond']!(this.ownerCtx(), {
      confirmation_id: confirmationId,
      decision,
    }) as Record<string, unknown>
    const confirmation = isRecord(result.confirmation) ? result.confirmation : undefined
    const state = typeof confirmation?.state === 'string' ? confirmation.state : decision === 'confirm' ? 'confirmed' : 'cancelled'
    if (confirmation !== undefined) {
      const normalized = normalizeConfirmationWire(confirmation, this.clock())
      if (normalized !== undefined) this.host.broadcast('superagent_event', { kind: 'confirmation', confirmation: normalized })
    }
    return { ok: true, state }
  }

  async config(params: Readonly<Record<string, unknown>> = {}): Promise<JsonRpcPayload> {
    const hasUpdate = params.profile !== undefined || params.model !== undefined || params.effort !== undefined
    if (!hasUpdate) {
      return { ok: true, config: this.ensureConfig(optionalText(params.session_key)) }
    }
    const existing = this.ensureConfig(optionalText(params.session_key))
    const profileName = optionalText(params.profile) ?? existing?.profile
    if (!profileName) throw new Error('Choose a configured provider profile')
    const storedProfile = this.host.profiles.get(profileName)
    if (!storedProfile) throw new Error(`No provider profile named ${profileName}`)
    const modelName = optionalText(params.model) ?? (params.profile === undefined ? existing?.model : undefined) ?? storedProfile.model.trim()
    if (!modelName || modelName.length > 512) throw new Error('Choose a valid model ID')
    if (!profileAcceptsModel(storedProfile, modelName)) {
      throw new Error(`Provider ${storedProfile.name} cannot serve ${modelName}`)
    }
    let effort: string | null = existing?.effort ?? null
    const effortExplicit = params.effort !== undefined
    if (effortExplicit) {
      if (params.effort === null || params.effort === '') effort = null
      else if (typeof params.effort === 'string' && params.effort.trim().length <= 64) effort = params.effort.trim()
      else throw new Error('effort must be a short string or null')
    }
    if (effort !== null && this.host.reasoningLevels !== undefined) {
      const levels = await this.host.reasoningLevels(modelName, storedProfile)
      const resolved = resolveEffort(levels, effort)
      if (resolved === undefined) {
        if (effortExplicit) {
          const offered = selectableEfforts(levels)
          throw new Error(
            `Unsupported thinking effort for ${modelName}: ${effort}${offered.length ? ` (offered: ${offered.join(', ')})` : ''}`,
          )
        }
        // Switching to a model that does not support the previous model's effort clears stale effort cleanly.
        effort = null
      } else {
        effort = resolved
      }
    }
    const updated: LocalSuperagentConfig = { profile: storedProfile.name, model: modelName, effort }
    this.persistConfig(updated)
    this.host.broadcast('superagent_event', { kind: 'config', config: updated })
    return { ok: true, config: updated }
  }

  async list(params: Readonly<Record<string, unknown>>): Promise<JsonRpcPayload> {
    const kind = params.kind
    if (kind === 'jobs') {
      const res = await this.supervisor.handlers['supervisor.jobs.list']!(this.ownerCtx(), {}) as Record<string, unknown>
      return { ok: true, jobs: Array.isArray(res.jobs) ? res.jobs : [] }
    }
    if (kind === 'memory') {
      const res = await this.supervisor.handlers['supervisor.memory.list']!(this.ownerCtx(), {}) as Record<string, unknown>
      return { ok: true, entries: Array.isArray(res.entries) ? res.entries : [] }
    }
    if (kind === 'schedules') {
      const res = await this.supervisor.handlers['supervisor.schedules.list']!(this.ownerCtx(), {}) as Record<string, unknown>
      return { ok: true, schedules: Array.isArray(res.schedules) ? res.schedules : [] }
    }
    if (kind === 'control') {
      return { ok: true, control: this.readControl() }
    }
    if (kind === 'autopilot') {
      return { ok: true, autopilot: this.readAutopilot() }
    }
    if (kind === 'dots') {
      return { ok: true, dots: this.readDots(params.include_retired === true) }
    }
    if (kind === 'watches') {
      const dotId = optionalText(params.dot_id)
      return {
        ok: true,
        watches: this.supervisor.abilities.watches.list(LOCAL_OWNER_ID, dotId).map(watchToWire),
      }
    }
    if (kind === 'inbox') {
      const unreadOnly = params.unread_only === true
      const limit = typeof params.limit === 'number' && Number.isInteger(params.limit) && params.limit >= 1 && params.limit <= 200
        ? params.limit
        : 50
      return {
        ok: true,
        items: this.supervisor.abilities.dots.listInbox(LOCAL_OWNER_ID, { unreadOnly, limit }).map(inboxToWire),
        unread_count: this.supervisor.abilities.dots.unreadInboxCount(LOCAL_OWNER_ID),
      }
    }
    throw new Error("kind must be 'jobs', 'memory', 'schedules', 'control', 'autopilot', 'dots', 'watches', or 'inbox'")
  }

  async control(params: Readonly<Record<string, unknown>>): Promise<JsonRpcPayload> {
    let controlResult: LocalSuperagentControlWire | undefined
    let autopilotResult: { readonly enabled: boolean; readonly mode: 'auto' | 'observe' } | undefined
    let dotResult: DotWire | undefined
    let watchResult: Readonly<Record<string, unknown>> | undefined
    let unreadCountResult: number | undefined
    if (typeof params.paused === 'boolean') {
      const current = this.readControl()
      const updated = await this.supervisor.handlers['supervisor.control.set']!(this.ownerCtx(), {
        revision: current.revision,
        paused: params.paused,
      }) as Record<string, unknown>
      controlResult = normalizeControlWire(updated)
    }
    if (isRecord(params.autopilot)) {
      const workspaceId = optionalText(params.autopilot.workspace_id) ?? '*'
      const enabled = params.autopilot.enabled
      if (typeof enabled !== 'boolean') throw new Error('autopilot.enabled must be a boolean')
      const mode = params.autopilot.mode
      if (mode !== undefined && mode !== 'auto' && mode !== 'observe') throw new Error("autopilot.mode must be 'auto' or 'observe'")
      await this.supervisor.handlers['supervisor.autopilot.set']!(this.ownerCtx(), {
        workspace_id: workspaceId,
        enabled,
        ...(mode === undefined ? {} : { mode }),
      })
      autopilotResult = this.readAutopilot()
    }
    if (isRecord(params.dot)) {
      const dotId = optionalText(params.dot.id)
      const action = optionalText(params.dot.action)
      if (!dotId) throw new Error('dot.id is required')
      if (action === 'pause') {
        const updated = this.supervisor.abilities.dots.pause(LOCAL_OWNER_ID, dotId)
        dotResult = dotToWire(updated, this.supervisor.abilities.dots.listMemory(LOCAL_OWNER_ID, updated.id).length)
      } else if (action === 'resume') {
        const updated = this.supervisor.abilities.dots.resume(LOCAL_OWNER_ID, dotId)
        dotResult = dotToWire(updated, this.supervisor.abilities.dots.listMemory(LOCAL_OWNER_ID, updated.id).length)
      } else if (action === 'retire') {
        const updated = this.supervisor.abilities.dots.retire(LOCAL_OWNER_ID, dotId)
        dotResult = dotToWire(updated, this.supervisor.abilities.dots.listMemory(LOCAL_OWNER_ID, updated.id).length)
      } else if (action === 'wake_now') {
        const target = this.supervisor.abilities.dots.get(LOCAL_OWNER_ID, dotId)
        if (target === undefined) throw new Error(`Dot not found: ${dotId}`)
        if (target.status === 'retired') throw new Error('Cannot wake a retired Dot')
        void this.supervisor
          .runDotTurn(
            target,
            'Manual wake triggered by the owner: review your charter, isolated memory, and watched state. Report what matters or reply [SILENT_NOOP] if nothing needs attention.',
            { trigger: true, requester: LOCAL_OWNER_PRINCIPAL },
          )
          .catch(error => this.host.onError?.(error, 'local superagent dot wake'))
        dotResult = dotToWire(target, this.supervisor.abilities.dots.listMemory(LOCAL_OWNER_ID, target.id).length)
      } else {
        throw new Error("dot.action must be 'pause', 'resume', 'retire', or 'wake_now'")
      }
      this.host.broadcast('superagent_event', { kind: 'dots', dots: this.readDots(false) })
    }
    if (isRecord(params.watch)) {
      const watchId = optionalText(params.watch.id)
      const action = optionalText(params.watch.action)
      if (!watchId) throw new Error('watch.id is required')
      if (action === 'toggle') {
        if (typeof params.watch.enabled !== 'boolean') throw new Error('watch.enabled must be a boolean')
        watchResult = { watch: watchToWire(this.supervisor.abilities.watches.toggle(LOCAL_OWNER_ID, watchId, params.watch.enabled)) }
      } else if (action === 'remove') {
        watchResult = { removed: this.supervisor.abilities.watches.remove(LOCAL_OWNER_ID, watchId) }
      } else if (action === 'check_now') {
        const checked = await this.supervisor.abilities.watches.checkNow(LOCAL_OWNER_ID, watchId)
        watchResult = {
          watch: watchToWire(checked.watch),
          changed: checked.changed,
          baseline: checked.baseline,
          fingerprint: checked.fingerprint,
          preview: checked.preview,
          ...(checked.error === undefined ? {} : { error: checked.error }),
        }
      } else {
        throw new Error("watch.action must be 'toggle', 'remove', or 'check_now'")
      }
    }
    if (typeof params.inbox_read === 'string' && params.inbox_read.trim() !== '') {
      const targetId = params.inbox_read.trim()
      this.supervisor.abilities.dots.markInboxRead(LOCAL_OWNER_ID, targetId === 'all' ? undefined : targetId)
      unreadCountResult = this.supervisor.abilities.dots.unreadInboxCount(LOCAL_OWNER_ID)
    }
    return {
      ok: true,
      ...(controlResult === undefined ? {} : { control: controlResult }),
      ...(autopilotResult === undefined ? {} : { autopilot: autopilotResult }),
      ...(dotResult === undefined ? {} : { dot: dotResult, dots: this.readDots(false) }),
      ...(watchResult === undefined ? {} : { watch: watchResult }),
      ...(unreadCountResult === undefined ? {} : { unread_count: unreadCountResult }),
    }
  }

  close(): void {
    if (this.closed) return
    this.closed = true
    if (this.taskWatcher !== undefined) {
      clearInterval(this.taskWatcher)
      this.taskWatcher = undefined
    }
    try { this.supervisor.close() } finally { this.db.close() }
  }
}

function mapLocalCommandError(action: HubCommandAction, response: Readonly<Record<string, unknown>>): { code: HubErrorCode; message: string } {
  const rawCode = typeof response.code === 'string' ? response.code : ''
  const rawMessage = typeof response.error === 'string' && response.error.trim()
    ? response.error.trim()
    : `${COMMAND_SPECS[action].method} failed`
  const message = rawMessage.length > 300 ? `${rawMessage.slice(0, 297)}...` : rawMessage
  if (rawCode === 'forbidden' || rawCode === 'read_only') return { code: 'forbidden', message }
  if (rawCode === 'turn-active') return { code: 'conflict', message }
  if (COMMAND_SPECS[action].interaction) return { code: 'interaction_already_resolved', message }
  if (rawCode.includes('not-found') || rawCode.includes('not_found')) return { code: 'not_found', message }
  return { code: 'invalid_request', message }
}

function normalizeCommandResult(
  action: HubCommandAction,
  response: Readonly<Record<string, unknown>>,
  sessionId: string | undefined,
): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  for (const key of ['duplicate', 'delivered', 'cancelled', 'connected'] as const) {
    if (typeof response[key] === 'boolean') out[key] = response[key]
  }
  if (action === 'session.open') {
    const session = response.session
    const id = isRecord(session) && typeof session.id === 'string' && session.id
      ? session.id
      : typeof response.session_id === 'string' && response.session_id
        ? response.session_id
        : undefined
    if (id !== undefined) {
      out.session_id = id
      out.task_id = id
    }
  } else if (action === 'turn.submit') {
    if (sessionId !== undefined) {
      out.session_id = sessionId
      out.task_id = sessionId
    }
  } else if (action === 'turn.steer') {
    if (typeof out.delivered !== 'boolean') out.delivered = response.ok === true
  } else if (action === 'turn.cancel') {
    if (typeof out.cancelled !== 'boolean') out.cancelled = response.ok === true
  } else if (action === 'model.set') {
    if (typeof response.model === 'string') out.model = response.model
  } else if (action === 'acp.reconnect' || action === 'acp.connect') {
    for (const key of ['agent_id', 'name'] as const) {
      if (typeof response[key] === 'string') out[key] = response[key]
    }
    if (isRecord(response.binding)) {
      if (typeof out.agent_id !== 'string' && typeof response.binding.agent_id === 'string') out.agent_id = response.binding.agent_id
      if (typeof out.name !== 'string' && typeof response.binding.name === 'string') out.name = response.binding.name
      if (typeof out.connected !== 'boolean' && typeof response.binding.connected === 'boolean') out.connected = response.binding.connected
    }
    if (sessionId !== undefined) {
      out.session_id = sessionId
      out.task_id = sessionId
    }
  }
  return out
}
