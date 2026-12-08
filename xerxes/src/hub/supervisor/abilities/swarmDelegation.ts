// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { redactString } from '../../../security/redact.js'
import type { CommandBackend } from '../../commandRouter.js'
import { isRecord } from '../../protocol.js'
import type { PoolCallResult } from '../../runtimePool.js'

export const DELEGATED_RUNTIMES = ['xerxes', 'claude-code', 'codex', 'antigravity'] as const
export type DelegatedRuntime = (typeof DELEGATED_RUNTIMES)[number]

export interface ThinClientTurnPayload {
  /** Must be `true` for Antigravity thin-client turns (verbatim human-authored input only). */
  readonly userAuthored?: boolean
  readonly systemPrompt?: string
  readonly hiddenInstructions?: string
  readonly injectedContext?: string
  readonly supervisorOverlay?: string
  readonly injectedSkills?: readonly string[]
  readonly forgedAction?: boolean
}

export interface InstalledAcpRuntimeSummary {
  readonly id: string
  readonly name: string
  readonly installed: boolean
  readonly connected: boolean
}

export interface WorkspaceProfileSummary {
  readonly name: string
  readonly label: string
  readonly provider: string
  readonly default_model: string | null
}

export interface WorkspaceRuntimeSummary {
  readonly workspace_id: string
  readonly online: boolean
  readonly active_runtime: DelegatedRuntime
  readonly thin_client: boolean
  readonly runtime_ready: boolean
  readonly model: string | null
  readonly provider: string | null
  readonly daemon_protocol: number | null
  readonly active_subagents: number
  readonly installed_acp_runtimes: readonly InstalledAcpRuntimeSummary[]
  readonly profiles: readonly WorkspaceProfileSummary[]
  readonly capabilities: readonly string[]
  readonly untrusted: true
  readonly error?: string
}

export interface SwarmMemberSummary {
  readonly name: string
  readonly state: string
  readonly model: string | null
}

export interface SwarmMessageSummary {
  readonly seq: number
  readonly agent: string
  readonly channel: string
  readonly text: string
  readonly time: string | null
}

export interface WorkspaceSwarmSummary {
  readonly workspace_id: string
  readonly online: boolean
  readonly active: boolean
  readonly session_id: string | null
  readonly title: string | null
  readonly head: number
  readonly members: readonly SwarmMemberSummary[]
  readonly messages: readonly SwarmMessageSummary[]
  readonly truncated: boolean
  readonly untrusted: true
  readonly error?: string
}

export interface InspectSwarmOptions {
  readonly sessionId?: string
  readonly limit?: number
  readonly maxBytes?: number
  readonly signal?: AbortSignal
}

const INSPECT_TIMEOUT_MS = 8_000
const MAX_SWARM_MESSAGES_LIMIT = 50
const DEFAULT_SWARM_MESSAGES_LIMIT = 20
export const MAX_SWARM_BOARD_BYTES = 16 * 1024
const MAX_MESSAGE_TEXT_CHARS = 2000
const MAX_MEMBERS = 64
const MAX_ACP_RUNTIMES = 24
const MAX_PROFILES = 64
const MAX_CAPABILITIES = 48

function clipText(value: string, maxChars: number): string {
  const clean = redactString(value).replace(/\0/g, '').trim()
  return clean.length <= maxChars ? clean : `${clean.slice(0, Math.max(0, maxChars - 1))}…`
}

function optionalClippedString(value: unknown, maxChars = 160): string | null {
  if (typeof value !== 'string') return null
  const clipped = clipText(value, maxChars)
  return clipped === '' ? null : clipped
}

function normalizeRuntimeId(value: string): DelegatedRuntime | undefined {
  const lower = value.trim().toLowerCase()
  if (lower === 'xerxes' || lower === 'native') return 'xerxes'
  if (lower === 'claude-code' || lower === 'claude') return 'claude-code'
  if (lower === 'codex') return 'codex'
  if (lower === 'antigravity' || lower === 'agy') return 'antigravity'
  return undefined
}

/**
 * Validates a delegated runtime identifier.
 * When `runtime` is `undefined`, returns `'xerxes'`. Rejects unknown or empty runtime strings.
 */
export function validateDelegatedRuntime(runtime?: string): DelegatedRuntime {
  if (runtime === undefined) return 'xerxes'
  const trimmed = runtime.trim().toLowerCase()
  if ((DELEGATED_RUNTIMES as readonly string[]).includes(trimmed)) {
    return trimmed as DelegatedRuntime
  }
  throw new Error(
    `Unsupported delegated runtime '${runtime}'; allowed runtimes: ${DELEGATED_RUNTIMES.join(', ')}`,
  )
}

/** Returns true when `runtime` is the Antigravity thin-client runtime. */
export function isThinClientRuntime(runtime: string | undefined): runtime is 'antigravity' {
  return runtime !== undefined && runtime.trim().toLowerCase() === 'antigravity'
}

/**
 * Hard Antigravity thin-client isolation invariant:
 * Antigravity turns MUST be verbatim human-authored (`userAuthored === true`) and MUST NEVER
 * receive injected supervisor system prompts, hidden instructions, skills, or forged actions.
 */
export function assertThinClientIsolation(runtime: string | undefined, payload: ThinClientTurnPayload): void {
  if (!isThinClientRuntime(runtime)) return
  if (payload.userAuthored !== true) {
    throw new Error('Antigravity thin-client violation: only verbatim human-authored turns (userAuthored === true) may be forwarded')
  }
  if (payload.forgedAction === true) {
    throw new Error('Antigravity thin-client violation: forged supervisor actions are forbidden')
  }
  const injectedFields: readonly [string, string | undefined][] = [
    ['systemPrompt', payload.systemPrompt],
    ['hiddenInstructions', payload.hiddenInstructions],
    ['injectedContext', payload.injectedContext],
    ['supervisorOverlay', payload.supervisorOverlay],
  ]
  for (const [field, value] of injectedFields) {
    if (typeof value === 'string' && value.trim() !== '') {
      throw new Error(`Antigravity thin-client violation: '${field}' cannot be injected into Antigravity turns`)
    }
  }
  if (Array.isArray(payload.injectedSkills) && payload.injectedSkills.length > 0) {
    throw new Error('Antigravity thin-client violation: Xerxes skills or instructions cannot be injected into Antigravity turns')
  }
}

function boundedSignal(signal?: AbortSignal): AbortSignal {
  const deadline = AbortSignal.timeout(INSPECT_TIMEOUT_MS)
  return signal === undefined ? deadline : AbortSignal.any([signal, deadline])
}

async function callWithFallback(
  backend: Pick<CommandBackend, 'call'>,
  workspaceId: string,
  primaryMethod: string,
  fallbackMethod: string,
  params: Readonly<Record<string, unknown>>,
  signal: AbortSignal,
): Promise<PoolCallResult> {
  const first = await backend.call(workspaceId, primaryMethod, params, { signal, timeoutMs: INSPECT_TIMEOUT_MS })
  if (first.state === 'accepted' || first.state === 'unknown') return first
  return await backend.call(workspaceId, fallbackMethod, params, { signal, timeoutMs: INSPECT_TIMEOUT_MS })
}

function extractCapabilities(status: Readonly<Record<string, unknown>>): readonly string[] {
  const caps = new Set<string>()
  for (const [key, value] of Object.entries(status)) {
    if (key.endsWith('_supported') && value === true && caps.size < MAX_CAPABILITIES) {
      caps.add(key.slice(0, -'_supported'.length))
    }
  }
  if (Array.isArray(status.capabilities)) {
    for (const item of status.capabilities) {
      if (typeof item === 'string' && item.trim() !== '' && caps.size < MAX_CAPABILITIES) {
        caps.add(clipText(item, 64))
      }
    }
  } else if (isRecord(status.capabilities)) {
    for (const [key, value] of Object.entries(status.capabilities)) {
      if (value === true && caps.size < MAX_CAPABILITIES) {
        caps.add(clipText(key, 64))
      }
    }
  }
  return [...caps].sort()
}

function extractInstalledAcp(
  acpPayload: Readonly<Record<string, unknown>>,
): { readonly active: DelegatedRuntime | undefined; readonly runtimes: readonly InstalledAcpRuntimeSummary[] } {
  let active: DelegatedRuntime | undefined
  if (isRecord(acpPayload.active)) {
    const connected = acpPayload.active.connected !== false
    const rawId =
      typeof acpPayload.active.agent_id === 'string'
        ? acpPayload.active.agent_id
        : typeof acpPayload.active.id === 'string'
          ? acpPayload.active.id
          : typeof acpPayload.active.runtime === 'string'
            ? acpPayload.active.runtime
            : undefined
    if (connected && rawId !== undefined) {
      active = normalizeRuntimeId(rawId)
    }
  }

  const rawList = Array.isArray(acpPayload.agents)
    ? acpPayload.agents
    : Array.isArray(acpPayload.runtimes)
      ? acpPayload.runtimes
      : []

  const runtimes: InstalledAcpRuntimeSummary[] = []
  const seen = new Set<string>()
  for (const entry of rawList) {
    if (runtimes.length >= MAX_ACP_RUNTIMES) break
    if (!isRecord(entry)) continue
    const rawId =
      typeof entry.agent_id === 'string'
        ? entry.agent_id
        : typeof entry.id === 'string'
          ? entry.id
          : typeof entry.name === 'string'
            ? entry.name
            : undefined
    if (rawId === undefined) continue
    const id = clipText(rawId.toLowerCase(), 64)
    if (id === '' || seen.has(id)) continue
    seen.add(id)
    const name = optionalClippedString(entry.name ?? entry.title, 80) ?? id
    const installed = entry.installed === true || entry.available === true || entry.ready === true
    const connected = entry.connected === true || entry.active === true || (active !== undefined && normalizeRuntimeId(id) === active)
    runtimes.push({ id, name, installed, connected })
  }

  return { active, runtimes }
}

function extractProfiles(catalogPayload: Readonly<Record<string, unknown>>): readonly WorkspaceProfileSummary[] {
  const rawList = Array.isArray(catalogPayload.profiles) ? catalogPayload.profiles : []
  const profiles: WorkspaceProfileSummary[] = []
  const seen = new Set<string>()
  for (const entry of rawList) {
    if (profiles.length >= MAX_PROFILES) break
    if (!isRecord(entry)) continue
    const name = optionalClippedString(entry.name, 80)
    if (name === null || seen.has(name)) continue
    seen.add(name)
    const label = optionalClippedString(entry.label, 120) ?? name
    const provider = optionalClippedString(entry.provider, 64) ?? 'unknown'
    const defaultModel = optionalClippedString(entry.default_model ?? entry.model, 160)
    profiles.push({ name, label, provider, default_model: defaultModel })
  }
  return profiles
}

/**
 * Read-only, bounded workspace runtime & ACP fleet inspection.
 * Calls daemon `runtime.status`, `acp.agents` (with fallback to `acp.list`),
 * and `hub.models.catalog`, gracefully tolerating offline or unsupported runtimes.
 */
export async function inspectWorkspaceRuntime(
  backend: Pick<CommandBackend, 'call'>,
  workspaceId: string,
  signal?: AbortSignal,
): Promise<WorkspaceRuntimeSummary> {
  const ws = workspaceId.trim()
  if (ws === '' || ws.length > 200) throw new Error('workspaceId must be 1..200 characters')
  signal?.throwIfAborted()
  const bounded = boundedSignal(signal)

  let statusCall: PoolCallResult
  try {
    statusCall = await backend.call(ws, 'runtime.status', {}, { signal: bounded, timeoutMs: INSPECT_TIMEOUT_MS })
  } catch (error) {
    signal?.throwIfAborted()
    const message = error instanceof Error ? clipText(error.message, 240) : 'runtime.status failed'
    return {
      workspace_id: ws,
      online: false,
      active_runtime: 'xerxes',
      thin_client: false,
      runtime_ready: false,
      model: null,
      provider: null,
      daemon_protocol: null,
      active_subagents: 0,
      installed_acp_runtimes: [],
      profiles: [],
      capabilities: [],
      untrusted: true,
      error: message,
    }
  }

  const [acpCall, catalogCall] = await Promise.all([
    callWithFallback(backend, ws, 'acp.agents', 'acp.list', {}, bounded).catch(() => undefined),
    backend.call(ws, 'hub.models.catalog', {}, { signal: bounded, timeoutMs: INSPECT_TIMEOUT_MS }).catch(() => undefined),
  ])
  const profiles = catalogCall?.state === 'accepted' ? extractProfiles(catalogCall.result) : []

  if (statusCall.state !== 'accepted') {
    const acp = acpCall?.state === 'accepted' ? extractInstalledAcp(acpCall.result) : { active: undefined, runtimes: [] }
    const activeRuntime = acp.active ?? 'xerxes'
    return {
      workspace_id: ws,
      online: false,
      active_runtime: activeRuntime,
      thin_client: isThinClientRuntime(activeRuntime),
      runtime_ready: false,
      model: null,
      provider: null,
      daemon_protocol: null,
      active_subagents: 0,
      installed_acp_runtimes: acp.runtimes,
      profiles,
      capabilities: [],
      untrusted: true,
      error: clipText(statusCall.error.message, 240),
    }
  }

  const status = statusCall.result
  const acp = acpCall?.state === 'accepted' ? extractInstalledAcp(acpCall.result) : { active: undefined, runtimes: [] }
  const statusRuntime =
    typeof status.active_runtime === 'string'
      ? normalizeRuntimeId(status.active_runtime)
      : typeof status.runtime === 'string'
        ? normalizeRuntimeId(status.runtime)
        : undefined
  const activeRuntime = acp.active ?? statusRuntime ?? 'xerxes'

  const daemonProtocol =
    typeof status.daemon_protocol === 'number' && Number.isFinite(status.daemon_protocol)
      ? Math.trunc(status.daemon_protocol)
      : null
  const activeSubagents =
    typeof status.active_subagents === 'number' && Number.isFinite(status.active_subagents) && status.active_subagents >= 0
      ? Math.trunc(status.active_subagents)
      : 0

  return {
    workspace_id: ws,
    online: true,
    active_runtime: activeRuntime,
    thin_client: isThinClientRuntime(activeRuntime),
    runtime_ready: status.runtime_ready === true || status.ok === true,
    model: optionalClippedString(status.model, 120),
    provider: optionalClippedString(status.provider ?? status.provider_profile, 80),
    daemon_protocol: daemonProtocol,
    active_subagents: activeSubagents,
    installed_acp_runtimes: acp.runtimes,
    profiles,
    capabilities: extractCapabilities(status),
    untrusted: true,
  }
}

function extractMembers(raw: unknown): readonly SwarmMemberSummary[] {
  if (!Array.isArray(raw)) return []
  const members: SwarmMemberSummary[] = []
  for (const item of raw) {
    if (members.length >= MAX_MEMBERS) break
    if (!isRecord(item)) continue
    const name = optionalClippedString(item.name ?? item.id, 64)
    if (name === null) continue
    const state = optionalClippedString(item.state ?? item.status, 32) ?? 'unknown'
    const model = optionalClippedString(item.model, 120)
    members.push({ name, state, model })
  }
  return members
}

function extractBoundedMessages(
  raw: unknown,
  limit: number,
  maxBytes: number,
): { readonly messages: readonly SwarmMessageSummary[]; readonly truncated: boolean } {
  if (!Array.isArray(raw)) return { messages: [], truncated: false }
  let truncated = raw.length > limit
  const candidates = raw.slice(-limit)
  const parsed: SwarmMessageSummary[] = []

  for (const item of candidates) {
    if (!isRecord(item)) continue
    const seq = typeof item.seq === 'number' && Number.isFinite(item.seq) ? Math.trunc(item.seq) : 0
    const agent = optionalClippedString(item.agent ?? item.author, 64) ?? 'unknown'
    const channel = optionalClippedString(item.channel, 64) ?? 'main'
    const rawText = typeof item.text === 'string' ? item.text : ''
    const wasClipped = rawText.length > MAX_MESSAGE_TEXT_CHARS
    if (wasClipped) truncated = true
    const text = clipText(rawText, MAX_MESSAGE_TEXT_CHARS)
    const time = optionalClippedString(item.time ?? item.timestamp, 64)
    parsed.push({ seq, agent, channel, text, time })
  }

  // Keep the newest messages within the strict byte budget (max 16 KiB).
  const keptReversed: SwarmMessageSummary[] = []
  let usedBytes = 2 // JSON array brackets `[]`
  for (let index = parsed.length - 1; index >= 0; index--) {
    const message = parsed[index]!
    const entryBytes = Buffer.byteLength(JSON.stringify(message), 'utf8') + (keptReversed.length > 0 ? 1 : 0)
    if (usedBytes + entryBytes <= maxBytes) {
      keptReversed.push(message)
      usedBytes += entryBytes
      continue
    }
    truncated = true
    // If no messages have been kept yet and a single message exceeds budget, clip its text to fit.
    if (keptReversed.length === 0) {
      const overhead = Buffer.byteLength(JSON.stringify({ ...message, text: '' }), 'utf8') + 16
      const allowedTextBytes = Math.max(0, maxBytes - usedBytes - overhead)
      if (allowedTextBytes > 0) {
        const clipped: SwarmMessageSummary = {
          ...message,
          text: Buffer.from(message.text, 'utf8').subarray(0, allowedTextBytes).toString('utf8'),
        }
        if (Buffer.byteLength(JSON.stringify(clipped), 'utf8') + usedBytes <= maxBytes) {
          keptReversed.push(clipped)
        }
      }
    }
    break
  }

  keptReversed.reverse()
  return { messages: keptReversed, truncated }
}

/**
 * Read-only, bounded Immortals Swarm inspection across workspaces.
 * Calls daemon `swarm.status` and `swarm.board` (with fallback to `swarm.read`),
 * bounding board messages to at most 16 KiB and marking all data `untrusted: true`.
 */
export async function inspectWorkspaceSwarm(
  backend: Pick<CommandBackend, 'call'>,
  workspaceId: string,
  signalOrOptions?: AbortSignal | InspectSwarmOptions,
): Promise<WorkspaceSwarmSummary> {
  const ws = workspaceId.trim()
  if (ws === '' || ws.length > 200) throw new Error('workspaceId must be 1..200 characters')

  const options: InspectSwarmOptions =
    signalOrOptions instanceof AbortSignal
      ? { signal: signalOrOptions }
      : (signalOrOptions ?? {})

  options.signal?.throwIfAborted()
  const bounded = boundedSignal(options.signal)
  const limit = Math.max(1, Math.min(Math.trunc(options.limit ?? DEFAULT_SWARM_MESSAGES_LIMIT), MAX_SWARM_MESSAGES_LIMIT))
  const maxBytes = Math.max(256, Math.min(Math.trunc(options.maxBytes ?? MAX_SWARM_BOARD_BYTES), MAX_SWARM_BOARD_BYTES))
  const baseParams: Record<string, unknown> =
    options.sessionId === undefined || options.sessionId.trim() === ''
      ? {}
      : { session_id: options.sessionId.trim() }

  let statusCall: PoolCallResult
  try {
    statusCall = await backend.call(ws, 'swarm.status', baseParams, { signal: bounded, timeoutMs: INSPECT_TIMEOUT_MS })
  } catch (error) {
    options.signal?.throwIfAborted()
    const message = error instanceof Error ? clipText(error.message, 240) : 'swarm.status failed'
    return {
      workspace_id: ws,
      online: false,
      active: false,
      session_id: null,
      title: null,
      head: 0,
      members: [],
      messages: [],
      truncated: false,
      untrusted: true,
      error: message,
    }
  }

  if (statusCall.state !== 'accepted') {
    return {
      workspace_id: ws,
      online: false,
      active: false,
      session_id: null,
      title: null,
      head: 0,
      members: [],
      messages: [],
      truncated: false,
      untrusted: true,
      error: clipText(statusCall.error.message, 240),
    }
  }

  const status = statusCall.result
  const active = status.active === true
  const sessionId = optionalClippedString(status.session_id, 160)
  const title = optionalClippedString(status.title, 160)
  let head = typeof status.head === 'number' && Number.isFinite(status.head) ? Math.trunc(status.head) : 0
  const members = extractMembers(status.members)

  let messages: readonly SwarmMessageSummary[] = []
  let truncated = false
  if (active || head > 0) {
    try {
      const boardParams: Record<string, unknown> = {
        ...baseParams,
        ...(sessionId !== null && baseParams.session_id === undefined ? { session_id: sessionId } : {}),
        limit,
      }
      const boardCall = await callWithFallback(backend, ws, 'swarm.board', 'swarm.read', boardParams, bounded)
      if (boardCall.state === 'accepted') {
        if (typeof boardCall.result.head === 'number' && Number.isFinite(boardCall.result.head)) {
          head = Math.trunc(boardCall.result.head)
        }
        const extracted = extractBoundedMessages(boardCall.result.messages, limit, maxBytes)
        messages = extracted.messages
        truncated = extracted.truncated
      }
    } catch {
      // Board read failure degrades gracefully while retaining status metadata.
    }
  }

  return {
    workspace_id: ws,
    online: true,
    active,
    session_id: sessionId,
    title,
    head,
    members,
    messages,
    truncated,
    untrusted: true,
  }
}
