// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { CommandBackend } from '../../commandRouter.js'
import { isRecord } from '../../protocol.js'
import type { PoolCallResult } from '../../runtimePool.js'
import { boundedAbort, clipText } from './storeUtils.js'

export const DELEGATED_RUNTIMES = ['xerxes', 'claude-code', 'codex', 'antigravity'] as const
export type DelegatedRuntime = (typeof DELEGATED_RUNTIMES)[number]
export const MAX_SWARM_BOARD_BYTES = 16 * 1024

export interface ThinClientTurnPayload {
  readonly userAuthored?: boolean; readonly systemPrompt?: string; readonly hiddenInstructions?: string
  readonly injectedContext?: string; readonly supervisorOverlay?: string; readonly injectedSkills?: readonly string[]; readonly forgedAction?: boolean
}
export interface InstalledAcpRuntimeSummary { readonly id: string; readonly name: string; readonly installed: boolean; readonly connected: boolean }
export interface WorkspaceProfileSummary { readonly name: string; readonly label: string; readonly provider: string; readonly default_model: string | null }
export interface WorkspaceRuntimeSummary {
  readonly workspace_id: string; readonly online: boolean; readonly active_runtime: DelegatedRuntime; readonly thin_client: boolean
  readonly runtime_ready: boolean; readonly model: string | null; readonly provider: string | null; readonly daemon_protocol: number | null
  readonly active_subagents: number; readonly installed_acp_runtimes: readonly InstalledAcpRuntimeSummary[]
  readonly profiles: readonly WorkspaceProfileSummary[]; readonly capabilities: readonly string[]; readonly untrusted: true; readonly error?: string
}
export interface SwarmMemberSummary { readonly name: string; readonly state: string; readonly model: string | null }
export interface SwarmMessageSummary { readonly seq: number; readonly agent: string; readonly channel: string; readonly text: string; readonly time: string | null }
export interface WorkspaceSwarmSummary {
  readonly workspace_id: string; readonly online: boolean; readonly active: boolean; readonly session_id: string | null
  readonly title: string | null; readonly head: number; readonly members: readonly SwarmMemberSummary[]
  readonly messages: readonly SwarmMessageSummary[]; readonly truncated: boolean; readonly untrusted: true; readonly error?: string
}
export interface InspectSwarmOptions { readonly sessionId?: string; readonly limit?: number; readonly maxBytes?: number; readonly signal?: AbortSignal }

const TIMEOUT = 8_000
const clip = (v: string, max: number): string => clipText(v, max, true)
const optStr = (v: unknown, max = 160): string | null => typeof v === 'string' ? (clip(v, max) || null) : null
const pickStr = (...vals: unknown[]): string | undefined => vals.find((v): v is string => typeof v === 'string')

const RT_ALIASES: Readonly<Record<string, DelegatedRuntime>> = {
  xerxes: 'xerxes', native: 'xerxes', 'claude-code': 'claude-code', claude: 'claude-code', codex: 'codex', antigravity: 'antigravity', agy: 'antigravity',
}
const normalizeRt = (v: string): DelegatedRuntime | undefined => RT_ALIASES[v.trim().toLowerCase()]

export function validateDelegatedRuntime(runtime?: string): DelegatedRuntime {
  if (runtime === undefined) return 'xerxes'
  const low = runtime.trim().toLowerCase()
  if ((DELEGATED_RUNTIMES as readonly string[]).includes(low)) return low as DelegatedRuntime
  throw new Error(`Unsupported delegated runtime '${runtime}'; allowed runtimes: ${DELEGATED_RUNTIMES.join(', ')}`)
}
export const isThinClientRuntime = (runtime: string | undefined): runtime is 'antigravity' => runtime !== undefined && runtime.trim().toLowerCase() === 'antigravity'

/** Hard Antigravity thin-client isolation invariant: verbatim human-authored turns only, zero injections. */
export function assertThinClientIsolation(runtime: string | undefined, payload: ThinClientTurnPayload): void {
  if (!isThinClientRuntime(runtime)) return
  if (payload.userAuthored !== true) throw new Error('Antigravity thin-client violation: only verbatim human-authored turns (userAuthored === true) may be forwarded')
  if (payload.forgedAction === true) throw new Error('Antigravity thin-client violation: forged supervisor actions are forbidden')
  for (const field of ['systemPrompt', 'hiddenInstructions', 'injectedContext', 'supervisorOverlay'] as const) {
    if (typeof payload[field] === 'string' && payload[field].trim() !== '') {
      throw new Error(`Antigravity thin-client violation: '${field}' cannot be injected into Antigravity turns`)
    }
  }
  if (Array.isArray(payload.injectedSkills) && payload.injectedSkills.length > 0) {
    throw new Error('Antigravity thin-client violation: Xerxes skills or instructions cannot be injected into Antigravity turns')
  }
}

async function callWithFallback(backend: Pick<CommandBackend, 'call'>, ws: string, a: string, b: string, params: Readonly<Record<string, unknown>>, signal: AbortSignal): Promise<PoolCallResult> {
  const first = await backend.call(ws, a, params, { signal, timeoutMs: TIMEOUT })
  return first.state === 'accepted' || first.state === 'unknown' ? first : await backend.call(ws, b, params, { signal, timeoutMs: TIMEOUT })
}

function extractCapabilities(st: Readonly<Record<string, unknown>>): readonly string[] {
  const caps = new Set<string>()
  for (const [k, v] of Object.entries(st)) if (k.endsWith('_supported') && v === true && caps.size < 48) caps.add(k.slice(0, -10))
  if (Array.isArray(st.capabilities)) { for (const x of st.capabilities) if (typeof x === 'string' && x.trim() && caps.size < 48) caps.add(clip(x, 64)) }
  else if (isRecord(st.capabilities)) { for (const [k, v] of Object.entries(st.capabilities)) if (v === true && caps.size < 48) caps.add(clip(k, 64)) }
  return [...caps].sort()
}

function extractAcp(acp: Readonly<Record<string, unknown>>) {
  const activeId = isRecord(acp.active) && acp.active.connected !== false ? pickStr(acp.active.agent_id, acp.active.id, acp.active.runtime) : undefined
  const active = activeId ? normalizeRt(activeId) : undefined
  const runtimes: InstalledAcpRuntimeSummary[] = [], seen = new Set<string>()
  for (const e of Array.isArray(acp.agents) ? acp.agents : Array.isArray(acp.runtimes) ? acp.runtimes : []) {
    if (runtimes.length >= 24 || !isRecord(e)) continue
    const raw = pickStr(e.agent_id, e.id, e.name), id = raw ? clip(raw.toLowerCase(), 64) : ''
    if (!id || seen.has(id)) continue
    seen.add(id)
    runtimes.push({
      id, name: optStr(e.name ?? e.title, 80) ?? id,
      installed: e.installed === true || e.available === true || e.ready === true,
      connected: e.connected === true || e.active === true || (active !== undefined && normalizeRt(id) === active),
    })
  }
  return { active, runtimes }
}

const offlineRuntime = (ws: string, error: string, active: DelegatedRuntime = 'xerxes', runtimes: readonly InstalledAcpRuntimeSummary[] = [], profiles: readonly WorkspaceProfileSummary[] = []): WorkspaceRuntimeSummary => ({
  workspace_id: ws, online: false, active_runtime: active, thin_client: isThinClientRuntime(active), runtime_ready: false,
  model: null, provider: null, daemon_protocol: null, active_subagents: 0, installed_acp_runtimes: runtimes, profiles, capabilities: [], untrusted: true, error,
})

/** Read-only, bounded workspace runtime & ACP fleet inspection. */
export async function inspectWorkspaceRuntime(backend: Pick<CommandBackend, 'call'>, workspaceId: string, signal?: AbortSignal): Promise<WorkspaceRuntimeSummary> {
  const ws = workspaceId.trim()
  if (!ws || ws.length > 200) throw new Error('workspaceId must be 1..200 characters')
  signal?.throwIfAborted()
  const bounded = boundedAbort(signal, TIMEOUT)
  let statusCall: PoolCallResult
  try { statusCall = await backend.call(ws, 'runtime.status', {}, { signal: bounded, timeoutMs: TIMEOUT }) } catch (e) {
    signal?.throwIfAborted(); return offlineRuntime(ws, e instanceof Error ? clip(e.message, 240) : 'runtime.status failed')
  }
  const [acpCall, catCall] = await Promise.all([
    callWithFallback(backend, ws, 'acp.agents', 'acp.list', {}, bounded).catch(() => undefined),
    backend.call(ws, 'hub.models.catalog', {}, { signal: bounded, timeoutMs: TIMEOUT }).catch(() => undefined),
  ])
  const profiles: WorkspaceProfileSummary[] = [], seenP = new Set<string>()
  for (const e of catCall?.state === 'accepted' && Array.isArray(catCall.result.profiles) ? catCall.result.profiles : []) {
    if (profiles.length >= 64 || !isRecord(e)) continue
    const name = optStr(e.name, 80)
    if (!name || seenP.has(name)) continue
    seenP.add(name)
    profiles.push({ name, label: optStr(e.label, 120) ?? name, provider: optStr(e.provider, 64) ?? 'unknown', default_model: optStr(e.default_model ?? e.model, 160) })
  }
  const acp = acpCall?.state === 'accepted' ? extractAcp(acpCall.result) : { active: undefined, runtimes: [] }
  if (statusCall.state !== 'accepted') return offlineRuntime(ws, clip(statusCall.error.message, 240), acp.active ?? 'xerxes', acp.runtimes, profiles)
  const st = statusCall.result, stRt = pickStr(st.active_runtime, st.runtime), activeRuntime = acp.active ?? (stRt ? normalizeRt(stRt) : undefined) ?? 'xerxes'
  return {
    workspace_id: ws, online: true, active_runtime: activeRuntime, thin_client: isThinClientRuntime(activeRuntime),
    runtime_ready: st.runtime_ready === true || st.ok === true, model: optStr(st.model, 120), provider: optStr(st.provider ?? st.provider_profile, 80),
    daemon_protocol: typeof st.daemon_protocol === 'number' && Number.isFinite(st.daemon_protocol) ? Math.trunc(st.daemon_protocol) : null,
    active_subagents: typeof st.active_subagents === 'number' && Number.isFinite(st.active_subagents) && st.active_subagents >= 0 ? Math.trunc(st.active_subagents) : 0,
    installed_acp_runtimes: acp.runtimes, profiles, capabilities: extractCapabilities(st), untrusted: true,
  }
}

function extractBoundedMessages(raw: unknown, limit: number, maxBytes: number) {
  if (!Array.isArray(raw)) return { messages: [] as readonly SwarmMessageSummary[], truncated: false }
  let truncated = raw.length > limit
  const parsed: SwarmMessageSummary[] = raw.slice(-limit).flatMap(item => {
    if (!isRecord(item)) return []
    const rawText = typeof item.text === 'string' ? item.text : ''
    if (rawText.length > 2000) truncated = true
    return [{
      seq: typeof item.seq === 'number' && Number.isFinite(item.seq) ? Math.trunc(item.seq) : 0,
      agent: optStr(item.agent ?? item.author, 64) ?? 'unknown', channel: optStr(item.channel, 64) ?? 'main',
      text: clip(rawText, 2000), time: optStr(item.time ?? item.timestamp, 64),
    }]
  })
  const kept: SwarmMessageSummary[] = []
  let used = 2
  for (let i = parsed.length - 1; i >= 0; i--) {
    const msg = parsed[i]!, bytes = Buffer.byteLength(JSON.stringify(msg), 'utf8') + (kept.length ? 1 : 0)
    if (used + bytes <= maxBytes) { kept.push(msg); used += bytes; continue }
    truncated = true
    if (!kept.length) {
      const allowed = Math.max(0, maxBytes - used - Buffer.byteLength(JSON.stringify({ ...msg, text: '' }), 'utf8') - 16)
      if (allowed > 0) {
        const clipped = { ...msg, text: Buffer.from(msg.text, 'utf8').subarray(0, allowed).toString('utf8') }
        if (Buffer.byteLength(JSON.stringify(clipped), 'utf8') + used <= maxBytes) kept.push(clipped)
      }
    }
    break
  }
  kept.reverse()
  return { messages: kept, truncated }
}

const offlineSwarm = (ws: string, error: string): WorkspaceSwarmSummary => ({
  workspace_id: ws, online: false, active: false, session_id: null, title: null, head: 0, members: [], messages: [], truncated: false, untrusted: true, error,
})

/** Read-only, bounded Immortals Swarm inspection across workspaces. */
export async function inspectWorkspaceSwarm(backend: Pick<CommandBackend, 'call'>, workspaceId: string, signalOrOptions?: AbortSignal | InspectSwarmOptions): Promise<WorkspaceSwarmSummary> {
  const ws = workspaceId.trim()
  if (!ws || ws.length > 200) throw new Error('workspaceId must be 1..200 characters')
  const opts: InspectSwarmOptions = signalOrOptions instanceof AbortSignal ? { signal: signalOrOptions } : (signalOrOptions ?? {})
  opts.signal?.throwIfAborted()
  const bounded = boundedAbort(opts.signal, TIMEOUT)
  const limit = Math.max(1, Math.min(Math.trunc(opts.limit ?? 20), 50))
  const maxBytes = Math.max(256, Math.min(Math.trunc(opts.maxBytes ?? MAX_SWARM_BOARD_BYTES), MAX_SWARM_BOARD_BYTES))
  const baseParams: Record<string, unknown> = opts.sessionId?.trim() ? { session_id: opts.sessionId.trim() } : {}
  let statusCall: PoolCallResult
  try { statusCall = await backend.call(ws, 'swarm.status', baseParams, { signal: bounded, timeoutMs: TIMEOUT }) } catch (e) {
    opts.signal?.throwIfAborted(); return offlineSwarm(ws, e instanceof Error ? clip(e.message, 240) : 'swarm.status failed')
  }
  if (statusCall.state !== 'accepted') return offlineSwarm(ws, clip(statusCall.error.message, 240))
  const st = statusCall.result, active = st.active === true, sessionId = optStr(st.session_id, 160), title = optStr(st.title, 160)
  let head = typeof st.head === 'number' && Number.isFinite(st.head) ? Math.trunc(st.head) : 0
  const members: SwarmMemberSummary[] = Array.isArray(st.members)
    ? st.members.slice(0, 64).flatMap(m => {
        if (!isRecord(m)) return []
        const name = optStr(m.name ?? m.id, 64)
        return name ? [{ name, state: optStr(m.state ?? m.status, 32) ?? 'unknown', model: optStr(m.model, 120) }] : []
      })
    : []
  let messages: readonly SwarmMessageSummary[] = [], truncated = false
  if (active || head > 0) {
    try {
      const board = await callWithFallback(backend, ws, 'swarm.board', 'swarm.read', { ...baseParams, ...(sessionId && !baseParams.session_id ? { session_id: sessionId } : {}), limit }, bounded)
      if (board.state === 'accepted') {
        if (typeof board.result.head === 'number' && Number.isFinite(board.result.head)) head = Math.trunc(board.result.head)
        ;({ messages, truncated } = extractBoundedMessages(board.result.messages, limit, maxBytes))
      }
    } catch { /* degrade gracefully */ }
  }
  return { workspace_id: ws, online: true, active, session_id: sessionId, title, head, members, messages, truncated, untrusted: true }
}
