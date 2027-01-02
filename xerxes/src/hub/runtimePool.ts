// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { basename } from 'node:path'
import { SHARED_LESSON_LIMITS } from '../memory/sharedLessonWire.js'
import { canonicalJson } from '../security/hubAuthEnvelope.js'
import { HubDaemonClient, DaemonRpcError, DaemonTransportError, type DaemonCallOptions, type DaemonHandshake, type HubDaemonClientOptions } from './daemonClient.js'
import { HubOperatorError, isPrivateProviderType, parseUpstreamEvent, type HubEventSink, type HubTunnel, type UpstreamEvent } from './ports.js'
import { HUB_LIMITS, isRecord, type WorkspaceHealth } from './protocol.js'
import { emptyProjection, markProjectionInterrupted, markProjectionStale, reduceProjectionEvent, replaceSessionSummaries, type WorkspaceProjection } from './projections.js'
import { openSshTunnel } from './sshTunnel.js'

export type PoolEndpoint = { readonly kind: 'local'; readonly socketPath: string } | { readonly kind: 'ssh'; readonly sshAlias: string; readonly remoteSocketPath?: string }
export interface PoolRoute { readonly via: 'primary' | 'hub' | 'mac'; readonly endpoint: PoolEndpoint }
export interface PoolWorkspace {
  readonly id: string; readonly label: string; readonly endpoint: PoolEndpoint; readonly routes?: readonly PoolRoute[]
  readonly projectDir: string; readonly autoConnect: boolean; readonly bootstrapConsent?: boolean; readonly updateConsent?: boolean; readonly discover?: boolean
}
/** `stale` means the last refresh got no answer, so the task list may be old or empty although the state is still online. */
export interface PoolHealth { readonly state: WorkspaceHealth; readonly degraded: boolean; readonly stale?: boolean; readonly message?: string; readonly runtimeId?: string; readonly instanceId?: string }
export interface PoolGapNotice { readonly runtimeId: string; readonly workspaceIds: readonly string[]; readonly reason: string; readonly watermark?: string }
export interface PoolInterruptedNotice { readonly runtimeId: string; readonly workspaceIds: readonly string[]; readonly previousInstanceId: string; readonly instanceId: string }
export type PoolCallResult =
  | { readonly state: 'accepted'; readonly result: Readonly<Record<string, unknown>> }
  | { readonly state: 'rejected' | 'unknown'; readonly error: { readonly code: string; readonly message: string } }
export interface PoolMachine {
  readonly id: string; readonly label: string; readonly health: WorkspaceHealth; readonly readOnly: boolean; readonly modelsSupported: boolean
  readonly workspaceIds: readonly string[]; readonly route?: PoolRoute['via']; readonly runtimeId?: string
}
export interface PoolDerivedWorkspace { readonly id: string; readonly label: string; readonly projectDir: string; readonly machineId: string }
export interface PoolLessonWorkspace { readonly id: string; readonly projectDir: string; readonly runtimeId: string }

export const HUB_DAEMON_METHODS = [
  'runtime.status', 'session.active_list', 'session.list', 'session.status', 'session.history', 'session.search',
  'usage.report', 'subagent.inspect', 'superagent.observe', 'reasoning_levels', 'fetch_models', 'workspace.diff',
  'acp.agents', 'acp.list', 'swarm.status', 'swarm.board', 'swarm.read', 'hub.models.catalog',
  'session.open', 'turn.submit', 'turn.steer', 'turn.cancel', 'permission_response', 'question_response', 'plan_response',
  'session.goal', 'set_model', 'set_reasoning', 'set_mode', 'subagent.steer', 'subagent.interrupt',
  'session.title', 'session.delete', 'acp.connect', 'acp.reconnect',
] as const
export type HubDaemonMethod = (typeof HUB_DAEMON_METHODS)[number]
export const HUB_MODEL_DAEMON_METHODS = ['hub.models.catalog', 'hub.models.options', 'hub.model.complete'] as const
export const HUB_LESSON_DAEMON_METHODS = ['lessons.shared.list', 'lessons.shared.apply'] as const
export type HubLessonDaemonMethod = (typeof HUB_LESSON_DAEMON_METHODS)[number]
/** The owner's private Superagent chat, kept by the runtime on the Hub's own computer. */
export const HUB_OWNER_CHAT_DAEMON_METHODS = ['superagent.open', 'superagent.send', 'superagent.cancel', 'superagent.respond', 'superagent.config', 'superagent.safety', 'superagent.needs'] as const
export type HubOwnerChatDaemonMethod = (typeof HUB_OWNER_CHAT_DAEMON_METHODS)[number]
export const LESSON_CALL_TIMEOUT_MS = 30_000
export const MAX_DERIVED_WORKSPACES = 100
export const READ_ONLY_MESSAGE = 'This workspace runs a Xerxes version that cannot verify signed Hub commands, so the Hub only reads it. Update Xerxes on that machine to send, steer, approve or change it from here.'

const MODEL_METHODS: ReadonlySet<string> = new Set(HUB_MODEL_DAEMON_METHODS)
const LESSON_METHODS: ReadonlySet<string> = new Set(HUB_LESSON_DAEMON_METHODS)
const METHODS: ReadonlySet<string> = new Set(HUB_DAEMON_METHODS)
const READS: ReadonlySet<string> = new Set(HUB_DAEMON_METHODS.slice(0, 18))
const UNSCOPED: ReadonlySet<string> = new Set([
  'runtime.status', 'session.active_list', 'session.list', 'session.search', 'superagent.observe',
  'acp.agents', 'acp.list', 'swarm.status', 'swarm.board', 'swarm.read', 'hub.models.catalog',
])
const SUMMARIES: ReadonlySet<string> = new Set(['session.active_list', 'session.status', 'session.open', 'session.list'])
const ATTACH_ONLY: ReadonlySet<string> = new Set(['session.open'])
const MODEL_CALL_TIMEOUT_MS = Number.POSITIVE_INFINITY, DISCOVERY_SESSION_LIMIT = 300, MACHINE_POLL_MS = 10_000
const DELTA_PROJECTION_INTERVAL_MS = 5000, COALESCE_MAX_CHARS = 16_000, BETTER_ROUTE_PROBE_MS = 30_000, BAD_ROUTE_MS = 5 * 60_000
/** A confirmed command may run for 5 minutes before the runtime answers. */
const OWNER_CONFIRM_TIMEOUT_MS = 330_000
/** Slow enough that repeated SSH sign-in failures do not get this computer banned by the host. */
const OPERATOR_RETRY_MS = 5 * 60_000

export const derivedWorkspaceId = (machineId: string, projectDir: string): string =>
  `m-${machineId.slice(0, 8)}-${createHash('sha256').update(projectDir).digest('hex').slice(0, 12)}`

function cleanDirectory(value: unknown): string | undefined {
  if (typeof value !== 'string' || !value.startsWith('/') || value.length > 4096 || /[\0\r\n]/.test(value)) return undefined
  const trimmed = value.length > 1 ? value.replace(/\/+$/, '') : value
  return trimmed === '' || trimmed === '/' ? undefined : trimmed
}

export interface HubRuntimePoolOptions {
  readonly sink: HubEventSink
  readonly clientOptions?: Omit<HubDaemonClientOptions, 'socketPath' | 'resolveSocketPath' | 'projectDir' | 'sessionKey'>
  readonly maxQueuedEventBytes?: number; readonly pollIntervalMs?: number; readonly maxSessionConnections?: number
  readonly openTunnel?: (workspace: PoolWorkspace, signal: AbortSignal, onFailure: (error: Error) => void) => Promise<HubTunnel>
  readonly onHealth?: (workspaceId: string, health: PoolHealth) => void
  readonly onProjection?: (workspaceId: string, projection: WorkspaceProjection) => void
  readonly onGap?: (notice: PoolGapNotice) => void
  readonly onInterrupted?: (notice: PoolInterruptedNotice) => void
  readonly onSetupError?: (workspaceIds: readonly string[], error: Error) => void
  readonly betterRouteProbeMs?: number; readonly coalesceMs?: number
  /** Socket of the runtime on the Hub's own computer. Only that runtime keeps the owner's chat. */
  readonly ownSocketPath?: string
  readonly onOwnerChatEvent?: (payload: Readonly<Record<string, unknown>>) => void
}

interface DeltaKind { readonly type: 'text_part' | 'think_part'; readonly field: 'text' | 'think'; readonly sources: readonly string[] }
const DELTA_KINDS: Readonly<Record<string, DeltaKind>> = {
  text_part: { type: 'text_part', field: 'text', sources: ['text'] },
  text_delta: { type: 'text_part', field: 'text', sources: ['text', 'delta'] },
  think_part: { type: 'think_part', field: 'think', sources: ['think'] },
  thinking_part: { type: 'think_part', field: 'think', sources: ['think', 'thinking', 'text'] },
  thinking_delta: { type: 'think_part', field: 'think', sources: ['thinking', 'think', 'delta', 'text'] },
}

export function normalizeDelta(event: UpstreamEvent): { readonly event: UpstreamEvent; readonly field: 'text' | 'think'; readonly text: string; readonly hasExtra: boolean } | undefined {
  const kind = DELTA_KINDS[event.type]
  const source = kind?.sources.find(name => typeof event.payload[name] === 'string')
  if (!kind || source === undefined) return undefined
  const text = event.payload[source] as string, rest: Record<string, unknown> = {}
  let hasExtra = false
  for (const [name, value] of Object.entries(event.payload)) if (!kind.sources.includes(name)) { rest[name] = value; hasExtra = true }
  return { event: { ...event, type: kind.type, payload: { ...rest, [kind.field]: text } }, field: kind.field, text, hasExtra }
}

interface DeltaBuffer { readonly key: string; readonly field: 'text' | 'think'; readonly first: UpstreamEvent; last: UpstreamEvent; text: string; readonly generation: number }
interface SessionLane { readonly client: HubDaemonClient; inFlight: number; usedAt: number }
interface Lane {
  readonly client: HubDaemonClient; readonly controls: Map<string, SessionLane>; socketPath: string | undefined
  readonly workspaces: Map<string, PoolWorkspace>; readonly workspacesByDir: Map<string, PoolWorkspace[]>
  readonly abort: AbortController; readonly endpointKeys: Set<string>; active: boolean; everOnline: boolean
  runtimeId: string; verified: boolean; signedCommands: boolean; modelsSupported: boolean; lessonsSupported: boolean; ownerChatSupported: boolean
  health: PoolHealth | undefined; subscribedKey: string | undefined; instanceId: string | undefined; subscriptionId: string | undefined
  streamId: string | undefined; degraded: boolean; tail: Promise<void>; poll: ReturnType<typeof setTimeout> | undefined
  tunnel: HubTunnel | undefined; generation: number; queuedEventBytes: number; configuring: boolean
  deltas: DeltaBuffer | undefined; deltaTimer: ReturnType<typeof setTimeout> | undefined
  readonly entry: PoolWorkspace; routeIndex: number; routeConfirmed: boolean; readonly badRoutes: Map<number, number>; betterProbeAt: number
}

export const routesOf = (workspace: PoolWorkspace): readonly PoolRoute[] => [{ via: 'primary', endpoint: workspace.endpoint }, ...(workspace.routes ?? [])]

export async function probeSocket(path: string, timeoutMs = 1500): Promise<void> {
  await new Promise<void>((resolve, reject) => {
    let settled = false
    const done = (error?: Error): void => { if (settled) return; settled = true; clearTimeout(timer); if (error) reject(error); else resolve() }
    const timer = setTimeout(() => done(new Error('the socket did not answer')), timeoutMs)
    void Bun.connect<undefined>({ unix: path, socket: { open(s) { s.end(); done() }, data() {}, error(_s, e) { done(e) }, connectError(_s, e) { done(e) } } })
      .catch((e: unknown) => done(e instanceof Error ? e : new Error(String(e))))
  })
}

const rejectCall = (code: string, message: string): PoolCallResult => ({ state: 'rejected', error: { code, message } })

function indexWorkspaceOnLane(lane: Lane, ws: PoolWorkspace): void {
  const prev = lane.workspaces.get(ws.id)
  if (prev !== undefined && prev.projectDir !== ws.projectDir) unindexWorkspaceDir(lane, prev)
  lane.workspaces.set(ws.id, ws)
  const list = lane.workspacesByDir.get(ws.projectDir)
  if (list === undefined) lane.workspacesByDir.set(ws.projectDir, [ws])
  else if (!list.some(w => w.id === ws.id)) list.push(ws)
}
function unindexWorkspaceDir(lane: Lane, ws: PoolWorkspace): void {
  const list = lane.workspacesByDir.get(ws.projectDir)
  if (!list) return
  const next = list.filter(w => w.id !== ws.id)
  if (next.length === 0) lane.workspacesByDir.delete(ws.projectDir); else lane.workspacesByDir.set(ws.projectDir, next)
}
function removeFromLane(lane: Lane, wsId: string): void {
  const prev = lane.workspaces.get(wsId)
  if (prev) { lane.workspaces.delete(wsId); unindexWorkspaceDir(lane, prev) }
}

export class HubRuntimePool {
  private readonly lanes = new Set<Lane>()
  private readonly runtimes = new Map<string, Lane>()
  private readonly endpoints = new Map<string, Lane>()
  private readonly workspaces = new Map<string, PoolWorkspace>()
  private readonly owners = new Map<string, Lane>()
  private readonly derived = new Map<string, Set<string>>()
  private readonly healthByWorkspace = new Map<string, PoolHealth>()
  private readonly projections = new Map<string, WorkspaceProjection>()
  private readonly deltaProjectedAt = new Map<string, number>()
  private stopped = false

  constructor(private readonly options: HubRuntimePoolOptions) {}
  get runtimeCount(): number { return this.lanes.size }
  health(workspaceId: string): PoolHealth | undefined { return this.healthByWorkspace.get(workspaceId) }
  projection(workspaceId: string): WorkspaceProjection | undefined { return this.projections.get(workspaceId) }
  readOnly(workspaceId: string): boolean { const lane = this.owners.get(workspaceId); return lane === undefined || !lane.signedCommands }
  workspaceIds(): readonly string[] { return [...this.workspaces.keys()] }
  async start(workspaces: readonly PoolWorkspace[]): Promise<void> { await this.addWorkspaces(workspaces) }

  async addWorkspaces(workspaces: readonly PoolWorkspace[]): Promise<void> {
    if (this.stopped) throw new Error('Runtime pool has stopped')
    const ids = new Set<string>()
    for (const ws of workspaces) {
      if (this.workspaces.has(ws.id) || ids.has(ws.id)) throw new Error(`Duplicate workspace id: ${ws.id}`)
      if (!ws.projectDir.startsWith('/') || /[\0\r\n]/.test(ws.projectDir)) throw new Error('Workspace projectDir must be an absolute path')
      ids.add(ws.id)
    }
    for (const ws of workspaces) { this.workspaces.set(ws.id, ws); this.projections.set(ws.id, emptyProjection(ws.id)); this.setHealth(ws.id, { state: 'offline', degraded: false }) }
    await Promise.all(workspaces.filter(w => w.autoConnect).map(w => this.connectWorkspace(w.id)))
  }

  async removeWorkspace(workspaceId: string): Promise<void> {
    if (!this.workspaces.has(workspaceId)) return
    const lane = this.owners.get(workspaceId)
    for (const id of [...(this.derived.get(workspaceId) ?? []), workspaceId]) {
      this.workspaces.delete(id); this.owners.delete(id); this.healthByWorkspace.delete(id); this.projections.delete(id)
      if (lane) removeFromLane(lane, id)
    }
    this.derived.delete(workspaceId)
    if (lane && lane.workspaces.size === 0) await this.teardownLane(lane, true)
  }

  private async teardownLane(lane: Lane, detachMaps: boolean): Promise<void> {
    lane.active = false; lane.abort.abort(); clearTimeout(lane.poll); this.dropDeltas(lane); lane.client.close()
    for (const c of lane.controls.values()) c.client.close()
    lane.controls.clear()
    if (detachMaps) {
      this.lanes.delete(lane)
      for (const k of lane.endpointKeys) if (this.endpoints.get(k) === lane) this.endpoints.delete(k)
      if (lane.verified && this.runtimes.get(lane.runtimeId) === lane) this.runtimes.delete(lane.runtimeId)
    }
    await lane.tunnel?.close()
  }

  private migrateLane(from: Lane, to: Lane): void {
    for (const [id, ws] of from.workspaces) { indexWorkspaceOnLane(to, ws); this.owners.set(id, to) }
    for (const k of from.endpointKeys) { to.endpointKeys.add(k); this.endpoints.set(k, to) }
  }

  async connectWorkspace(workspaceId: string): Promise<void> {
    const ws = this.workspaces.get(workspaceId)
    if (!ws || this.stopped) return
    const endpointKey = JSON.stringify(ws.endpoint), existing = this.endpoints.get(endpointKey)
    if (existing) {
      indexWorkspaceOnLane(existing, ws); this.owners.set(workspaceId, existing)
      if (existing.everOnline && existing.client.online) this.enqueue(existing, () => this.configure(existing))
      else { try { await existing.client.reconnect() } catch { /* retry reports health */ } }
      await existing.tail; return
    }
    const abort = new AbortController(), routed = (ws.routes?.length ?? 0) > 0
    let lane: Lane
    const client = new HubDaemonClient({
      operatorRetryMs: OPERATOR_RETRY_MS, ...this.options.clientOptions, deferBackoffReset: true, projectDir: ws.projectDir,
      ...(ws.endpoint.kind === 'local' && !routed ? { socketPath: ws.endpoint.socketPath } : {
        resolveSocketPath: async () => {
          if (routed) return this.pickRoute(lane, ws, abort.signal)
          await lane.tunnel?.close(); lane.tunnel = undefined
          lane.tunnel = await this.openTunnelFor(lane, ws, abort.signal)
          return (lane.socketPath = lane.tunnel.socketPath)
        },
      }),
    })
    lane = {
      client, controls: new Map(), socketPath: ws.endpoint.kind === 'local' && !routed ? ws.endpoint.socketPath : undefined,
      workspaces: new Map(), workspacesByDir: new Map(), abort, endpointKeys: new Set([endpointKey]), active: true,
      everOnline: false, runtimeId: `unverified:${ws.id}`, verified: false, signedCommands: false, modelsSupported: false, lessonsSupported: false, ownerChatSupported: false,
      health: undefined, subscribedKey: undefined, instanceId: undefined, subscriptionId: undefined, streamId: undefined,
      degraded: true, tail: Promise.resolve(), poll: undefined, tunnel: undefined, generation: 0, queuedEventBytes: 0, configuring: false,
      deltas: undefined, deltaTimer: undefined, entry: ws, routeIndex: 0, routeConfirmed: true, badRoutes: new Map(), betterProbeAt: 0,
    }
    indexWorkspaceOnLane(lane, ws); this.lanes.add(lane); this.endpoints.set(endpointKey, lane); this.owners.set(ws.id, lane)
    client.onState((state, error) => {
      if (!lane.active || this.stopped || state === 'online') return
      lane.generation++; lane.configuring = false; clearTimeout(lane.poll); lane.poll = undefined; lane.subscriptionId = undefined; this.dropDeltas(lane)
      if (state === 'needs_operator') this.setLaneHealth(lane, 'needs_operator', error?.message)
      else if (state === 'disconnected') this.setLaneHealth(lane, lane.everOnline ? 'stale' : 'offline', error?.message)
      else if (state === 'connecting') this.setLaneHealth(lane, lane.everOnline ? 'stale' : 'connecting')
      for (const id of lane.workspaces.keys()) this.publish(id, markProjectionStale(this.projections.get(id)!))
    })
    client.onHandshake(hs => { const gen = lane.generation; this.enqueue(lane, async () => { if (gen === lane.generation) await this.handshake(lane, hs) }) })
    client.onEvent((type, payload) => {
      if (type === 'superagent_event') { if (this.ownLane() === lane) this.options.onOwnerChatEvent?.(payload); return }
      if ((type !== 'event_batch' && type !== 'event_gap') || lane.configuring) return
      const gen = lane.generation, bytes = Buffer.byteLength(JSON.stringify(payload))
      if (lane.queuedEventBytes + bytes > (this.options.maxQueuedEventBytes ?? 4 * HUB_LIMITS.maxFrameBytes)) {
        client.interrupt(new Error('Hub upstream event queue exceeded its byte limit; resuming from the committed cursor')); return
      }
      lane.queuedEventBytes += bytes
      this.enqueue(lane, async () => {
        try {
          if (gen !== lane.generation || payload.subscription_id !== lane.subscriptionId) return
          if (type === 'event_gap') { await this.gap(lane, payload); await this.configure(lane) } else await this.ingest(lane, payload)
        } finally { lane.queuedEventBytes -= bytes }
      })
    })
    try { await client.connect(); await lane.tail } catch { /* client state carries error */ }
  }

  async call(workspaceId: string, method: string, params: Readonly<Record<string, unknown>> = {}, options: DaemonCallOptions = {}): Promise<PoolCallResult> {
    if (!METHODS.has(method)) return rejectCall('forbidden', `Daemon method is not in the Hub allowlist: ${method}`)
    const ws = this.workspaces.get(workspaceId), lane = this.owners.get(workspaceId)
    if (!ws || !lane || this.stopped || !lane.client.online || this.health(workspaceId)?.state !== 'online') return rejectCall('unavailable', 'Workspace is not online; reconnect before sending commands')
    if (!UNSCOPED.has(method) && (typeof params.session_key !== 'string' || !params.session_key)) return rejectCall('invalid_request', 'An explicit internal session_key is required')
    if (!READS.has(method) && !ATTACH_ONLY.has(method) && !lane.signedCommands) return rejectCall('read_only', READ_ONLY_MESSAGE)
    const scoped = { ...params, project_dir: ws.projectDir, ...(SUMMARIES.has(method) ? { history_limit: 0 } : {}) }
    let control: SessionLane | undefined, submitted = false
    try {
      if (options.signal?.aborted) return rejectCall('cancelled', 'Command cancelled before submission')
      if (!UNSCOPED.has(method)) {
        control = this.sessionLane(lane, ws, String(params.session_key))
        control.inFlight++; control.usedAt = Date.now()
        const hs = await control.client.connect()
        if (lane.verified && hs.status.runtime_id !== lane.runtimeId) { control.client.close(); throw new Error('Session lane runtime identity does not match its verified metadata lane') }
      }
      if (!lane.client.online || this.health(workspaceId)?.state !== 'online') return rejectCall('unavailable', 'Workspace disconnected during command admission')
      submitted = true
      const result = await (control?.client ?? lane.client).call(method, scoped, options)
      if (result.ok === false) return rejectCall(typeof result.code === 'string' ? result.code : 'daemon_rejected', typeof result.error === 'string' ? result.error : 'Daemon rejected command')
      return { state: 'accepted', result }
    } catch (error) {
      if (submitted && !READS.has(method) && error instanceof DaemonTransportError && error.written) {
        return { state: 'unknown', error: { code: 'outcome_unknown', message: 'The request was written but no definitive answer arrived. Query its receipt; do not replay this mutation.' } }
      }
      return rejectCall(error instanceof DaemonRpcError ? 'daemon_rejected' : 'unavailable', error instanceof Error ? error.message : String(error))
    } finally { if (control) control.inFlight-- }
  }

  private sessionLane(lane: Lane, ws: PoolWorkspace, sessionKey: string): SessionLane {
    const key = JSON.stringify([ws.id, sessionKey]), existing = lane.controls.get(key)
    if (existing) return existing
    if (lane.controls.size >= (this.options.maxSessionConnections ?? 8)) {
      const oldest = [...lane.controls].filter(([, c]) => c.inFlight === 0).sort((a, b) => a[1].usedAt - b[1].usedAt)[0]
      if (!oldest) throw new Error('All bounded session-control lanes are busy; retry after one request settles')
      oldest[1].client.close(); lane.controls.delete(oldest[0])
    }
    const client = new HubDaemonClient({
      ...this.options.clientOptions, projectDir: ws.projectDir, sessionKey,
      resolveSocketPath: async () => { if (!lane.active || !lane.client.online || !lane.socketPath) throw new Error('Metadata transport is reconnecting'); return lane.socketPath },
    })
    const control: SessionLane = { client, inFlight: 0, usedAt: Date.now() }
    lane.controls.set(key, control); return control
  }

  async stop(): Promise<void> {
    if (this.stopped) return
    this.stopped = true
    await Promise.all([...this.lanes].map(async l => { await this.teardownLane(l, false); await l.tail }))
    this.lanes.clear(); this.runtimes.clear(); this.endpoints.clear(); this.owners.clear()
    for (const id of this.workspaces.keys()) { this.setHealth(id, { state: 'offline', degraded: false }); this.publish(id, markProjectionStale(this.projections.get(id)!)) }
  }

  private openTunnelFor(lane: Lane, entry: PoolWorkspace, signal: AbortSignal): Promise<HubTunnel> {
    const open = this.options.openTunnel ?? ((target, abort, onFailure) => {
      if (target.endpoint.kind !== 'ssh') throw new Error('SSH endpoint required')
      return openSshTunnel({ sshAlias: target.endpoint.sshAlias, ...(target.endpoint.remoteSocketPath === undefined ? {} : { remoteSocketPath: target.endpoint.remoteSocketPath }), bootstrapConsent: target.bootstrapConsent === true, signal: abort, onFailure })
    })
    const routed = (lane.entry.routes?.length ?? 0) > 0
    return open(entry, signal, error => {
      if (!lane.active) return
      const reported = routed && error instanceof HubOperatorError ? new Error(error.message) : error
      for (const c of lane.controls.values()) c.client.interrupt(reported)
      lane.client.interrupt(reported)
    })
  }

  private async pickRoute(lane: Lane, ws: PoolWorkspace, signal: AbortSignal): Promise<string> {
    const all = routesOf(ws), now = Date.now(), start = lane.routeConfirmed ? 0 : (lane.routeIndex + 1) % all.length, problems: string[] = []
    await lane.tunnel?.close(); lane.tunnel = undefined; lane.socketPath = undefined
    for (let step = 0; step < all.length; step++) {
      const idx = (start + step) % all.length, route = all[idx]!
      if ((lane.badRoutes.get(idx) ?? 0) > now) { problems.push(`${route.via}: reaches another runtime`); continue }
      signal.throwIfAborted()
      try {
        let socketPath: string
        if (route.endpoint.kind === 'local') { await probeSocket(route.endpoint.socketPath); socketPath = route.endpoint.socketPath }
        else { lane.tunnel = await this.openTunnelFor(lane, { ...ws, endpoint: route.endpoint }, signal); socketPath = lane.tunnel.socketPath }
        lane.routeIndex = idx; lane.routeConfirmed = false; lane.socketPath = socketPath; return socketPath
      } catch (e) { if (signal.aborted) throw e; problems.push(`${route.via}: ${e instanceof Error ? e.message.slice(0, 160) : String(e)}`) }
    }
    lane.routeConfirmed = true
    throw new Error(`No route to ${ws.label} answered (${problems.join('; ')})`)
  }

  private async betterRouteBack(lane: Lane): Promise<boolean> {
    if (lane.routeIndex === 0 || (lane.entry.routes?.length ?? 0) === 0 || Date.now() < lane.betterProbeAt) return false
    lane.betterProbeAt = Date.now() + (this.options.betterRouteProbeMs ?? BETTER_ROUTE_PROBE_MS)
    const all = routesOf(lane.entry)
    for (let i = 0; i < lane.routeIndex; i++) {
      const route = all[i]!
      if (route.endpoint.kind !== 'local' || (lane.badRoutes.get(i) ?? 0) > Date.now()) continue
      try { await probeSocket(route.endpoint.socketPath); return true } catch { /* still down */ }
    }
    return false
  }

  private enqueue(lane: Lane, op: () => Promise<void>): void {
    lane.tail = lane.tail.then(async () => { if (lane.active && !this.stopped) await op() }).catch((e: unknown) => {
      if (!lane.active || this.stopped) return
      const err = e instanceof Error ? e : new Error(String(e))
      this.options.onSetupError?.([...lane.workspaces.keys()], err); lane.client.interrupt(err)
    })
  }

  private async handshake(lane: Lane, hs: DaemonHandshake): Promise<void> {
    const runtimeId = typeof hs.status.runtime_id === 'string' && hs.status.runtime_id ? hs.status.runtime_id : undefined
    if (runtimeId && lane.verified && runtimeId !== lane.runtimeId && lane.routeIndex > 0 && (lane.entry.routes?.length ?? 0) > 0) {
      lane.badRoutes.set(lane.routeIndex, Date.now() + BAD_ROUTE_MS)
      throw new Error(`The ${routesOf(lane.entry)[lane.routeIndex]?.via ?? 'fallback'} route to ${lane.entry.label} reaches a different Xerxes runtime; it is skipped`)
    }
    if (runtimeId) {
      const existing = this.runtimes.get(runtimeId)
      if (existing && existing !== lane) {
        if (existing.client.online) {
          await this.teardownLane(lane, false); this.lanes.delete(lane); this.migrateLane(lane, existing)
          this.enqueue(existing, () => this.configure(existing)); await existing.tail; return
        }
        await this.teardownLane(existing, false); this.lanes.delete(existing); this.migrateLane(existing, lane); this.runtimes.delete(runtimeId)
      }
      if (lane.verified && lane.runtimeId !== runtimeId) this.runtimes.delete(lane.runtimeId)
      lane.runtimeId = runtimeId; lane.verified = true; this.runtimes.set(runtimeId, lane)
    }
    const instance = typeof hs.status.instance_id === 'string' ? hs.status.instance_id : undefined
    if (instance && lane.instanceId && instance !== lane.instanceId) {
      for (const id of lane.workspaces.keys()) this.publish(id, markProjectionInterrupted(this.projections.get(id)!))
      this.options.onInterrupted?.({ runtimeId: lane.runtimeId, workspaceIds: [...lane.workspaces.keys()], previousInstanceId: lane.instanceId, instanceId: instance })
    }
    lane.instanceId = instance; lane.signedCommands = hs.status.principal_auth_v1_supported === true
    lane.modelsSupported = hs.status.hub_models_v1_supported === true; lane.lessonsSupported = hs.status.lessons_sync_v1_supported === true
    lane.ownerChatSupported = hs.status.owner_chat_v1_supported === true
    lane.degraded = hs.status.event_stream_supported !== true || !lane.verified
    await this.configure(lane)
  }

  private async configure(lane: Lane): Promise<void> {
    if (!lane.active || !lane.client.online) return
    lane.configuring = true
    try { await this.configureLane(lane) } finally { lane.configuring = false }
  }

  private async configureLane(lane: Lane): Promise<void> {
    clearTimeout(lane.poll); lane.poll = undefined
    await this.flushDeltas(lane); await this.summaries(lane)
    const dirs = this.subscriptionDirs(lane)
    lane.subscribedKey = dirs.join('\0')
    if (!lane.degraded && dirs.length > 0) {
      if (lane.subscriptionId) await lane.client.call('events.unsubscribe', { subscription_id: lane.subscriptionId })
      lane.subscriptionId = undefined
      const cursor = this.options.sink.upstreamCursor(lane.runtimeId)
      let sub: Record<string, unknown>
      try { sub = await lane.client.call('events.subscribe', { project_dirs: dirs, detail: 'conversation', max_batch_bytes: HUB_LIMITS.normalFrameBytes, ...(cursor === undefined ? {} : { after_cursor: cursor }) }) }
      catch (e) { if (e instanceof DaemonRpcError && e.code === -32601) sub = { ok: false }; else throw e }
      if (sub.ok !== true || typeof sub.subscription_id !== 'string') {
        if (sub.ok === false && (sub.error === undefined || /unknown method|unsupported/i.test(String(sub.error)))) lane.degraded = true
        else throw new Error('Daemon refused event subscription')
      } else {
        if (typeof sub.stream_id !== 'string' || !sub.stream_id) throw new Error('Daemon subscription has no stream identity')
        lane.subscriptionId = sub.subscription_id; lane.streamId = sub.stream_id
        if (sub.reset_required === true) await this.gap(lane, { ...sub, reason: 'stream_replaced' })
        const after = sub.reset_required === true ? sub.watermark : cursor
        const caughtUp = await this.backfill(lane, typeof after === 'string' ? after : undefined)
        if (caughtUp !== undefined) {
          const prev = lane.subscriptionId!; lane.subscriptionId = undefined
          await lane.client.call('events.unsubscribe', { subscription_id: prev })
          const resumed = await lane.client.call('events.subscribe', { project_dirs: dirs, detail: 'conversation', max_batch_bytes: HUB_LIMITS.normalFrameBytes, after_cursor: caughtUp })
          if (resumed.ok !== true || typeof resumed.subscription_id !== 'string' || typeof resumed.stream_id !== 'string' || resumed.reset_required === true) {
            throw new Error('Daemon could not resume the event subscription after catch-up')
          }
          lane.subscriptionId = resumed.subscription_id; lane.streamId = resumed.stream_id
        }
      }
    }
    lane.everOnline = true; lane.routeConfirmed = true; lane.client.markOperational(); this.setLaneHealth(lane, 'online'); this.schedulePoll(lane)
  }

  private async backfill(lane: Lane, after: string | undefined): Promise<string | undefined> {
    if (!lane.subscriptionId) return undefined
    let cursor = after
    for (let page = 0; page < 256; page++) {
      const res = await lane.client.call('events.read', { subscription_id: lane.subscriptionId, limit: HUB_LIMITS.maxBatchEvents, max_bytes: HUB_LIMITS.normalFrameBytes, ...(cursor === undefined ? {} : { after_cursor: cursor }) })
      if (res.ok !== true) throw new Error('Daemon event backfill failed')
      if (res.reset_required === true) {
        await this.gap(lane, res)
        if (typeof res.watermark !== 'string' || res.watermark === cursor) throw new Error('Daemon journal cannot recover after a gap')
        cursor = res.watermark; continue
      }
      await this.ingest(lane, res)
      const next = res.next_cursor ?? res.through_cursor
      if (res.has_more === true) {
        if (typeof next !== 'string' || !next || next === cursor) throw new Error('Daemon backfill did not advance its cursor')
        cursor = next; continue
      }
      if (Array.isArray(res.events) && res.events.length > 0 && typeof next === 'string' && next) cursor = next
      await this.flushDeltas(lane); return cursor
    }
    throw new Error('Daemon journal catch-up exceeded the bounded page budget')
  }

  private schedulePoll(lane: Lane): void {
    if (!lane.active || this.stopped || !lane.client.online) return
    lane.poll = setTimeout(() => {
      lane.poll = undefined
      this.enqueue(lane, async () => {
        if (await this.betterRouteBack(lane)) { lane.client.interrupt(new Error('A better route is back; switching to it')); return }
        await this.summaries(lane)
        if (!lane.degraded && this.subscriptionDirs(lane).join('\0') !== lane.subscribedKey) await this.configure(lane)
        else this.schedulePoll(lane)
      })
    }, this.options.pollIntervalMs ?? (lane.degraded ? 5000 : this.hasMachine(lane) ? MACHINE_POLL_MS : 30_000))
    lane.poll.unref?.()
  }

  private hasMachine(lane: Lane): boolean { for (const r of lane.workspaces.values()) if (r.discover === true) return true; return false }
  private subscriptionDirs(lane: Lane): string[] {
    const dirs = new Set<string>()
    for (const r of lane.workspaces.values()) if (r.discover !== true) dirs.add(r.projectDir)
    return [...dirs].sort()
  }

  private async discover(lane: Lane, active: readonly unknown[]): Promise<void> {
    const machine = [...lane.workspaces.values()].filter(r => r.discover === true).sort((a, b) => a.id.localeCompare(b.id))[0]
    if (!machine) return
    let saved: readonly unknown[] = []
    try { const listed = await lane.client.call('session.list', { scope: 'global', limit: DISCOVERY_SESSION_LIMIT }); if (listed.ok === true && Array.isArray(listed.sessions)) saved = listed.sessions }
    catch (e) { if (!(e instanceof DaemonRpcError)) throw e }
    const explicit = new Set([...lane.workspaces.values()].filter(r => r.discover !== true).map(r => r.projectDir))
    const known = this.derived.get(machine.id) ?? new Set<string>(), fresh = new Map<string, PoolWorkspace>()
    for (const row of [...active, ...saved]) {
      if (!isRecord(row) || (typeof row.parent_session_id === 'string' && row.parent_session_id) || row.kind === 'subagent' || row.session_kind === 'subagent') continue
      const cwd = cleanDirectory(row.cwd)
      if (cwd === undefined || explicit.has(cwd)) continue
      const id = derivedWorkspaceId(machine.id, cwd)
      if (this.workspaces.has(id) || fresh.has(id)) continue
      if (known.size + fresh.size >= MAX_DERIVED_WORKSPACES) break
      fresh.set(id, {
        id, label: `${machine.label} · ${basename(cwd) || cwd}`, endpoint: machine.endpoint, projectDir: cwd, autoConnect: true,
        ...(machine.bootstrapConsent === undefined ? {} : { bootstrapConsent: machine.bootstrapConsent }),
        ...(machine.updateConsent === undefined ? {} : { updateConsent: machine.updateConsent }),
      })
    }
    if (fresh.size === 0) return
    for (const [id, ws] of fresh) {
      known.add(id); this.workspaces.set(id, ws); this.owners.set(id, lane); indexWorkspaceOnLane(lane, ws)
      this.projections.set(id, emptyProjection(id)); this.setHealth(id, lane.health ?? { state: 'connecting', degraded: lane.degraded })
    }
    this.derived.set(machine.id, known)
  }

  derivedProjectDir(workspaceId: string): string | undefined { for (const ids of this.derived.values()) if (ids.has(workspaceId)) return this.workspaces.get(workspaceId)?.projectDir; return undefined }

  derivedWorkspaces(): readonly PoolDerivedWorkspace[] {
    const rows: PoolDerivedWorkspace[] = []
    for (const [machineId, ids] of this.derived) for (const id of ids) { const ws = this.workspaces.get(id); if (ws) rows.push({ id, label: ws.label, projectDir: ws.projectDir, machineId }) }
    return rows
  }

  machines(): readonly PoolMachine[] {
    const rows: PoolMachine[] = []
    for (const lane of this.lanes) {
      const members = [...lane.workspaces.values()]
      if (members.length === 0) continue
      const entries = members.filter(r => r.discover === true)
      const head = [...(entries.length > 0 ? entries : members)].sort((a, b) => a.id.localeCompare(b.id))[0]!
      const route = (lane.entry.routes?.length ?? 0) > 0 ? routesOf(lane.entry)[lane.routeIndex]?.via : undefined
      rows.push({
        id: head.id, label: head.label, health: this.health(head.id)?.state ?? 'offline', readOnly: !lane.signedCommands,
        modelsSupported: lane.modelsSupported, workspaceIds: members.filter(r => r.discover !== true).map(r => r.id).sort(),
        ...(route === undefined ? {} : { route }), ...(lane.verified ? { runtimeId: lane.runtimeId } : {}),
      })
    }
    for (const ws of this.workspaces.values()) if (ws.discover === true && !this.owners.has(ws.id)) rows.push({ id: ws.id, label: ws.label, health: 'offline', readOnly: true, modelsSupported: false, workspaceIds: [] })
    return rows
  }

  async callModel(machineId: string, method: string, params: Readonly<Record<string, unknown>>, options: DaemonCallOptions = {}): Promise<PoolCallResult> {
    if (!MODEL_METHODS.has(method)) return rejectCall('forbidden', `Daemon method is not a Hub model method: ${method}`)
    const lane = this.owners.get(machineId)
    if (!lane || this.stopped || !lane.client.online || this.health(machineId)?.state !== 'online') return rejectCall('unavailable', 'The machine is not online')
    if (!lane.modelsSupported) return rejectCall('unsupported', "This machine runs a Xerxes version that cannot run Xerxes's model calls. Update Xerxes there.")
    try {
      const res = await lane.client.call(method, params, { timeoutMs: MODEL_CALL_TIMEOUT_MS, ...options })
      return res.ok === false ? rejectCall(typeof res.code === 'string' ? res.code : 'daemon_rejected', typeof res.error === 'string' ? res.error : 'The daemon refused the model request') : { state: 'accepted', result: res }
    } catch (e) { return rejectCall(e instanceof DaemonRpcError ? 'daemon_rejected' : 'unavailable', e instanceof Error ? e.message : String(e)) }
  }

  private ownLane(): Lane | undefined {
    const socketPath = this.options.ownSocketPath
    return socketPath === undefined ? undefined : this.endpoints.get(JSON.stringify({ kind: 'local', socketPath } satisfies PoolEndpoint))
  }

  /** The machine that keeps the owner's chat, or undefined when this Hub has no such runtime registered. */
  ownerChatMachine(): PoolMachine | undefined {
    const lane = this.ownLane()
    return lane === undefined ? undefined : this.machines().find(m => this.owners.get(m.id) === lane)
  }

  /** Projects on the other linked machines, so the owner's chat can see and steer them too. */
  ownerChatRemotes(): readonly Readonly<Record<string, string>>[] {
    const own = this.ownLane(), clean = (text: string, max: number): string => text.replace(/[\x00-\x1f\x7f]+/g, ' ').trim().slice(0, max)
    const rows: Record<string, string>[] = []
    for (const machine of this.machines()) {
      const lane = this.owners.get(machine.id)
      if (!lane || lane === own || !lane.verified || !lane.client.online || lane.socketPath === undefined) continue
      const host = clean(machine.label, 64) || 'remote'
      for (const ws of lane.workspaces.values()) {
        if (ws.discover !== true && !/[\x00-\x1f\x7f]/.test(ws.projectDir)) rows.push({ id: ws.id, label: `${clean(basename(ws.projectDir), 80) || ws.projectDir.slice(0, 80)} (${host})`, host, project_dir: ws.projectDir, socket_path: lane.socketPath })
      }
    }
    return rows.slice(0, 32)
  }

  async callOwnerChat(method: HubOwnerChatDaemonMethod, params: Readonly<Record<string, unknown>>): Promise<PoolCallResult> {
    const lane = this.ownLane()
    if (!lane || this.stopped || !lane.verified || !lane.client.online) return rejectCall('unavailable', 'Xerxes on the computer that runs this Hub is not connected. Try again in a moment.')
    if (!lane.signedCommands || !lane.ownerChatSupported) return rejectCall('unsupported', 'Update Xerxes on the computer that runs this Hub to open this chat here.')
    if (!isRecord(params.hub_auth)) return rejectCall('invalid_request', 'Owner chat requests must be signed')
    // A connection answers in order, and confirming waits for the whole command. On the shared connection that
    // would hold up polling and Stop, and then time out every project on this computer.
    const own = method !== 'superagent.respond' ? undefined : new HubDaemonClient({
      ...this.options.clientOptions, projectDir: lane.entry.projectDir, socketPath: lane.socketPath ?? this.options.ownSocketPath ?? '',
    })
    let sent = own === undefined
    try {
      if (own) { await own.connect(); sent = true }
      const res = own ? await own.call(method, params, { timeoutMs: OWNER_CONFIRM_TIMEOUT_MS, signal: lane.abort.signal }) : await lane.client.call(method, params)
      return res.ok === false ? rejectCall(typeof res.code === 'string' ? res.code : 'daemon_rejected', typeof res.error === 'string' ? res.error : 'Xerxes refused the request') : { state: 'accepted', result: res }
    } catch (e) {
      if (sent && e instanceof DaemonTransportError && e.written && method !== 'superagent.open') return { state: 'unknown', error: { code: 'outcome_unknown', message: 'The connection dropped before Xerxes answered. Check the chat before you send this again.' } }
      return rejectCall(e instanceof DaemonRpcError ? 'daemon_rejected' : 'unavailable', e instanceof Error ? e.message : String(e))
    } finally { own?.close() }
  }

  lessonWorkspaces(): readonly PoolLessonWorkspace[] {
    const rows: PoolLessonWorkspace[] = []
    for (const [id, ws] of this.workspaces) {
      const lane = this.owners.get(id)
      if (ws.discover !== true && lane && !this.stopped && lane.verified && lane.signedCommands && lane.lessonsSupported && lane.client.online && this.health(id)?.state === 'online') {
        rows.push({ id, projectDir: ws.projectDir, runtimeId: lane.runtimeId })
      }
    }
    return rows
  }

  async callLessons(workspaceId: string, method: string, params: Readonly<Record<string, unknown>>, options: DaemonCallOptions = {}): Promise<PoolCallResult> {
    if (!LESSON_METHODS.has(method)) return rejectCall('forbidden', 'Daemon method is not a Hub lesson method')
    const ws = this.workspaces.get(workspaceId), lane = this.owners.get(workspaceId)
    if (!ws || ws.discover === true || !lane || this.stopped || !lane.verified || !lane.client.online || this.health(workspaceId)?.state !== 'online') return rejectCall('unavailable', 'Workspace is not online and verified')
    if (!lane.signedCommands) return rejectCall('read_only', READ_ONLY_MESSAGE)
    if (!lane.lessonsSupported) return rejectCall('unsupported', 'This daemon does not support shared lesson sync')
    if (params.project_dir !== ws.projectDir || !isRecord(params.hub_auth)) return rejectCall('invalid_request', 'Lesson requests must be signed with the workspace project_dir')
    const scoped = { ...params, project_dir: ws.projectDir }
    if (method === 'lessons.shared.apply' && (!Array.isArray(params.lessons) || params.lessons.length > SHARED_LESSON_LIMITS.applyLessons)) return rejectCall('invalid_request', 'Too many lessons in an apply batch')
    try {
      if (Buffer.byteLength(JSON.stringify(scoped)) > SHARED_LESSON_LIMITS.payloadBytes) return rejectCall('invalid_request', 'Lesson request exceeds 1 MiB')
      const timeoutMs = options.timeoutMs === undefined || !Number.isFinite(options.timeoutMs) ? LESSON_CALL_TIMEOUT_MS : Math.max(1, Math.min(options.timeoutMs, LESSON_CALL_TIMEOUT_MS))
      const res = await lane.client.call(method, scoped, { ...options, timeoutMs })
      if (Buffer.byteLength(JSON.stringify(res)) > SHARED_LESSON_LIMITS.payloadBytes) return rejectCall('invalid_response', 'Lesson reply exceeds 1 MiB')
      return res.ok === false ? rejectCall(typeof res.code === 'string' ? res.code : 'daemon_rejected', typeof res.error === 'string' ? res.error : 'Daemon refused lesson sync') : { state: 'accepted', result: res }
    } catch (e) { return rejectCall(e instanceof DaemonRpcError ? 'daemon_rejected' : 'unavailable', e instanceof Error ? e.message : String(e)) }
  }

  private async summaries(lane: Lane): Promise<void> {
    const res = await lane.client.call('session.active_list', { history_limit: 0 })
    if (res.ok !== true || !Array.isArray(res.sessions)) throw new Error('Daemon did not return session summaries')
    await this.discover(lane, res.sessions)
    const nowIso = new Date().toISOString()
    for (const [id, ws] of lane.workspaces) {
      const summaries = res.sessions.filter(r => isRecord(r) && (r.cwd === ws.projectDir || r.project_dir === ws.projectDir))
      this.publish(id, replaceSessionSummaries(this.projections.get(id)!, summaries, nowIso))
    }
  }

  private async ingest(lane: Lane, payload: Record<string, unknown>): Promise<void> {
    if (!Array.isArray(payload.events)) throw new Error('Daemon event batch has no events array')
    let prevSeq = -1, run: { workspace: PoolWorkspace; events: UpstreamEvent[] } | undefined
    const flushRun = async (): Promise<void> => { if (!run) return; const cur = run; run = undefined; await this.storeRun(lane, cur.workspace, cur.events) }
    const pushEvent = async (ev: UpstreamEvent): Promise<void> => {
      const targets = lane.workspacesByDir.get(ev.project_dir)
      if (!targets || targets.length === 0) return
      if (targets.length === 1) {
        if (run && run.workspace.id === targets[0]!.id) { run.events.push(ev); return }
        await flushRun(); run = { workspace: targets[0]!, events: [ev] }; return
      }
      await flushRun()
      for (const ws of targets) await this.storeRun(lane, ws, [ev])
    }
    for (const value of payload.events) {
      // The owner's private chat. Older runtimes still journal it; it must never reach the log other people can read.
      if (isRecord(value) && value.type === 'superagent_event') continue
      if (isRecord(value) && typeof value.type === 'string' && (isPrivateProviderType(value.type) || (isRecord(value.payload) && value.payload.flow === 'provider'))) continue
      const ev = parseUpstreamEvent(value)
      if (!ev) throw new Error('Malformed daemon journal event; refusing to advance the upstream cursor')
      if (ev.sequence <= prevSeq) throw new Error('Daemon journal batch is not ordered')
      prevSeq = ev.sequence
      if (ev.runtime_id !== lane.runtimeId) throw new Error('Daemon journal runtime identity changed without a new handshake')
      const norm = normalizeDelta(ev)
      if (norm !== undefined) {
        const { field, text: delta, event: canon, hasExtra } = norm
        const key = hasExtra
          ? (() => { const { [field]: _t, ...rest } = canon.payload; return canonicalJson([canon.type, canon.project_dir, canon.session_id ?? null, rest]) })()
          : `${canon.type}\0${canon.project_dir}\0${canon.session_id ?? ''}\0`
        if (lane.deltas && lane.deltas.key !== key) { const m = this.takeDeltas(lane); if (m) await pushEvent(m) }
        if (!lane.deltas) { await flushRun(); lane.deltas = { key, field, first: canon, last: canon, text: delta, generation: lane.generation } }
        else { lane.deltas.last = canon; lane.deltas.text += delta }
        if (lane.deltas.text.length >= COALESCE_MAX_CHARS) { const m = this.takeDeltas(lane); if (m) await pushEvent(m) }
        continue
      }
      const m = this.takeDeltas(lane); if (m) await pushEvent(m)
      await pushEvent(ev)
    }
    await flushRun(); this.scheduleDeltaFlush(lane)
  }

  private async storeRun(lane: Lane, ws: PoolWorkspace, events: readonly UpstreamEvent[]): Promise<void> {
    const tagged = lane.streamId === undefined ? events : events.map(e => ({ ...e, stream_id: lane.streamId! }))
    await this.options.sink.ingest(lane.runtimeId, ws.id, tagged)
    let proj = this.projections.get(ws.id)!, changed = false
    for (const ev of events) { if (!this.skipDeltaProjection(ws.id, ev)) { proj = reduceProjectionEvent(proj, ev, ws.projectDir); changed = true } }
    if (changed) this.publish(ws.id, proj)
  }

  private skipDeltaProjection(wsId: string, ev: UpstreamEvent): boolean {
    const key = `${wsId}\0${ev.session_id ?? ''}`
    if (ev.type !== 'text_part' && ev.type !== 'think_part') { this.deltaProjectedAt.delete(key); return false }
    const now = Date.now(), last = this.deltaProjectedAt.get(key)
    if (last !== undefined && now - last < DELTA_PROJECTION_INTERVAL_MS) return true
    this.deltaProjectedAt.delete(key); this.deltaProjectedAt.set(key, now)
    if (this.deltaProjectedAt.size > 4096) this.deltaProjectedAt.delete(this.deltaProjectedAt.keys().next().value!)
    return false
  }

  private takeDeltas(lane: Lane): UpstreamEvent | undefined {
    const buf = lane.deltas
    clearTimeout(lane.deltaTimer); lane.deltaTimer = undefined
    if (!buf) return undefined
    lane.deltas = undefined
    return buf.generation === lane.generation ? { ...buf.last, payload: { ...buf.first.payload, [buf.field]: buf.text } } : undefined
  }

  private async flushDeltas(lane: Lane): Promise<void> {
    const merged = this.takeDeltas(lane)
    if (!merged) return
    for (const ws of lane.workspacesByDir.get(merged.project_dir) ?? []) await this.storeRun(lane, ws, [merged])
  }

  private scheduleDeltaFlush(lane: Lane): void {
    if (!lane.deltas || lane.deltaTimer !== undefined) return
    const gen = lane.generation
    lane.deltaTimer = setTimeout(() => { lane.deltaTimer = undefined; this.enqueue(lane, async () => { if (gen === lane.generation) await this.flushDeltas(lane) }) }, this.options.coalesceMs ?? 150)
    lane.deltaTimer.unref?.()
  }

  private dropDeltas(lane: Lane): void { clearTimeout(lane.deltaTimer); lane.deltaTimer = undefined; lane.deltas = undefined }

  private async gap(lane: Lane, payload: Record<string, unknown>): Promise<void> {
    await this.flushDeltas(lane); await this.summaries(lane)
    this.options.onGap?.({ runtimeId: lane.runtimeId, workspaceIds: [...lane.workspaces.keys()], reason: typeof payload.reason === 'string' ? payload.reason : 'retention', ...(typeof payload.watermark === 'string' ? { watermark: payload.watermark } : {}) })
  }

  private publish(id: string, proj: WorkspaceProjection): void { this.projections.set(id, proj); this.options.onProjection?.(id, proj) }
  private setHealth(id: string, health: PoolHealth): void {
    const before = this.healthByWorkspace.get(id); this.healthByWorkspace.set(id, health)
    if (before?.state !== health.state || before.degraded !== health.degraded) this.options.onHealth?.(id, health)
  }
  private setLaneHealth(lane: Lane, state: WorkspaceHealth, message?: string): void {
    const health: PoolHealth = { state, degraded: lane.degraded, ...(lane.verified ? { runtimeId: lane.runtimeId } : {}), ...(lane.instanceId === undefined ? {} : { instanceId: lane.instanceId }), ...(message === undefined ? {} : { message }) }
    lane.health = health
    for (const id of lane.workspaces.keys()) this.setHealth(id, health)
  }
}
