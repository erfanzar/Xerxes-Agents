// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { daemonPaths } from '../daemon/paths.js'
import { canSeeWorkspace, hasScope, type HubGrant } from '../security/principal.js'
import { HubCommandRouter } from './commandRouter.js'
import { HubEventStore, type HubEventStoreOptions, type UpstreamEvent as StoredUpstreamEvent } from './eventStore.js'
import { resolveHubExposure, type HubExposure, type HubExposureConfig, type HubTunnelHandle, type HubTunnelRequest } from './exposure.js'
import type { HubIdentityAdmin } from './identity/index.js'
import type { AuthenticatedContext, HubIdentityPort } from './identityPort.js'
import { HubLessonSync } from './lessonSync.js'
import type { HubHandle, HubWorkspaceHealth } from './lifecycle.js'
import type { HubPaths } from './paths.js'
import type { HubEventSink, UpstreamEvent } from './ports.js'
import { HubProtocolError, type HubMethod } from './protocol.js'
import { HubRelayConnector, type HubRelayConnectorOptions } from './relayConnector.js'
import { HubRuntimePool, type HubRuntimePoolOptions, type PoolWorkspace } from './runtimePool.js'
import { HubServer, type HubMethodHandler, type HubServerOptions } from './server.js'
import type { HubSigner } from './signer.js'
import { createHubSlackIntegration, type HubSlackIntegration, type HubSlackOptions } from './slack/integration.js'
import { SubscriptionManager, type SubscriptionManagerOptions } from './subscriptions.js'
import { createProductionRiskHost } from './supervisor/abilities/riskHost.js'
import {
  SUPERVISOR_SETUP_HINT, SupervisorGrantOverlay, createHubSupervisor, createUnsupportedSupervisorHandlers, withDefaultSpendBound,
  type HubSupervisor, type PushLike, type SupervisorModelPort, type SupervisorQuotas,
} from './supervisor/index.js'
import { SupervisorModelControl } from './supervisor/modelControl.js'
import { OwnerChat } from './supervisor/ownerChat.js'
import { messageToWire } from './supervisor/threads.js'
import { allowedModes, type VoiceRuntimeConfig } from './voice/config.js'
import type { HubSpeech } from './voice/builtInSpeech.js'
import { HubVoiceModelStore } from './voice/modelStore.js'
import { createHubVoiceRoute, type HubVoiceRoute } from './voice/route.js'
import { WorkspaceRegistry, type HubWorkspace } from './workspaceRegistry.js'

export type HubServiceLifecycle = Pick<HubHandle, 'registerShutdownHook' | 'setHttpReady'>
export type HubServiceSupervisorConfig =
  | { readonly kind: 'configured'; readonly model: SupervisorModelPort; readonly quotas?: Partial<SupervisorQuotas>; readonly persona?: string; readonly modelSetSessionOnly?: boolean }
  | { readonly kind: 'unconfigured'; readonly reason?: string }

export interface HubServiceOptions {
  readonly paths: HubPaths; readonly signer: HubSigner; readonly identity?: HubIdentityPort; readonly exposure?: HubExposureConfig
  readonly tunnel?: HubTunnelRequest
  readonly relay?: Pick<HubRelayConnectorOptions, 'relayOrigin' | 'roomId' | 'hostSecret' | 'roomKey' | 'createSocket' | 'localFetch' | 'onReady' | 'onDisconnect'>
  readonly staticRoot?: string; readonly registry?: WorkspaceRegistry; readonly lifecycle?: HubServiceLifecycle
  readonly pool?: Partial<Omit<HubRuntimePoolOptions, 'sink' | 'onHealth' | 'onGap' | 'onInterrupted'>>
  readonly server?: Partial<Pick<HubServerOptions, 'clock' | 'maxBufferedBytes' | 'maxConnections' | 'maxConnectionsPerPrincipal' | 'rateLimit' | 'presenceTtlMs' | 'methodHandlers'>>
  readonly subscriptions?: Omit<SubscriptionManagerOptions, 'grantsForPrincipal'>; readonly store?: HubEventStoreOptions
  readonly supervisor?: HubServiceSupervisorConfig
  readonly slack?: Pick<HubSlackOptions, 'oauth' | 'brokerOrigin' | 'brokerEnrollmentToken' | 'fetch'>
  readonly voice?: VoiceRuntimeConfig; readonly voiceModels?: HubVoiceModelStore; readonly speech?: HubSpeech
  readonly voiceModelsEnvironment?: Readonly<Record<string, string | undefined>>; readonly prefetchVoiceModels?: boolean
  readonly sendPush?: PushLike; readonly isHubOwner?: (userId: string) => boolean
  readonly autopilot?: { readonly checkInMs?: number; readonly cooldownMs?: number; readonly maxWakesPerHour?: number }
  readonly watch?: { readonly stallMs?: number; readonly maxAnomalyWakesPerHour?: number; readonly maxReviewWakesPerHour?: number; readonly updateIntervalMs?: number; readonly maxHubWakesPerHour?: number; readonly anomalyCooldownMs?: number }
  readonly registryPollMs?: number; readonly onError?: (error: unknown, context: string) => void
  /** Links the owner's saved SSH machines and returns the ids of those that answered. Receives the SSH targets already online. */
  readonly linkMachines?: (online: ReadonlySet<string>) => Promise<readonly string[]>; readonly linkMachinesMs?: number
}
export interface HubServiceInfo { readonly port: number; readonly hostname: string; readonly origins: readonly string[]; readonly publicOrigin?: string }
export interface HubServiceStatus {
  readonly state: 'created' | 'running' | 'stopped'; readonly identity: 'configured' | 'missing'; readonly fail_closed: boolean
  readonly listening: boolean; readonly message?: string; readonly workspaces: readonly { readonly id: string; readonly health: string; readonly degraded: boolean }[]
}
export interface HubService {
  start(): Promise<HubServiceInfo>; stop(): Promise<void>
  readonly listening: boolean; readonly workspacesSettled: Promise<void>; workspaceHealth(): readonly HubWorkspaceHealth[]; status(): HubServiceStatus
  readonly server: HubServer | undefined; readonly pool: HubRuntimePool | undefined; readonly store: HubEventStore | undefined
  readonly lessonSync: HubLessonSync | undefined; readonly supervisor: HubSupervisor | undefined; readonly relayConnector: HubRelayConnector | undefined
}

export function defaultStaticRoot(): string | undefined {
  for (const rel of ['../../dist/mobile', './mobile']) { const p = fileURLToPath(new URL(rel, import.meta.url)); if (existsSync(p)) return p }
  return undefined
}

export const storeSink = (store: HubEventStore): HubEventSink => ({
  ingest(runtimeId, workspaceId, events: readonly UpstreamEvent[]) {
    const last = events.at(-1)
    if (!last) return
    if (last.stream_id === undefined) throw new Error('Daemon journal batch has no stream identity; refusing to persist it')
    const batch: StoredUpstreamEvent[] = events.map(e => ({ event_id: e.event_id, sequence: e.sequence, cursor: e.cursor, type: e.type, payload: e.payload, occurred_at: e.occurred_at, ...(e.session_id === undefined ? {} : { session_id: e.session_id }) }))
    store.ingest(runtimeId, workspaceId, { stream_id: last.stream_id, events: batch, through_cursor: last.cursor, through_sequence: last.sequence })
  },
  upstreamCursor: runtimeId => store.upstreamCursor(runtimeId)?.last_cursor,
})

export function toPoolWorkspace(w: HubWorkspace): PoolWorkspace {
  const endpoint: PoolWorkspace['endpoint'] = w.endpoint.kind === 'local'
    ? { kind: 'local', socketPath: w.endpoint.socketPath ?? daemonPaths(w.projectDir).socketPath }
    : { kind: 'ssh', sshAlias: w.endpoint.sshAlias, ...(w.endpoint.remoteSocketPath === undefined ? {} : { remoteSocketPath: w.endpoint.remoteSocketPath }) }
  return {
    id: w.id, label: w.label, endpoint, projectDir: w.projectDir, autoConnect: w.connection.autoConnect,
    bootstrapConsent: w.consent.bootstrap, updateConsent: w.consent.update,
    ...(w.connection.discover === true ? { discover: true } : {}),
    ...(w.routes?.length ? { routes: w.routes.map(r => ({ via: r.via, endpoint: r.endpoint })) } : {}),
  }
}

function buildDeviceHandlers(admin: HubIdentityAdmin): Partial<Record<HubMethod, HubMethodHandler>> {
  const iso = (ms: number | null): string | null => (ms === null ? null : new Date(ms).toISOString())
  return {
    'hub.devices.list': ({ context: { principal } }, params) => {
      if (principal.kind !== 'user') throw new HubProtocolError('forbidden', 'only human users can list devices')
      return {
        can_revoke_all: principal.hubOwner,
        devices: admin.listDevices({ ...(principal.hubOwner ? {} : { userId: principal.id }), includeRevoked: params.include_revoked === true }).map(d => ({
          id: d.id, user_id: d.userId, display_name: d.displayName, label: d.label, status: d.status,
          created_at: new Date(d.createdAt).toISOString(), activated_at: iso(d.activatedAt), last_seen_at: iso(d.lastSeenAt),
          expires_at: new Date(d.expiresAt).toISOString(), revoked_at: iso(d.revokedAt), revoked_reason: d.revokedReason, current: d.id === principal.deviceId,
        })),
      }
    },
    'hub.devices.revoke': ({ context: { principal } }, params) => {
      if (principal.kind !== 'user') throw new HubProtocolError('forbidden', 'only human users can revoke devices')
      const deviceId = typeof params.device_id === 'string' ? params.device_id.trim() : ''
      if (!deviceId || deviceId.length > 100) throw new HubProtocolError('invalid_request', 'device_id is required')
      const target = admin.listDevices({ includeRevoked: true }).find(i => i.id === deviceId)
      if (!target) throw new HubProtocolError('not_found', 'device does not exist')
      if (!principal.hubOwner && target.userId !== principal.id) throw new HubProtocolError('forbidden', 'not permitted to revoke another user’s device')
      admin.revokeDevice(deviceId, typeof params.reason === 'string' && params.reason.trim() ? params.reason.trim().slice(0, 120) : 'revoked_by_user')
      return { ok: true, device_id: deviceId }
    },
  }
}

export function createHubService(options: HubServiceOptions): HubService {
  const exposure: HubExposure = resolveHubExposure(options.exposure)
  const registry = options.registry ?? new WorkspaceRegistry(options.paths.workspacesPath)
  const report = (e: unknown, ctx: string): void => { if (options.onError) options.onError(e, ctx); else console.error(`Hub ${ctx} failed`, e) }
  const voiceModels = options.voiceModels ?? new HubVoiceModelStore({ stateDir: options.paths.stateDir, environment: options.voiceModelsEnvironment ?? process.env, onError: (e, c) => report(new Error(`${e.reason} (${String(e.cause)})`), c) })

  let state: 'created' | 'running' | 'stopped' = 'created', registryRevision = -1
  let store: HubEventStore | undefined, subscriptions: SubscriptionManager | undefined, pool: HubRuntimePool | undefined
  let router: HubCommandRouter | undefined, server: HubServer | undefined, supervisor: HubSupervisor | undefined
  let modelControl: SupervisorModelControl | undefined, slack: HubSlackIntegration | undefined, lessonSync: HubLessonSync | undefined, ownerChat: OwnerChat | undefined
  let tunnel: HubTunnelHandle | undefined, relayConnector: HubRelayConnector | undefined
  let settled: Promise<void> = Promise.resolve(), stopping: Promise<void> | undefined
  let registryTimer: ReturnType<typeof setInterval> | undefined, registrySync: Promise<void> = Promise.resolve()
  let linkTimer: ReturnType<typeof setInterval> | undefined, linking = false
  const known = new Map<string, { readonly id: string; readonly label: string; readonly projectDir: string; readonly machine: boolean }>()
  const signatures = new Map<string, string>()

  const listed = () => [...[...known.values()].filter(r => !r.machine).map(r => ({ id: r.id, label: r.label })), ...(pool?.derivedWorkspaces() ?? []).map(r => ({ id: r.id, label: r.label }))]
  const projectDirOf = (id: string): string | undefined => { const e = known.get(id); return e ? (e.machine ? undefined : e.projectDir) : pool?.derivedProjectDir(id) }
  const signature = (w: HubWorkspace): string => JSON.stringify(toPoolWorkspace(w))
  const remember = (w: HubWorkspace): void => { known.set(w.id, { id: w.id, label: w.label, projectDir: w.projectDir, machine: w.connection.discover === true }); signatures.set(w.id, signature(w)) }
  const append = (wsId: string, payload: Record<string, unknown>): void => { try { store?.append({ workspace_id: wsId, type: 'hub.workspace_status', payload }) } catch (e) { report(e, 'workspace status event') } }

  const machinesList = (context: AuthenticatedContext, grants: readonly HubGrant[]): Record<string, unknown> => {
    const owner = context.principal.kind === 'user' && context.principal.hubOwner, now = Date.now()
    return {
      machines: (pool?.machines() ?? []).flatMap(m => {
        const visible = m.workspaceIds.filter(id => owner || canSeeWorkspace(context.principal, grants, id, now))
        return !owner && visible.length === 0 ? [] : [{ id: m.id, label: m.label, health: m.health, read_only: m.readOnly, models_supported: m.modelsSupported, workspace_ids: visible }]
      }),
    }
  }

  async function syncRegistry(runtimePool: HubRuntimePool): Promise<void> {
    const snap = await registry.load()
    if (snap.revision === registryRevision || state !== 'running') return
    registryRevision = snap.revision
    const next = new Map(snap.workspaces.map(w => [w.id, w]))
    for (const id of [...known.keys()]) {
      const row = next.get(id)
      if (row && signatures.get(id) === signature(row)) { known.set(id, { id, label: row.label, projectDir: row.projectDir, machine: row.connection.discover === true }); continue }
      known.delete(id); signatures.delete(id); await runtimePool.removeWorkspace(id); append(id, { health: 'offline', removed: row === undefined })
    }
    const added = snap.workspaces.filter(w => !known.has(w.id))
    for (const w of added) remember(w)
    if (added.length) await runtimePool.addWorkspaces(added.map(toPoolWorkspace))
  }

  const queueRegistrySync = (runtimePool: HubRuntimePool): Promise<void> =>
    (registrySync = registrySync.then(() => settled).then(() => syncRegistry(runtimePool)).catch(e => report(e, 'workspace registry reload')))

  async function linkSavedMachines(runtimePool: HubRuntimePool, link: NonNullable<HubServiceOptions['linkMachines']>): Promise<void> {
    if (linking || state !== 'running') return
    linking = true
    try {
      const online = (id: string): boolean => runtimePool.health(id)?.state === 'online'
      const answered = await link(new Set((await registry.load()).workspaces.flatMap(w => w.connection.discover === true && w.endpoint.kind === 'ssh' && online(w.id) ? [w.endpoint.sshAlias] : [])))
      if (service.status().state !== 'running') return
      await registry.dropClosedDesktopLinks()
      await queueRegistrySync(runtimePool)
      // A machine that answered is reachable now, so do not wait for its slow retry.
      await Promise.all(answered.filter(id => !online(id)).map(id => runtimePool.connectWorkspace(id)))
    } catch (e) { report(e, 'saved machine linking') } finally { linking = false }
  }

  async function teardown(): Promise<void> {
    const errors: unknown[] = []
    clearInterval(linkTimer); linkTimer = undefined
    clearInterval(registryTimer); registryTimer = undefined
    for (const step of [
      () => registrySync, ...(options.voiceModels === undefined ? [() => voiceModels.close()] : []),
      () => relayConnector?.close(), () => server?.stop(), () => tunnel?.close(), () => lessonSync?.close(),
      () => pool?.stop(), () => settled, () => supervisor?.close(), () => slack?.close(),
      () => modelControl?.close(), () => subscriptions?.close(), () => router?.close(), () => store?.close(),
    ]) { try { await step() } catch (e) { errors.push(e) } }
    if (errors.length) throw new AggregateError(errors, `Hub service shutdown failed: ${errors.map(e => (e instanceof Error ? e.message : String(e))).join('; ')}`)
  }

  const service: HubService = {
    get listening() { return state === 'running' }, get workspacesSettled() { return settled },
    get server() { return server }, get pool() { return pool }, get store() { return store },
    get lessonSync() { return lessonSync }, get supervisor() { return supervisor }, get relayConnector() { return relayConnector },

    workspaceHealth() {
      const machines = new Map((pool?.machines() ?? []).map(m => [m.id, m]))
      return [
        ...[...known.values()].filter(r => !r.machine).map(r => ({ id: r.id, health: pool?.health(r.id)?.state ?? 'offline' })),
        ...(pool?.derivedWorkspaces() ?? []).map(r => {
          const m = machines.get(r.machineId)
          return { id: r.id, health: pool?.health(r.id)?.state ?? 'offline', machine_id: r.machineId, project_dir: r.projectDir, label: r.label, ...(m?.runtimeId ? { runtime_id: m.runtimeId } : {}), ...(m?.route ? { route: m.route } : {}) }
        }),
      ]
    },

    status() {
      return {
        state, identity: options.identity ? 'configured' : 'missing', fail_closed: !options.identity, listening: state === 'running',
        ...(!options.identity ? { message: 'No identity subsystem is configured; the Hub refuses every request except GET /healthz.' } : {}),
        workspaces: listed().map(r => { const h = pool?.health(r.id); return { id: r.id, health: h?.state ?? 'offline', degraded: h?.degraded ?? false } }),
      }
    },

    async start() {
      if (state !== 'created') throw new Error('Hub service can only be started once')
      state = 'running'
      try {
        const snap = await registry.load(); registryRevision = snap.revision
        for (const w of snap.workspaces) remember(w)
        store = new HubEventStore(options.paths.databasePath, options.store)
        const identity = options.identity, clock = options.server?.clock
        if (identity && options.isHubOwner) {
          try { slack = createHubSlackIntegration({ ...options.slack, databasePath: options.paths.databasePath, stateDir: options.paths.stateDir, identity, isHubOwner: options.isHubOwner, publicOrigins: exposure.publicOrigins, ...(clock ? { now: clock } : {}) }) }
          catch { report(new Error('Slack setup is unavailable. Check the managed broker or self-hosted OAuth settings.'), 'Slack setup') }
        }
        subscriptions = new SubscriptionManager(store, {
          ...options.subscriptions,
          ...(identity ? { grantsForPrincipal: id => identity.grantsFor(id), ...(identity.grantsVersion ? { grantsVersion: () => identity.grantsVersion?.() } : {}) } : {}),
        })
        const runtimePool = new HubRuntimePool({
          ...options.pool, sink: storeSink(store),
          onHealth: (wsId, h) => { append(wsId, { health: h.state, degraded: h.degraded }); if (h.state === 'online') { lessonSync?.workspaceOnline(); supervisor?.availability.notify(); ownerChat?.reconnected(wsId) } },
          onOwnerChatEvent: payload => { ownerChat?.event(payload) },
          onGap: n => { for (const id of n.workspaceIds) append(id, { gap_reason: n.reason }) },
          onInterrupted: n => { for (const id of n.workspaceIds) append(id, { interrupted: true }) },
          onSetupError: (ids, e) => report(e, `workspace setup ${ids.join(',')}`),
        })
        pool = runtimePool
        lessonSync = new HubLessonSync({ databasePath: options.paths.databasePath, signer: options.signer, backend: runtimePool, onError: report })
        const backend = { call: (wsId: string, m: string, p: Readonly<Record<string, unknown>> = {}, o = {}) => runtimePool.call(wsId, m, p, o), projectDir: projectDirOf }
        const overlay = new SupervisorGrantOverlay()
        if (identity) router = new HubCommandRouter({ databasePath: options.paths.databasePath, backend, identity: overlay.wrapIdentity(identity), signer: options.signer, overlayGrants: () => overlay.current(), ...(clock ? { clock } : {}), onError: report })
        let supervisorHandlers: ReturnType<typeof createUnsupportedSupervisorHandlers>, hubServerRef: HubServer | undefined
        const supCfg = options.supervisor
        if (identity && router) try {
          const commandRouter = router, journal = store
          modelControl = new SupervisorModelControl({
            databasePath: options.paths.databasePath, signer: options.signer, machines: runtimePool, audit: r => identity.audit(r),
            ...(supCfg?.kind === 'configured' ? { fallback: supCfg.model } : {}),
            broadcast: build => { hubServerRef?.sendEventToAll('supervisor.config_changed', r => ownerChat?.configView(r, build(r)) ?? build(r)) },
            onFailover: c => {
              if (!supervisor) return
              const { message } = supervisor.threads.append({ threadId: 'shared', role: 'system', text: c.to === undefined ? `${c.from} is back; Xerxes answers there again.` : `${c.from} is offline; Xerxes is answering on ${c.to} with the same model.` })
              supervisor.threads.emit('shared', 'supervisor.thread_event', { message: messageToWire(message) })
            },
            ...(clock ? { clock } : {}), onError: report,
          })
          const control = modelControl
          supervisor = createHubSupervisor({
            databasePath: options.paths.databasePath, identity, overlay, execute: (c, p) => commandRouter.execute(c, p),
            risk: createProductionRiskHost({
              resolveWorkspaceRoot: projectDirOf,
              serviceControl: {
                hubStatus: async () => service.status() as unknown as Readonly<Record<string, unknown>>,
                workspaceReconnect: async ctx => { const o = await runtimePool.call(ctx.workspaceId, 'acp.reconnect', {}, ctx.signal ? { signal: ctx.signal } : {}); if (o.state !== 'accepted') throw new Error(o.error.message); return o.result },
              },
            }),
            timeZone: () => Intl.DateTimeFormat().resolvedOptions().timeZone,
            resolveWorkspaceRoot: projectDirOf, workspaces: { list: listed, health: id => runtimePool.health(id), projection: id => runtimePool.projection(id) },
            backend, journal, events: { read: (a, f, l, m, t) => journal.read(a, f, l, m, t), watermark: () => journal.watermark(), onEvents: o => journal.onEvents(o) },
            model: control.port, ...(slack?.tools ? { slack: slack.tools } : {}), configStatus: () => control.describe(), diskPolling: {},
            quotas: withDefaultSpendBound(supCfg?.kind === 'configured' ? supCfg.quotas : undefined),
            ...(supCfg?.kind === 'configured' && supCfg.persona !== undefined ? { persona: supCfg.persona } : {}),
            ...(supCfg?.kind === 'configured' && supCfg.modelSetSessionOnly !== undefined ? { modelSetSessionOnly: supCfg.modelSetSessionOnly } : {}),
            ...(options.sendPush ? { sendPush: options.sendPush } : {}), ...(options.isHubOwner ? { isHubOwner: options.isHubOwner } : {}),
            ...(options.autopilot ? { autopilot: options.autopilot } : {}), ...(options.watch ? { watch: options.watch } : {}),
            broadcastAutopilot: (wsId, p) => { hubServerRef?.sendEventToAll('supervisor.autopilot_changed', r => canSeeWorkspace(r.principal, identity.grantsFor(r.principal.id), wsId, Date.now()) ? p : undefined) },
            broadcastWatch: (wsId, tId, p) => { hubServerRef?.sendEventToAll('supervisor.watch_update', r => hasScope(r.principal, identity.grantsFor(r.principal.id), { workspaceId: wsId, sessionId: tId }, 'session.read', Date.now()) ? p : undefined) },
            ...(clock ? { clock } : {}), onError: report,
          })
          const chat = new OwnerChat({
            pool: runtimePool, signer: options.signer, grantsFor: id => identity.grantsFor(id), audit: r => identity.audit(r),
            broadcast: (type, build) => { hubServerRef?.sendEventToAll(type, build) }, ...(clock ? { clock } : {}), onError: report,
          })
          ownerChat = chat
          supervisorHandlers = { ...chat.handlers({ ...supervisor.handlers, ...control.handlers }), 'hub.machines.list': ctx => machinesList(ctx.context, ctx.grants) }
        } catch (e) {
          report(e, 'supervisor start'); try { modelControl?.close() } catch { /* reported */ }
          modelControl = undefined; supervisor = undefined
          supervisorHandlers = createUnsupportedSupervisorHandlers(`Xerxes could not start on this Hub: ${e instanceof Error ? e.message : String(e)}`)
        } else supervisorHandlers = createUnsupportedSupervisorHandlers(supCfg?.kind === 'unconfigured' && supCfg.reason !== undefined ? supCfg.reason : SUPERVISOR_SETUP_HINT)

        const voiceRoute: HubVoiceRoute | undefined = identity && supervisor && options.voice && allowedModes(options.voice).length > 0
          ? createHubVoiceRoute({ identity, supervisor: ownerChat?.voice(supervisor.voice) ?? supervisor.voice, config: options.voice, ...(clock ? { clock } : {}), onError: report }) : undefined
        const identityAdmin = identity && 'admin' in identity ? (identity as { readonly admin?: HubIdentityAdmin }).admin : undefined
        const staticRoot = options.staticRoot ?? defaultStaticRoot()
        server = new HubServer({
          ...options.server, ...(voiceRoute ? { voice: voiceRoute } : {}), ...(slack ? { slack } : {}), voiceModels, ...(options.speech ? { speech: options.speech } : {}),
          methodHandlers: { ...(identityAdmin ? buildDeviceHandlers(identityAdmin) : {}), ...options.server?.methodHandlers, ...supervisorHandlers },
          hubId: options.signer.hubId, exposure, store, subscriptions,
          workspaces: { list: listed, health: id => runtimePool.health(id), projection: id => runtimePool.projection(id), readOnly: id => runtimePool.readOnly(id) },
          backend, ...(identity ? { identity } : {}), ...(router ? { router } : {}), ...(staticRoot ? { staticRoot } : {}),
          ready: () => state === 'running', onError: report,
        })
        const hubServer = server; hubServerRef = hubServer
        supervisor?.attachSink({ send: (ids, type, p) => { hubServer.sendEventToPrincipals(ids, type, p) } })
        const listening = server.start(), hostAddr = listening.hostname.includes(':') ? `[${listening.hostname}]` : listening.hostname
        let publicOrigin: string | undefined
        if (options.relay) {
          relayConnector = new HubRelayConnector({ ...options.relay, localHubOrigin: `${exposure.tls ? 'https' : 'http'}://${hostAddr}:${listening.port}`, onError: (e, c) => report(e, `relay ${c}`) })
          relayConnector.start(); publicOrigin = options.relay.relayOrigin
        }
        if (options.tunnel) {
          const target = `http://${hostAddr}:${listening.port}`
          tunnel = options.tunnel.kind === 'tailscale' ? await options.tunnel.port.serve({ target, httpsPort: options.tunnel.httpsPort ?? 443 }) : await options.tunnel.port.expose({ target, hostname: options.tunnel.hostname })
          publicOrigin = tunnel.publicOrigin
          if (publicOrigin !== undefined && !listening.origins.includes(publicOrigin)) throw new Error(`Tunnel origin ${publicOrigin} is not in the configured public origins; add it explicitly or stop the tunnel`)
        }
        options.lifecycle?.registerShutdownHook(() => service.stop())
        options.lifecycle?.setHttpReady(true); lessonSync.start()
        if (options.prefetchVoiceModels) void voiceModels.prefetch().catch(e => report(e, 'voice model prefetch'))
        settled = runtimePool.start(snap.workspaces.map(toPoolWorkspace)).catch(e => report(e, 'workspace start'))
        const pollMs = options.registryPollMs ?? 3000
        if (pollMs > 0) {
          registryTimer = setInterval(() => { void queueRegistrySync(runtimePool) }, pollMs)
          registryTimer.unref?.()
        }
        const link = options.linkMachines
        if (link) {
          void settled.then(() => linkSavedMachines(runtimePool, link))
          linkTimer = setInterval(() => { void linkSavedMachines(runtimePool, link) }, options.linkMachinesMs ?? 5 * 60_000)
          linkTimer.unref?.()
        }
        return { ...listening, ...(publicOrigin === undefined ? {} : { publicOrigin }) }
      } catch (e) { try { await teardown() } catch (c) { report(c, 'startup cleanup') } state = 'stopped'; throw e }
    },

    stop() { if (stopping) return stopping; options.lifecycle?.setHttpReady(false); state = 'stopped'; return (stopping = teardown()) },
  }
  return service
}
