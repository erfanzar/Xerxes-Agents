// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ChildProcess } from 'node:child_process'
import { createHmac, randomBytes } from 'node:crypto'
import { EventEmitter } from 'node:events'
import { lstatSync, readFileSync } from 'node:fs'
import { access } from 'node:fs/promises'
import { Socket } from 'node:net'
import { join } from 'node:path'

import { errorMessage, isRecord } from '../../core/parse.js'
import { releaseIdleProjectDaemon } from '../../ui/lib/daemonMigration.js'
import { canonicalProjectDir, daemonAddress, launchDaemon, legacyProjectDaemonPaths, xerxesHome, type Env } from './spawn.js'

export const MAX_FRAME_BYTES = 16 * 1024 * 1024
const CONNECT_TIMEOUT_MS = 2_000, STARTUP_TIMEOUT_MS = 15_000, DEFAULT_DEADLINE_MS = 120_000
const POLL_MS = 25, RETRY_BASE_MS = 250, RETRY_MAX_MS = 5_000, SILENT_CLOSE_LIMIT = 2
const REMOTE_BUSY_RECHECK_MS = 120_000, REMOTE_GOAL_ROUND_RECHECK_MS = 20_000

interface Waiter { method: string; startedAt: number; resolve: (v: Record<string, unknown>) => void; reject: (e: Error) => void; timer: NodeJS.Timeout }

export interface DaemonRpcOptions {
  personalDesktop?: boolean | 'settings'
  projectDir?: string; env?: Env; deadlineMs?: number; socketPath?: string
  launch?: typeof launchDaemon; isProcessAlive?: (pid: number) => boolean; startupTimeoutMs?: number
  remoteUpdate?: (force: boolean) => Promise<Record<string, unknown>>
  reconnectRemote?: (signal: AbortSignal) => Promise<string>
  expectedRemoteBuildId?: () => string | undefined
  providerRelay?: (binding: string, frame: Readonly<Record<string, unknown>>, signal: AbortSignal) => Promise<unknown>
}

export class DaemonRpc extends EventEmitter {
  private readonly personalDesktop: boolean | 'settings'
  private personalSocket: Socket | null = null
  readonly projectDir: string
  private externalSocket: string | undefined
  private readonly reconnectRemote: DaemonRpcOptions['reconnectRemote']
  private readonly lifecycle = new AbortController()
  private readonly env: Env; private readonly deadlineMs: number; private readonly launch: typeof launchDaemon
  private readonly isProcessAlive: ((pid: number) => boolean) | undefined; private readonly startupTimeoutMs: number
  private readonly remoteUpdate: DaemonRpcOptions['remoteUpdate']; private readonly expectedRemoteBuildId: DaemonRpcOptions['expectedRemoteBuildId']
  private readonly providerRelay: DaemonRpcOptions['providerRelay']
  private socket: Socket | null = null; private pendingChunks: string[] = []; private pendingBytes = 0
  private seq = 1; private readonly waiters = new Map<number, Waiter>(); private initializeWaiters = 0
  private lastActivityAt = 0; private connecting: Promise<void> | null = null; private retryTimer: NodeJS.Timeout | null = null
  private retries = 0; private heardSinceAttach = false; private silentCloses = 0; private remoteUpdatesInFlight = 0
  private previouslyConnected = false; private connectionLeaseToken: string | undefined; private connectionLeaseAttached = false
  private stopped = false; private stderrRing: string[] = []; private writeTail: Promise<void> = Promise.resolve()
  private launchedProcess: ChildProcess | null = null; private privateRelayCalls = 0
  private remoteBusy: { result: Record<string, unknown>; until: number } | undefined
  private readonly silentSockets = new WeakSet<Socket>()

  constructor(options: DaemonRpcOptions = {}) {
    super()
    this.externalSocket = options.socketPath; this.reconnectRemote = options.reconnectRemote
    this.remoteUpdate = options.remoteUpdate; this.expectedRemoteBuildId = options.expectedRemoteBuildId; this.providerRelay = options.providerRelay
    this.projectDir = options.socketPath ? (options.projectDir ?? '/') : canonicalProjectDir(options.projectDir)
    this.env = options.env ?? process.env; this.deadlineMs = options.deadlineMs ?? DEFAULT_DEADLINE_MS
    this.personalDesktop = options.socketPath === undefined && !options.reconnectRemote && !this.env.XERXES_DAEMON_SOCKET
      ? options.personalDesktop ?? false : false
    this.launch = options.launch ?? launchDaemon; this.isProcessAlive = options.isProcessAlive
    this.startupTimeoutMs = Math.max(1, options.startupTimeoutMs ?? STARTUP_TIMEOUT_MS)
  }

  get online(): boolean { return this.socket !== null }
  onEvent(h: (type: string, payload: Record<string, unknown>) => void): void { this.on('event', h) }
  offEvent(h: (type: string, payload: Record<string, unknown>) => void): void { this.off('event', h) }
  onConnection(h: (online: boolean) => void): void { this.on('connection', h) }

  // Only the local Electron main process holds this authority. Never put the
  // daemon key in renderer IPC, the socket request or a remote tunnel.
  private personalProof(binding = this.projectDir): string | undefined {
    if (!this.personalDesktop || !this.socket || this.personalSocket !== this.socket) return undefined
    try {
      const path = join(xerxesHome(this.env), 'daemon', 'desktop-personal.key')
      const stat = lstatSync(path)
      if (!stat.isFile() || stat.size !== 32 || (process.getuid && (stat.uid !== process.getuid() || (stat.mode & 0o077)))) return undefined
      const nonce = `${Date.now()}:${randomBytes(16).toString('hex')}`
      return `${nonce}:${createHmac('sha256', readFileSync(path)).update(`${nonce}:${binding}`).digest('hex')}`
    } catch { return undefined } // Older daemons have no key; ordinary chat still works.
  }

  async call<T = Record<string, unknown>>(method: string, params: Record<string, unknown> = {}): Promise<T> {
    const settings = this.personalDesktop === 'settings'
    if (settings && (params.global !== true || !['personalization.get', 'personalization.update', 'personalization.scan', 'personalization.superagent'].includes(method))) throw new Error('Invalid settings request.')
    if (!settings && method.startsWith('personalization.') && (!this.personalDesktop || params.global === true || !this.socket || this.personalSocket !== this.socket)) throw new Error('Personalization requires a local Desktop window.')
    if (Object.hasOwn(params, 'personalization_proof')) { params = { ...params }; delete params.personalization_proof }
    await this.ensure()
    if (method === 'factory.run') {
      const proof = this.personalProof('\0factory.run')
      if (!proof) throw new Error('Use Darius Immortals in a local Desktop workspace.')
      params = { ...params, proof }
    }
    if (method === 'factory.names') {
      const proof = this.personalProof('\0factory.names')
      if (!proof) throw new Error('Job names require the local Desktop app.')
      params = { proof }
    }
    if (method === 'mcp.connectors') {
      const proof = this.personalProof('\0mcp.connectors')
      if (!proof) throw new Error('Connect plugins from a local Desktop workspace.')
      params = { ...params, proof }
    }
    if (method === 'mcp.google') {
      const proof = this.personalProof('\0mcp.google')
      if (!proof) throw new Error('Google sign-in requires a local Desktop workspace. Reconnect and try again.')
      params = { ...params, proof }
    }
    if (method === 'superagent.attach') {
      const screen = params.screen === true
      if (screen && (typeof params.screen_ticket !== 'string' || !/^[a-f0-9-]{36}$/u.test(params.screen_ticket))) throw new Error('Review the screenshot before sharing it.')
      const proof = typeof params.path === 'string' && this.personalProof((screen ? `superagent.attach.screen\0${params.screen_ticket}\0` : 'superagent.attach\0') + params.path)
      if (!proof) throw new Error('Attachments require the local Desktop daemon. Reconnect and try again.')
      params = { path: params.path, proof, ...(screen ? { screen: true, screen_ticket: params.screen_ticket } : {}) }
    }
    if (method === 'superagent.computer_use') {
      // Only one boolean switch is forwarded; the owner proof is minted here, never by the renderer.
      if (typeof params.autonomous === 'boolean') {
        const proof = this.personalProof('\0superagent.computer_use.autonomous')
        if (!proof) throw new Error('Autonomous computer control can only be changed from the local Desktop app.')
        params = { autonomous: params.autonomous, proof }
      } else if (typeof params.enabled !== 'boolean') params = {}
      else {
        const proof = this.personalProof('\0superagent.computer_use')
        if (!proof) throw new Error('Screen control can only be changed from the local Desktop app.')
        params = { enabled: params.enabled, proof }
      }
    }
    if (method === 'initialize' && this.connectionLeaseToken && !this.connectionLeaseAttached) {
      try {
        const lease = await this.send<Record<string, unknown>>('connection.lease', { token: this.connectionLeaseToken, project_dir: this.projectDir })
        if (lease.ok === true) this.connectionLeaseAttached = true; else this.connectionLeaseToken = undefined
      } catch (error) {
        if (error instanceof Error && /^rpc( -\d+|:)/.test(error.message)) this.connectionLeaseToken = undefined; else throw error
      }
    }
    // A settings socket never initializes a chat. Bind each proof to one method
    // in a namespace that cannot be a project path.
    const proof = settings ? this.personalProof(`\0${method}`) : method === 'initialize' ? this.personalProof() : undefined
    if (settings && !proof) throw new Error('Cannot verify the local Desktop owner.')
    if (proof) params = { ...params, personalization_proof: proof }
    const result = await this.send<T>(method, method === 'initialize' || method === 'session.open'
      ? { ...params, project_dir: this.projectDir, ...(method === 'initialize' ? { session_owned_turns: true, ...(!this.externalSocket ? { superagent_questions: true } : {}) } : {}) } : params)
    if (method === 'initialize' && isRecord(result) && result.connection_lease_supported === true && !this.connectionLeaseAttached) {
      try {
        const lease = await this.send<Record<string, unknown>>('connection.lease', {})
        if (lease.ok === true && typeof lease.token === 'string') { this.connectionLeaseToken = lease.token; this.connectionLeaseAttached = true }
      } catch {}
    }
    return method === 'initialize' && this.externalSocket && this.expectedRemoteBuildId?.()
      ? { ...result, desktop_expected_daemon_build_id: this.expectedRemoteBuildId() } : result
  }

  async restartRuntime(allowLegacy = false, force = false): Promise<Record<string, unknown>> {
    if (this.externalSocket && this.remoteUpdate) {
      if (!force && this.remoteBusy && Date.now() < this.remoteBusy.until) return { ...this.remoteBusy.result }
      const socketBefore = this.socket; this.remoteUpdatesInFlight += 1
      let result: Record<string, unknown>
      try { result = await this.remoteUpdate(force) } finally { this.remoteUpdatesInFlight -= 1 }
      this.silentCloses = 0
      const recheckMs = result.waiting_for_goal_round === true ? REMOTE_GOAL_ROUND_RECHECK_MS : REMOTE_BUSY_RECHECK_MS
      this.remoteBusy = result.ok !== true && result.busy === true ? { result, until: Date.now() + recheckMs } : undefined
      if (result.ok === true && this.socket && (this.socket === socketBefore || !this.heardSinceAttach)) {
        const stale = this.socket
        await new Promise<void>(resolve => { stale.once('close', resolve); stale.destroy() })
        await this.ensure()
      }
      return result
    }
    if (this.externalSocket) return { ok: false, error: 'Update the runtime on the remote machine, then reconnect this workspace.' }
    await this.ensure()
    const previous = this.socket
    let result = await this.send<Record<string, unknown>>('runtime.restart_if_idle', { requested_by: 'Xerxes desktop app (runtime update)', ...(force ? { force: true } : {}) })
    let legacyForced = false
    if (force && result.ok !== true && result.busy === true && result.force_supported !== true) {
      result = await this.send<Record<string, unknown>>('shutdown', {}); legacyForced = result.ok === true
    }
    if (result.ok !== true && typeof result.error === 'string' && result.error.startsWith('Unknown method') && allowLegacy) result = await this.legacyIdleShutdown()
    if (result.ok !== true) {
      if (result.busy === true || (typeof result.error === 'string' && !result.error.startsWith('Unknown method'))) return result
      return { ok: false, error: 'This older runtime needs a one-time restart. Click Restart workspace runtime to check running work and reconnect with the bundled version.' }
    }
    for (const deadline = Date.now() + STARTUP_TIMEOUT_MS; this.socket === previous;) {
      if (this.stopped) throw new Error('Runtime update cancelled: workspace closed')
      if (Date.now() >= deadline) throw new Error('The runtime did not shut down. Retry when it has finished stopping.')
      await new Promise<void>(r => setTimeout(r, POLL_MS))
    }
    await this.ensure()
    return legacyForced ? { ok: true, legacy_forced: true } : { ok: true }
  }

  private async legacyIdleShutdown(): Promise<Record<string, unknown>> {
    const status = await this.send<Record<string, unknown>>('runtime.status', {})
    const list = await this.send<Record<string, unknown>>('session.active_list', { history_limit: 0 })
    if (status.ok !== true || list.ok !== true || !Array.isArray(list.sessions)) return { ok: false, error: 'Could not check running work. Runtime was left connected.' }
    if (status.active_subagents !== 0 || status.channels_configured !== false) return { ok: false, busy: true }
    for (const value of list.sessions) {
      if (!isRecord(value)) return { ok: false, error: 'Could not check a session. Runtime was left connected.' }
      if (value.status !== 'idle' || value.active_turn_id) return { ok: false, busy: true }
      if (typeof value.key !== 'string') return { ok: false, error: 'Session identity unavailable. Runtime was left connected.' }
      const [terminals, monitors] = await Promise.all([
        this.send<Record<string, unknown>>('terminal.list', { session_key: value.key }),
        this.send<Record<string, unknown>>('monitor.list', { session_key: value.key }),
      ])
      if (terminals.ok !== true || !Array.isArray(terminals.terminals) || monitors.ok !== true || !Array.isArray(monitors.monitors)) {
        return { ok: false, error: 'Could not check background work. Runtime was left connected.' }
      }
      if (terminals.terminals.some(r => r?.running) || monitors.monitors.some(r => r?.state === 'watching')) return { ok: false, busy: true }
    }
    return this.send<Record<string, unknown>>('shutdown', {})
  }

  dispose(): void {
    this.lifecycle.abort(); this.stopped = true
    if (this.retryTimer) { clearTimeout(this.retryTimer); this.retryTimer = null }
    const sock = this.socket; this.socket = null; sock?.destroy()
    this.pendingChunks = []; this.pendingBytes = 0; this.stderrRing = []
    this.failWaiters(new Error('connection disposed')); this.removeAllListeners()
  }

  private ensure(): Promise<void> {
    if (this.socket) return Promise.resolve()
    if (this.stopped) return Promise.reject(new Error('daemon rpc disposed'))
    if (this.connecting) return this.connecting
    const attempt = this.open().finally(() => { if (this.connecting === attempt) this.connecting = null })
    return (this.connecting = attempt)
  }

  private async open(): Promise<void> {
    if (this.externalSocket) {
      const tunnelSuspect = this.reconnectRemote !== undefined && this.remoteUpdatesInFlight === 0 && this.silentCloses >= SILENT_CLOSE_LIMIT
      if (tunnelSuspect || !(await this.tryAttach(this.externalSocket))) {
        if (!this.reconnectRemote) throw new Error('SSH transport unavailable. Reconnect from Workspace.')
        const replacement = await this.reconnectRemote(this.lifecycle.signal)
        this.lifecycle.signal.throwIfAborted(); this.externalSocket = replacement; this.silentCloses = 0
        if (!(await this.tryAttach(replacement))) throw new Error('SSH reconnected but the remote runtime is unavailable. Retry the connection.')
      }
      this.lifecycle.signal.throwIfAborted(); this.announce(true); return
    }
    const legacy = legacyProjectDaemonPaths(this.projectDir, this.env).socketPath
    const legacyPresent = this.personalDesktop !== 'settings' && !this.env.XERXES_DAEMON_SOCKET && (process.platform === 'win32' || await access(legacy).then(() => true, () => false))
    if (legacyPresent && await this.tryAttach(legacy)) {
      let released = false
      try { released = await releaseIdleProjectDaemon((m, p) => this.send(m, p ?? {}), this.isProcessAlive) } catch (e) { this.detachSilently(); throw e }
      if (!released) { if (this.stopped) { this.detachSilently(); throw new Error('daemon rpc disposed') }; this.announce(true); return }
      this.detachSilently()
    }
    const { socketPath, pidPath } = daemonAddress(this.projectDir, this.env)
    if (await this.tryAttach(socketPath)) { if (this.stopped) { this.detachSilently(); throw new Error('daemon rpc disposed') }; this.personalSocket = this.socket; this.announce(true); return }
    try {
      const child = this.launchedProcess
      if (!child || child.exitCode !== null || child.signalCode !== null) {
        const launched = this.launch(this.projectDir, socketPath, pidPath, this.env, line => { this.stderrRing.push(line.slice(0, 512)); if (this.stderrRing.length > 200) this.stderrRing.shift() })
        this.launchedProcess = launched
        launched.once('error', err => { this.stderrRing.push(err.message); if (this.launchedProcess === launched) this.launchedProcess = null })
      }
    } catch (error) { throw new Error(`could not launch daemon: ${errorMessage(error)}`) }
    for (const deadline = Date.now() + this.startupTimeoutMs; Date.now() < deadline;) {
      if (this.stopped) throw new Error('daemon rpc disposed')
      if (await this.tryAttach(socketPath)) { this.retries = 0; this.personalSocket = this.socket; this.announce(true); return }
      await new Promise<void>(r => setTimeout(r, POLL_MS))
    }
    throw new Error(`daemon not ready within ${this.startupTimeoutMs}ms${this.launchedProcess?.pid ? ` (process ${this.launchedProcess.pid} is still starting)` : ''}:\n${this.stderrRing.slice(-8).join('\n')}`)
  }

  private detachSilently(): void { const s = this.socket; if (!s) return; this.silentSockets.add(s); this.socket = null; s.destroy() }

  private tryAttach(socketPath: string): Promise<boolean> {
    if (this.stopped) return Promise.resolve(false)
    return new Promise<boolean>(resolveAttach => {
      const sock = new Socket()
      let done = false
      const onAbort = (): void => settle(false)
      const settle = (outcome: boolean): void => {
        if (done) return
        done = true; clearTimeout(guard); this.lifecycle.signal.removeEventListener('abort', onAbort)
        const accepted = outcome && !this.stopped
        if (accepted) this.attach(sock); else sock.destroy()
        resolveAttach(accepted)
      }
      const guard = setTimeout(() => settle(false), CONNECT_TIMEOUT_MS)
      this.lifecycle.signal.addEventListener('abort', onAbort, { once: true })
      sock.on('error', () => settle(false)); sock.once('connect', () => settle(true))
      try { sock.connect({ path: socketPath }) } catch { settle(false) }
    })
  }

  private attach(sock: Socket): void {
    this.socket = sock; this.connectionLeaseAttached = false; this.pendingChunks = []; this.pendingBytes = 0; this.heardSinceAttach = false
    sock.setMaxListeners(32); sock.setEncoding('utf8')
    sock.on('data', (chunk: string) => this.onData(chunk))
    sock.on('error', err => this.emit('protocol_error', { message: errorMessage(err) }))
    sock.on('close', () => {
      if (this.socket !== sock) return
      this.socket = null; this.failWaiters(new Error('connection closed'))
      if (this.stopped || this.silentSockets.has(sock)) return
      if (this.externalSocket && this.remoteUpdatesInFlight === 0 && !this.heardSinceAttach) this.silentCloses += 1
      this.announce(false); this.scheduleRetry()
    })
  }

  private scheduleRetry(): void {
    // Settings has no live session to restore. Reconnect only on the next owner request.
    if (this.stopped || this.retryTimer || this.connecting || this.personalDesktop === 'settings') return
    const wait = Math.min(RETRY_BASE_MS * 2 ** Math.min(this.retries++, 16), RETRY_MAX_MS)
    this.retryTimer = setTimeout(() => { this.retryTimer = null; this.ensure().catch(() => this.scheduleRetry()) }, wait); this.retryTimer.unref?.()
  }

  private announce(online: boolean): void {
    if (online && !this.externalSocket) this.retries = 0
    this.emit('connection', online)
    if (this.previouslyConnected) this.emit('event', 'desktop_connection', { online })
    if (online) this.previouslyConnected = true
  }

  private exceedsFrameLimit(t: string): boolean { return t.length > MAX_FRAME_BYTES || (t.length * 3 > MAX_FRAME_BYTES && Buffer.byteLength(t, 'utf8') > MAX_FRAME_BYTES) }

  private onData(chunk: string): void {
    if (!this.heardSinceAttach) { this.heardSinceAttach = true; this.retries = 0; this.silentCloses = 0 }
    if (!chunk) return
    let nl = chunk.indexOf('\n')
    if (nl === -1) {
      this.pendingChunks.push(chunk); this.pendingBytes += Buffer.byteLength(chunk, 'utf8')
      if (this.pendingBytes > MAX_FRAME_BYTES) this.breakOversized()
      return
    }
    const first = this.pendingChunks.length === 0 ? chunk.slice(0, nl) : `${this.pendingChunks.join('')}${chunk.slice(0, nl)}`
    this.pendingChunks = []; this.pendingBytes = 0
    if (this.exceedsFrameLimit(first)) { this.breakOversized(); return }
    if (first.trim()) this.onFrame(first)
    if (this.stopped) return
    let start = nl + 1
    for (nl = chunk.indexOf('\n', start); nl !== -1; nl = chunk.indexOf('\n', start)) {
      const line = chunk.slice(start, nl); start = nl + 1
      if (this.exceedsFrameLimit(line)) { this.breakOversized(); return }
      if (line.trim()) this.onFrame(line)
      if (this.stopped) return
    }
    if (start < chunk.length) {
      const rem = chunk.slice(start), detached = chunk.length > 65_536 && rem.length < 4_096 ? Buffer.from(rem, 'utf8').toString('utf8') : rem
      const bytes = Buffer.byteLength(detached, 'utf8')
      if (bytes > MAX_FRAME_BYTES) { this.breakOversized(); return }
      this.pendingChunks = [detached]; this.pendingBytes = bytes
    }
  }

  private breakOversized(): void {
    this.pendingChunks = []; this.pendingBytes = 0
    this.emit('protocol_error', { message: `gateway frame exceeds maximum size of ${MAX_FRAME_BYTES} bytes` })
    this.failWaiters(new Error('frame exceeded maximum size')); this.socket?.destroy()
  }

  private onFrame(line: string): void {
    let parsed: unknown
    try { parsed = JSON.parse(line) } catch { this.emit('protocol_error', { message: 'unparseable daemon frame' }); return }
    if (!isRecord(parsed)) { this.emit('protocol_error', { message: 'non-object frame' }); return }
    if (parsed.id !== undefined && parsed.id !== null) {
      const id = Number(parsed.id), waiter = this.waiters.get(id)
      if (!waiter) return
      this.waiters.delete(id); clearTimeout(waiter.timer)
      if (waiter.method === 'initialize') this.initializeWaiters = Math.max(0, this.initializeWaiters - 1)
      if (isRecord(parsed.error)) {
        const code = typeof parsed.error.code === 'number' ? ` ${parsed.error.code}` : ''
        waiter.reject(new Error(`rpc${code}: ${typeof parsed.error.message === 'string' && parsed.error.message ? parsed.error.message : 'unknown error'}`))
      } else waiter.resolve(isRecord(parsed.result) ? parsed.result : {})
      return
    }
    if (parsed.method === 'provider.remote.request') { this.handleRemoteProviderFrame(parsed.params); return }
    if (parsed.method === 'event' && isRecord(parsed.params)) {
      const type = typeof parsed.params.type === 'string' ? parsed.params.type : ''
      if (!type) { this.emit('protocol_error', { message: 'event frame without type' }); return }
      const payload = isRecord(parsed.params.payload) ? parsed.params.payload : {}
      if (type === 'notification' && payload.category === 'history' && this.initializeWaiters > 0) return
      this.lastActivityAt = Date.now(); this.emit('event', type, payload); return
    }
    this.emit('protocol_error', { message: 'unrecognized daemon frame' })
  }

  private handleRemoteProviderFrame(rawParams: unknown): void {
    const sock = this.socket
    if (!sock || !isRecord(rawParams) || typeof rawParams.binding !== 'string' || !/^[a-f0-9]{32}$/.test(rawParams.binding)
      || typeof rawParams.request_id !== 'string' || !/^[a-f0-9]{32}$/.test(rawParams.request_id)) return
    const binding = rawParams.binding, requestId = rawParams.request_id
    const answer = (reply: unknown) => { if (this.socket === sock && !sock.destroyed) void this.send('provider.remote.reply', { binding, request_id: requestId, reply }).catch(() => {}) }
    if (!this.providerRelay || this.privateRelayCalls >= 16) { answer({ error: 'grant_unavailable' }); return }
    const req = rawParams.frame
    if (!isRecord(req) || (req.op !== 'next' && req.op !== 'cancel') || typeof req.id !== 'string' || !/^[a-zA-Z0-9_-]{1,64}$/.test(req.id)) { answer({ error: 'invalid_request' }); return }
    const controller = new AbortController(), cancel = () => controller.abort()
    sock.once('close', cancel); this.privateRelayCalls++
    const deadline = setTimeout(cancel, 60_000); deadline.unref?.()
    const aborted = new Promise<unknown>(r => controller.signal.addEventListener('abort', () => r({ error: 'cancelled' }), { once: true }))
    void Promise.race([Promise.resolve().then(() => this.providerRelay!(binding, req, controller.signal)), aborted])
      .then(answer, () => answer({ error: 'provider_failed' }))
      .finally(() => { clearTimeout(deadline); sock.removeListener('close', cancel); this.privateRelayCalls-- })
  }

  private send<T>(method: string, params: Record<string, unknown>): Promise<T> {
    const sock = this.socket
    if (!sock) return Promise.reject(new Error('daemon not connected'))
    const id = this.seq++, frame = `${JSON.stringify({ jsonrpc: '2.0', id, method, params })}\n`
    return new Promise<T>((resolveCall, rejectCall) => {
      const expire = () => {
        const remaining = this.deadlineMs - (Date.now() - Math.max(waiter.startedAt, this.lastActivityAt))
        if (remaining > 0) { waiter.timer = setTimeout(expire, remaining); return }
        if (this.waiters.delete(id) && waiter.method === 'initialize') this.initializeWaiters = Math.max(0, this.initializeWaiters - 1)
        rejectCall(new Error(`rpc timeout: ${method} (${this.deadlineMs}ms)`))
      }
      const waiter: Waiter = { method, startedAt: Date.now(), resolve: resolveCall as (v: Record<string, unknown>) => void, reject: rejectCall, timer: setTimeout(expire, this.deadlineMs) }
      this.waiters.set(id, waiter); if (method === 'initialize') this.initializeWaiters += 1
      this.write(sock, frame).catch(error => {
        clearTimeout(waiter.timer)
        if (this.waiters.delete(id)) {
          if (method === 'initialize') this.initializeWaiters = Math.max(0, this.initializeWaiters - 1)
          rejectCall(error instanceof Error ? error : new Error(String(error)))
        }
      })
    })
  }

  private write(sock: Socket, frame: string): Promise<void> {
    const next = this.writeTail.then(() => new Promise<void>((done, fail) => {
      if (this.socket !== sock) { fail(new Error('daemon not connected')); return }
      sock.write(frame, err => (err ? fail(err) : done()))
    }))
    this.writeTail = next.catch(() => {})
    return next
  }

  private failWaiters(error: Error): void {
    this.initializeWaiters = 0
    for (const [, w] of this.waiters) { clearTimeout(w.timer); w.reject(error) }
    this.waiters.clear()
  }
}
