// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * DaemonRpc — one NDJSON JSON-RPC 2.0 connection to the shared daemon
 * (ui/PROTOCOL.md is the frozen contract).
 *
 * Deliberately small: `call` auto-connects (reusing a listening daemon or
 * launching one), requests are id-correlated with deadlines, no-id frames
 * named `event` fan out to subscribers, and the connection retries in the
 * background with capped backoff so a daemon restart heals itself instead of
 * stranding the UI offline.
 */

import { releaseIdleProjectDaemon } from '../../ui/lib/daemonMigration.js'
import { existsSync } from 'node:fs'
import { EventEmitter } from 'node:events'
import type { ChildProcess } from 'node:child_process'
import { Socket } from 'node:net'

import {
  canonicalProjectDir,
  daemonAddress,
  legacyProjectDaemonPaths,
  launchDaemon,
  type Env,
} from './spawn.js'

/** Matches the daemon's newline-delimited frame cap. */
export const MAX_FRAME_BYTES = 16 * 1024 * 1024

const CONNECT_TIMEOUT_MS = 2_000
const STARTUP_TIMEOUT_MS = 15_000
const DEFAULT_DEADLINE_MS = 120_000
const POLL_MS = 25
const RETRY_BASE_MS = 250
const RETRY_MAX_MS = 5_000
// An SSH tunnel accepts a connection before it opens the channel to the
// remote socket, so a dead remote daemon looks like a connect followed by a
// close with nothing received. After this many of those in a row the tunnel
// proves nothing: rebuild it (probe, then bootstrap) instead of re-attaching.
const SILENT_CLOSE_LIMIT = 2
// Each remote update check is a whole SSH bootstrap (git ls-remote, maybe a
// build) and the renderer heartbeat asks every few seconds while work runs.
const REMOTE_BUSY_RECHECK_MS = 120_000
// A host waiting only for a goal round holds that goal's next round until
// asked again, and drops the hold after two minutes of silence
// (GOAL_DRAIN_LAPSE_MS in daemon/server.ts). Asking again well inside that
// keeps the hold alive across ssh and bootstrap latency, so the update lands
// when the round ends instead of the goal resuming and holding off forever.
const REMOTE_GOAL_ROUND_RECHECK_MS = 20_000

interface Waiter {
  method: string
  startedAt: number
  resolve: (value: Record<string, unknown>) => void
  reject: (error: Error) => void
  timer: NodeJS.Timeout
}

export interface DaemonRpcOptions {
  projectDir?: string
  env?: Env
  deadlineMs?: number
  socketPath?: string
  /** Injectable startup boundary for deterministic desktop transport tests. */
  launch?: typeof launchDaemon
  /** Injectable process-liveness port for deterministic legacy-daemon migration tests. */
  isProcessAlive?: (pid: number) => boolean
  startupTimeoutMs?: number
  /** `force` is the person's confirmed "restart now": running work on the host stops. */
  remoteUpdate?: (force: boolean) => Promise<Record<string, unknown>>
  reconnectRemote?: (signal: AbortSignal) => Promise<string>
  expectedRemoteBuildId?: () => string | undefined
  /** Main-process-only authority. Private provider frames never reach the renderer. */
  providerRelay?: (binding: string, frame: Readonly<Record<string, unknown>>, signal: AbortSignal) => Promise<unknown>
}

export class DaemonRpc extends EventEmitter {
  readonly projectDir: string
  private externalSocket: string | undefined
  private readonly reconnectRemote: DaemonRpcOptions['reconnectRemote']
  private readonly lifecycle = new AbortController()
  private readonly env: Env
  private readonly deadlineMs: number
  private socket: Socket | null = null
  private pendingChunks: string[] = []
  private pendingBytes = 0
  private seq = 1
  private readonly waiters = new Map<number, Waiter>()
  private initializeWaiters = 0
  private lastActivityAt = 0
  private connecting: Promise<void> | null = null
  private retryTimer: NodeJS.Timeout | null = null
  private retries = 0
  private attachedAt = 0
  private heardSinceAttach = false
  private silentCloses = 0
  private remoteUpdatesInFlight = 0
  private previouslyConnected = false
  private connectionLeaseToken: string | undefined
  private connectionLeaseAttached = false
  private stopped = false
  private stderrRing: string[] = []
  private writeTail: Promise<void> = Promise.resolve()
  private launchedProcess: ChildProcess | null = null
  private readonly launch: typeof launchDaemon
  private readonly isProcessAlive: ((pid: number) => boolean) | undefined
  private readonly startupTimeoutMs: number
  private readonly remoteUpdate: DaemonRpcOptions['remoteUpdate']
  private readonly expectedRemoteBuildId: DaemonRpcOptions['expectedRemoteBuildId']
  private readonly providerRelay: DaemonRpcOptions['providerRelay']
  private privateRelayCalls = 0
  private remoteBusy: { result: Record<string, unknown>; until: number } | undefined
  private readonly silentSockets = new WeakSet<Socket>()

  constructor(options: DaemonRpcOptions = {}) {
    super()
    this.externalSocket = options.socketPath
    this.reconnectRemote = options.reconnectRemote
    this.remoteUpdate = options.remoteUpdate
    this.expectedRemoteBuildId = options.expectedRemoteBuildId
    this.providerRelay = options.providerRelay
    this.projectDir = options.socketPath ? options.projectDir ?? "/" : canonicalProjectDir(options.projectDir)
    this.env = options.env ?? process.env
    this.deadlineMs = options.deadlineMs ?? DEFAULT_DEADLINE_MS
    this.launch = options.launch ?? launchDaemon
    this.isProcessAlive = options.isProcessAlive
    this.startupTimeoutMs = Math.max(1, options.startupTimeoutMs ?? STARTUP_TIMEOUT_MS)
  }

  get online(): boolean {
    return this.socket !== null
  }

  onEvent(handler: (type: string, payload: Record<string, unknown>) => void): void {
    this.on('event', handler)
  }

  offEvent(handler: (type: string, payload: Record<string, unknown>) => void): void {
    this.off('event', handler)
  }

  onConnection(handler: (online: boolean) => void): void {
    this.on('connection', handler)
  }

  /**
   * JSON-RPC call; resolves with the result object (RPC-level `{ok:false}`
   * payloads are results the caller reads, only transport faults reject).
   */
  async call<T = Record<string, unknown>>(
    method: string,
    params: Record<string, unknown> = {},
  ): Promise<T> {
    await this.ensure()
    if (method === 'initialize' && this.connectionLeaseToken && !this.connectionLeaseAttached) {
      try {
        const lease = await this.send<Record<string, unknown>>('connection.lease', { token: this.connectionLeaseToken, project_dir: this.projectDir })
        if (lease.ok === true) this.connectionLeaseAttached = true
        else this.connectionLeaseToken = undefined
      } catch (error) {
        // Only a daemon ANSWER says the token is unusable: send() formats
        // JSON-RPC failures as `rpc -<code>: <message>` ("already attached to
        // another transport" is the normal case after a remote tunnel drop,
        // because the remote daemon has not observed the dead socket's EOF) —
        // and wedging on it replays the same failing reclaim on every future
        // initialize while the heartbeat refuses to retry (rpc errors
        // classify as configuration, not transport). Drop the token on an
        // answer and fall through to the plain initialize. A transport fault
        // ("connection closed", "rpc timeout: ...") says nothing about the
        // token: keep it so the server-side grace can still re-bind the next
        // connection, and let the fault surface from the send below.
        if (error instanceof Error && /^rpc( -\d+|:)/.test(error.message)) {
          this.connectionLeaseToken = undefined
        } else {
          throw error
        }
      }
    }
    // A shared daemon's launch directory is not this window's workspace.
    // Bind every opening handshake to the host-owned window target, including
    // resumes and reconnects, rather than trusting a renderer-supplied path.
    const result = await this.send<T>(method, method === 'initialize' || method === 'session.open'
      ? { ...params, project_dir: this.projectDir, ...(method === 'initialize' ? { session_owned_turns: true } : {}) }
      : params)
    if (method === 'initialize' && result && typeof result === 'object'
      && 'connection_lease_supported' in result && result.connection_lease_supported === true && !this.connectionLeaseAttached) {
      // Best effort: the handshake above already succeeded, so a failure to
      // establish lease ownership (losing the 30s reconnect grace) must not
      // discard it.
      try {
        const lease = await this.send<Record<string, unknown>>('connection.lease', {})
        if (lease.ok === true && typeof lease.token === 'string') {
          this.connectionLeaseToken = lease.token
          this.connectionLeaseAttached = true
        }
      } catch {
        // Keep the successful initialize result; the next clean initialize
        // can try the lease again.
      }
    }
    if (method === 'initialize' && this.externalSocket && this.expectedRemoteBuildId?.()) {
      return { ...result, desktop_expected_daemon_build_id: this.expectedRemoteBuildId() }
    }
    return result
  }

  /** Replace only an idle local runtime, then wait for a fresh connection. */
  async restartRuntime(allowLegacy = false, force = false): Promise<Record<string, unknown>> {
    if (this.externalSocket && this.remoteUpdate) {
      // A busy host is re-checked every couple of minutes, not on every
      // heartbeat; the person's "restart now" always goes through.
      if (!force && this.remoteBusy && Date.now() < this.remoteBusy.until) return { ...this.remoteBusy.result }
      const socketBefore = this.socket
      this.remoteUpdatesInFlight += 1
      let result: Record<string, unknown>
      try {
        result = await this.remoteUpdate(force)
      } finally {
        this.remoteUpdatesInFlight -= 1
      }
      // The bootstrap just reached the host's daemon: closes seen before it say nothing now.
      this.silentCloses = 0
      const recheckMs = result.waiting_for_goal_round === true ? REMOTE_GOAL_ROUND_RECHECK_MS : REMOTE_BUSY_RECHECK_MS
      this.remoteBusy = result.ok !== true && result.busy === true ? { result, until: Date.now() + recheckMs } : undefined
      // During an update SSH may keep a pre-restart socket or accept a transient
      // socket that never reaches the new daemon before FIN arrives. Discard it
      // and re-attach to the newly restarted remote runtime.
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
      // A runtime older than "restart now": its shutdown stops the running
      // work. The person confirmed that in the app before this was sent.
      result = await this.send<Record<string, unknown>>('shutdown', {})
      legacyForced = result.ok === true
    }
    if (result.ok !== true && typeof result.error === 'string' && result.error.startsWith('Unknown method') && allowLegacy) {
      // Only an explicit click may migrate a runtime without atomic idle restart.
      // Read every session, including work owned by other connected clients.
      const status = await this.send<Record<string, unknown>>('runtime.status', {})
      const list = await this.send<Record<string, unknown>>('session.active_list', { history_limit: 0 })
      if (status.ok !== true || list.ok !== true || !Array.isArray(list.sessions)) return { ok: false, error: 'Could not check running work. Runtime was left connected.' }
      if (status.active_subagents !== 0 || status.channels_configured !== false) return { ok: false, busy: true }
      for (const value of list.sessions) {
        if (!value || typeof value !== 'object') return { ok: false, error: 'Could not check a session. Runtime was left connected.' }
        const session = value as Record<string, unknown>
        if (session.status !== 'idle' || session.active_turn_id) return { ok: false, busy: true }
        if (typeof session.key !== 'string') return { ok: false, error: 'Session identity unavailable. Runtime was left connected.' }
        const terminals = await this.send<Record<string, unknown>>('terminal.list', { session_key: session.key })
        const monitors = await this.send<Record<string, unknown>>('monitor.list', { session_key: session.key })
        if (terminals.ok !== true || !Array.isArray(terminals.terminals) || monitors.ok !== true || !Array.isArray(monitors.monitors)) return { ok: false, error: 'Could not check background work. Runtime was left connected.' }
        if (terminals.terminals.some(row => row?.running) || monitors.monitors.some(row => row?.state === 'watching')) return { ok: false, busy: true }
      }
      result = await this.send<Record<string, unknown>>('shutdown', {})
    }
    if (result.ok !== true) {
      if (result.busy === true) return result
      if (typeof result.error === 'string' && !result.error.startsWith('Unknown method')) return result
      return { ok: false, error: 'This older runtime needs a one-time restart. Click Restart workspace runtime to check running work and reconnect with the bundled version.' }
    }
    const deadline = Date.now() + STARTUP_TIMEOUT_MS
    while (this.socket === previous) {
      if (this.stopped) throw new Error('Runtime update cancelled: workspace closed')
      if (Date.now() >= deadline) throw new Error('The runtime did not shut down. Retry when it has finished stopping.')
      await new Promise<void>(resolve => setTimeout(resolve, POLL_MS))
    }
    await this.ensure()
    return legacyForced ? { ok: true, legacy_forced: true } : { ok: true }
  }

  /** Stop reconnecting and drop the socket; a launched daemon keeps running. */
  dispose(): void {
    this.lifecycle.abort()
    this.stopped = true
    if (this.retryTimer) {
      clearTimeout(this.retryTimer)
      this.retryTimer = null
    }
    const socket = this.socket
    this.socket = null
    socket?.destroy()
    this.pendingChunks = []
    this.pendingBytes = 0
    this.stderrRing = []
    this.failWaiters(new Error('connection disposed'))
    this.removeAllListeners()
  }

  // ── Connection ───────────────────────────────────────────────────────

  private ensure(): Promise<void> {
    if (this.socket) return Promise.resolve()
    if (this.stopped) return Promise.reject(new Error('daemon rpc disposed'))
    if (this.connecting) return this.connecting
    const attempt = this.open().then(
      () => {
        if (this.connecting === attempt) this.connecting = null
      },
      error => {
        if (this.connecting === attempt) this.connecting = null
        throw error
      },
    )
    this.connecting = attempt
    return attempt
  }

  private async open(): Promise<void> {
    if (this.externalSocket) {
      const tunnelSuspect = this.reconnectRemote !== undefined && this.remoteUpdatesInFlight === 0 && this.silentCloses >= SILENT_CLOSE_LIMIT
      if (tunnelSuspect || !await this.tryAttach(this.externalSocket)) {
        if (!this.reconnectRemote) throw new Error('SSH transport unavailable. Reconnect from Workspace.')
        const replacement = await this.reconnectRemote(this.lifecycle.signal)
        this.lifecycle.signal.throwIfAborted()
        this.externalSocket = replacement
        this.silentCloses = 0
        if (!await this.tryAttach(replacement)) throw new Error('SSH reconnected but the remote runtime is unavailable. Retry the connection.')
      }
      this.lifecycle.signal.throwIfAborted()
      this.announce(true); return
    }
    // Keep existing project work attached until its old runtime exits.
    const legacy = legacyProjectDaemonPaths(this.projectDir, this.env).socketPath
    if (!this.env.XERXES_DAEMON_SOCKET && (process.platform === 'win32' || existsSync(legacy)) && await this.tryAttach(legacy)) {
      let released = false
      try {
        released = await releaseIdleProjectDaemon((method, params) => this.send(method, params ?? {}), this.isProcessAlive)
      } catch (error) {
        this.detachSilently()
        throw error
      }
      if (!released) {
        if (this.stopped) { this.detachSilently(); throw new Error('daemon rpc disposed') }
        this.announce(true)
        return
      }
      this.detachSilently()
    }
    const { socketPath, pidPath } = daemonAddress(this.projectDir, this.env)
    if (await this.tryAttach(socketPath)) {
      if (this.stopped) { this.detachSilently(); throw new Error('daemon rpc disposed') }
      this.announce(true)
      return
    }
    try {
      // A slow startup must not create a new process on every retry. Continue
      // probing the existing child until it exits or its socket becomes ready.
      const child = this.launchedProcess
      if (!child || child.exitCode !== null || child.signalCode !== null) {
        const launched = this.launch(this.projectDir, socketPath, pidPath, this.env, line => {
          this.stderrRing.push(line.slice(0, 512))
          if (this.stderrRing.length > 200) this.stderrRing.shift()
        })
        this.launchedProcess = launched
        launched.once('error', error => {
          this.stderrRing.push(error.message)
          if (this.launchedProcess === launched) this.launchedProcess = null
        })
      }
    } catch (error) {
      throw new Error(
        `could not launch daemon: ${error instanceof Error ? error.message : String(error)}`,
      )
    }
    const deadline = Date.now() + this.startupTimeoutMs
    while (Date.now() < deadline) {
      if (this.stopped) throw new Error('daemon rpc disposed')
      if (await this.tryAttach(socketPath)) {
        this.retries = 0
        this.announce(true)
        return
      }
      await new Promise<void>(r => setTimeout(r, POLL_MS))
    }
    throw new Error(
      `daemon not ready within ${this.startupTimeoutMs}ms${this.launchedProcess?.pid ? ` (process ${this.launchedProcess.pid} is still starting)` : ''}:\n${this.stderrRing.slice(-8).join('\n')}`,
    )
  }

  private detachSilently(): void {
    const sock = this.socket
    if (!sock) return
    this.silentSockets.add(sock)
    this.socket = null
    sock.destroy()
  }

  private tryAttach(socketPath: string): Promise<boolean> {
    if (this.stopped) return Promise.resolve(false)
    return new Promise<boolean>(resolveAttach => {
      const sock = new Socket()
      let done = false
      const onAbort = (): void => settle(false)
      const settle = (outcome: boolean): void => {
        if (done) return
        done = true
        clearTimeout(guard)
        this.lifecycle.signal.removeEventListener('abort', onAbort)
        const accepted = outcome && !this.stopped
        if (accepted) this.attach(sock)
        else sock.destroy()
        // Resolve on EVERY path; an unresolved promise once parked startup
        // forever when a socket file existed but never answered.
        resolveAttach(accepted)
      }
      const guard = setTimeout(() => settle(false), CONNECT_TIMEOUT_MS)
      this.lifecycle.signal.addEventListener('abort', onAbort, { once: true })
      sock.on('error', () => settle(false))
      sock.once('connect', () => settle(true))
      try { sock.connect({ path: socketPath }) } catch { settle(false) }
    })
  }

  private attach(sock: Socket): void {
    this.socket = sock
    this.connectionLeaseAttached = false
    this.pendingChunks = []
    this.pendingBytes = 0
    this.attachedAt = Date.now()
    this.heardSinceAttach = false
    // Up to 16 concurrent provider.remote.request streams register once('close') alongside attach().
    sock.setMaxListeners(32)
    sock.setEncoding('utf8')
    sock.on('data', (chunk: string) => this.onData(chunk))
    sock.on('error', error => this.emit('protocol_error', { message: String((error as Error).message ?? error) }))
    sock.on('close', () => {
      if (this.socket !== sock) return
      this.socket = null
      this.failWaiters(new Error('connection closed'))
      if (this.stopped || this.silentSockets.has(sock)) return
      // A remote update restarts the host's daemon, so the tunnel goes silent
      // on purpose; rebuilding it then would race the update's own bootstrap
      // and, by replacing the connection, cancel that update mid-flight.
      // Any closed external socket that never delivered a single byte indicates
      // a dead/broken tunnel even when TCP close took longer than 5 seconds.
      if (this.externalSocket && this.remoteUpdatesInFlight === 0 && !this.heardSinceAttach) this.silentCloses += 1
      this.announce(false)
      this.scheduleRetry()
    })
  }

  private scheduleRetry(): void {
    if (this.stopped || this.retryTimer || this.connecting) return
    const wait = Math.min(RETRY_BASE_MS * 2 ** Math.min(this.retries, 16), RETRY_MAX_MS)
    this.retries += 1
    this.retryTimer = setTimeout(() => {
      this.retryTimer = null
      this.ensure().catch(() => this.scheduleRetry())
    }, wait)
    this.retryTimer.unref?.()
  }

  private announce(online: boolean): void {
    // A remote connect proves only that the local tunnel listens, so its
    // backoff resets once the daemon behind it sends something (onData).
    if (online && !this.externalSocket) this.retries = 0
    this.emit('connection', online)
    if (this.previouslyConnected) this.emit('event', 'desktop_connection', { online })
    if (online) this.previouslyConnected = true
  }

  // ── Framing ──────────────────────────────────────────────────────────

  private exceedsFrameLimit(text: string): boolean {
    if (text.length > MAX_FRAME_BYTES) return true
    if (text.length * 3 <= MAX_FRAME_BYTES) return false
    return Buffer.byteLength(text, 'utf8') > MAX_FRAME_BYTES
  }

  private onData(chunk: string): void {
    if (!this.heardSinceAttach) {
      this.heardSinceAttach = true
      this.retries = 0
      this.silentCloses = 0
    }
    if (!chunk) return
    let nl = chunk.indexOf('\n')
    if (nl === -1) {
      // No frame terminator in this chunk: accumulate in O(1) without O(N^2) string copying.
      this.pendingChunks.push(chunk)
      this.pendingBytes += Buffer.byteLength(chunk, 'utf8')
      if (this.pendingBytes > MAX_FRAME_BYTES) {
        this.breakOversized()
      }
      return
    }
    let start = 0
    // Complete the first line by joining any prior pending chunks once.
    const firstSegment = chunk.slice(0, nl)
    const firstLine = this.pendingChunks.length === 0
      ? firstSegment
      : `${this.pendingChunks.join('')}${firstSegment}`
    this.pendingChunks = []
    this.pendingBytes = 0
    if (this.exceedsFrameLimit(firstLine)) {
      this.breakOversized()
      return
    }
    if (firstLine.trim()) this.onFrame(firstLine)
    if (this.stopped) return
    start = nl + 1
    nl = chunk.indexOf('\n', start)
    while (nl !== -1) {
      const line = chunk.slice(start, nl)
      start = nl + 1
      if (this.exceedsFrameLimit(line)) {
        this.breakOversized()
        return
      }
      if (line.trim()) this.onFrame(line)
      if (this.stopped) return
      nl = chunk.indexOf('\n', start)
    }
    if (start < chunk.length) {
      const remainder = chunk.slice(start)
      // Detach small trailing fragments from large multi-KB/MB chunks so V8 does not pin the parent buffer.
      const detached = chunk.length > 65_536 && remainder.length < 4_096
        ? Buffer.from(remainder, 'utf8').toString('utf8')
        : remainder
      const detachedBytes = Buffer.byteLength(detached, 'utf8')
      if (detachedBytes > MAX_FRAME_BYTES) {
        this.breakOversized()
        return
      }
      this.pendingChunks = [detached]
      this.pendingBytes = detachedBytes
    }
  }

  private breakOversized(): void {
    this.pendingChunks = []
    this.pendingBytes = 0
    this.emit('protocol_error', {
      message: `gateway frame exceeds maximum size of ${MAX_FRAME_BYTES} bytes`,
    })
    this.failWaiters(new Error('frame exceeded maximum size'))
    this.socket?.destroy()
  }

  private onFrame(line: string): void {
    let parsed: unknown
    try {
      parsed = JSON.parse(line)
    } catch {
      this.emit('protocol_error', { message: 'unparseable daemon frame' })
      return
    }
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      this.emit('protocol_error', { message: 'non-object frame' })
      return
    }
    const frame = parsed as {
      id?: unknown
      method?: unknown
      result?: unknown
      error?: unknown
      params?: unknown
    }
    if (frame.id !== undefined && frame.id !== null) {
      const waiter = this.waiters.get(Number(frame.id))
      if (!waiter) return
      this.waiters.delete(Number(frame.id))
      if (waiter.method === 'initialize') this.initializeWaiters = Math.max(0, this.initializeWaiters - 1)
      clearTimeout(waiter.timer)
      if (frame.error && typeof frame.error === 'object') {
        const err = frame.error as Record<string, unknown>
        const code = typeof err.code === 'number' ? ` ${err.code}` : ''
        const message = typeof err.message === 'string' && err.message ? err.message : 'unknown error'
        waiter.reject(new Error(`rpc${code}: ${message}`))
      } else {
        waiter.resolve(
          (frame.result && typeof frame.result === 'object' && !Array.isArray(frame.result)
            ? frame.result
            : {}) as Record<string, unknown>,
        )
      }
      return
    }
    if (frame.method === 'provider.remote.request') {
      const socket = this.socket
      const params = frame.params as Record<string, unknown> | undefined
      if (!socket || !params || typeof params !== 'object' ||
        typeof params.binding !== 'string' || !/^[a-f0-9]{32}$/.test(params.binding) ||
        typeof params.request_id !== 'string' || !/^[a-f0-9]{32}$/.test(params.request_id)) return
      const answer = (reply: unknown) => {
        if (this.socket !== socket || socket.destroyed) return
        void this.send('provider.remote.reply', { binding: params.binding, request_id: params.request_id, reply }).catch(() => {})
      }
      if (!this.providerRelay || this.privateRelayCalls >= 16) { answer({ error: 'grant_unavailable' }); return }
      const request = params.frame as Record<string, unknown> | undefined
      if (!request || typeof request !== 'object' || Array.isArray(request) ||
        (request.op !== 'next' && request.op !== 'cancel') || typeof request.id !== 'string' ||
        !/^[a-zA-Z0-9_-]{1,64}$/.test(request.id)) { answer({ error: 'invalid_request' }); return }
      const controller = new AbortController()
      const cancel = () => controller.abort()
      socket.once('close', cancel)
      this.privateRelayCalls++
      const deadline = setTimeout(cancel, 60_000)
      deadline.unref?.()
      const aborted = new Promise<unknown>(resolve => controller.signal.addEventListener('abort', () => resolve({ error: 'cancelled' }), { once: true }))
      void Promise.race([Promise.resolve().then(() => this.providerRelay!(params.binding as string, request, controller.signal)), aborted])
        .then(answer, () => answer({ error: 'provider_failed' }))
        .finally(() => { clearTimeout(deadline); socket.removeListener('close', cancel); this.privateRelayCalls-- })
      return
    }
    if (frame.method === 'event' && frame.params && typeof frame.params === 'object') {
      const params = frame.params as Record<string, unknown>
      const type = typeof params.type === 'string' ? params.type : ''
      if (!type) {
        this.emit('protocol_error', { message: 'event frame without type' })
        return
      }
      const payload =
        params.payload && typeof params.payload === 'object' && !Array.isArray(params.payload)
          ? (params.payload as Record<string, unknown>)
          : {}
      // initialize returns the authoritative structured transcript. Its legacy
      // history notifications travel over a separate Electron IPC channel and
      // can arrive after that response, duplicating already hydrated messages.
      // Slash-command replay outside initialization remains available.
      if (type === 'notification' && payload.category === 'history' && this.initializeWaiters > 0) return
      // The deadline is for a runtime that went quiet. Record activity in O(1)
      // without recreating timers on every streaming frame; expire() extends the
      // deadline lazily if the runtime was active within deadlineMs.
      this.lastActivityAt = Date.now()
      this.emit('event', type, payload)
      return
    }
    this.emit('protocol_error', { message: 'unrecognized daemon frame' })
  }

  // ── Requests ─────────────────────────────────────────────────────────

  private send<T>(method: string, params: Record<string, unknown>): Promise<T> {
    const sock = this.socket
    if (!sock) return Promise.reject(new Error('daemon not connected'))
    const id = this.seq++
    const frame = `${JSON.stringify({ jsonrpc: '2.0', id, method, params })}\n`
    return new Promise<T>((resolveCall, rejectCall) => {
      const startedAt = Date.now()
      const expire = () => {
        const lastAlive = Math.max(waiter.startedAt, this.lastActivityAt)
        const remaining = this.deadlineMs - (Date.now() - lastAlive)
        if (remaining > 0) {
          waiter.timer = setTimeout(expire, remaining)
          return
        }
        if (this.waiters.delete(id) && waiter.method === 'initialize') {
          this.initializeWaiters = Math.max(0, this.initializeWaiters - 1)
        }
        rejectCall(new Error(`rpc timeout: ${method} (${this.deadlineMs}ms)`))
      }
      const waiter: Waiter = {
        method,
        startedAt,
        resolve: resolveCall as (value: Record<string, unknown>) => void,
        reject: rejectCall,
        timer: setTimeout(expire, this.deadlineMs),
      }
      this.waiters.set(id, waiter)
      if (method === 'initialize') this.initializeWaiters += 1
      this.write(sock, frame).catch(error => {
        clearTimeout(waiter.timer)
        if (this.waiters.delete(id)) {
          if (method === 'initialize') this.initializeWaiters = Math.max(0, this.initializeWaiters - 1)
          rejectCall(error instanceof Error ? error : new Error(String(error)))
        }
      })
    })
  }

  /** Serialized writes so a full kernel buffer becomes backpressure, not memory. */
  private write(sock: Socket, frame: string): Promise<void> {
    const next = this.writeTail.then(
      () =>
        new Promise<void>((done, fail) => {
          if (this.socket !== sock) {
            fail(new Error('daemon not connected'))
            return
          }
          sock.write(frame, error => (error ? fail(error) : done()))
        }),
    )
    this.writeTail = next.catch(() => {})
    return next
  }

  private failWaiters(error: Error): void {
    this.initializeWaiters = 0
    for (const [, waiter] of this.waiters) {
      clearTimeout(waiter.timer)
      waiter.reject(error)
    }
    this.waiters.clear()
  }
}
