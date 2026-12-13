// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { connect, type Socket } from 'node:net'
import { join } from 'node:path'

import {
  InMemoryDaemonRuntime,
  type InMemoryDaemonRuntimeOptions,
  type TurnRunner,
} from '../../src/daemon/runtime.js'
import { DaemonServer, type DaemonServerOptions } from '../../src/daemon/server.js'
import type { DaemonTransportConnection } from '../../src/daemon/transport.js'
import type { JsonRpcPayload } from '../../src/protocol/jsonRpc.js'
import { withTempDir } from './tempWorkspace.js'

export interface DaemonRpcFrame {
  readonly error?: { readonly code: number; readonly data?: unknown; readonly message: string }
  readonly id?: number
  readonly method?: string
  readonly params?: {
    readonly payload?: JsonRpcPayload
    readonly type?: string
  } & JsonRpcPayload
  readonly result?: JsonRpcPayload
}

/** Matcher for a daemon event frame of the given v35 wire type. */
export function eventFrame(type: string): (frame: DaemonRpcFrame) => boolean {
  return frame => frame.method === 'event' && frame.params?.type === type
}

interface FrameWaiter {
  readonly match: (frame: DaemonRpcFrame) => boolean
  readonly resolve: (frame: DaemonRpcFrame) => void
  readonly reject: (error: Error) => void
}

abstract class BaseDaemonClient {
  readonly frames: DaemonRpcFrame[] = []
  private readonly waiters: FrameWaiter[] = []
  private nextId = 1

  protected pushFrame(frame: DaemonRpcFrame): void {
    this.frames.push(frame)
    for (let i = 0; i < this.waiters.length; i += 1) {
      const waiter = this.waiters[i]!
      if (waiter.match(frame)) {
        this.waiters.splice(i, 1)
        waiter.resolve(frame)
        return
      }
    }
  }

  protected allocateId(): number {
    return this.nextId++
  }

  protected abstract transmit(rawLine: string): Promise<void> | void

  /** Wait for a frame (checking already-received frames first). */
  next(match: (frame: DaemonRpcFrame) => boolean, timeoutMs = 4_000, label = ''): Promise<DaemonRpcFrame> {
    const existing = this.frames.find(match)
    if (existing) return Promise.resolve(existing)
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        const idx = this.waiters.findIndex(w => w.resolve === resolve)
        if (idx >= 0) this.waiters.splice(idx, 1)
        const seen = this.frames
          .slice(-12)
          .map(f => (f.method === 'event' ? `event:${String(f.params?.type)}` : `rpc:${String(f.id)}`))
        reject(new Error(`Timed out waiting for daemon frame${label ? ` (${label})` : ''} after ${timeoutMs}ms; recent=${JSON.stringify(seen)}`))
      }, timeoutMs)
      this.waiters.push({
        match,
        resolve: frame => {
          clearTimeout(timer)
          resolve(frame)
        },
        reject: err => {
          clearTimeout(timer)
          reject(err)
        },
      })
    })
  }

  /** Wait for a daemon event frame of `type` and return its payload. */
  async nextEvent(type: string, timeoutMs = 4_000): Promise<JsonRpcPayload> {
    const frame = await this.next(eventFrame(type), timeoutMs, `event:${type}`)
    return (frame.params?.payload ?? {}) as JsonRpcPayload
  }

  /** Return payloads of all received event frames matching `type`. */
  eventsOf(type: string): JsonRpcPayload[] {
    return this.frames
      .filter(eventFrame(type))
      .map(frame => (frame.params?.payload ?? {}) as JsonRpcPayload)
  }

  /** Send a JSON-RPC request and return the raw response frame (including errors). */
  async callRaw(method: string, params: JsonRpcPayload = {}, timeoutMs = 4_000): Promise<DaemonRpcFrame> {
    const id = this.allocateId()
    const replyPromise = this.next(frame => frame.id === id, timeoutMs, `rpc:${method}`)
    await this.transmit(JSON.stringify({ jsonrpc: '2.0', id, method, params }))
    return replyPromise
  }

  /** Send a JSON-RPC request and return `result` (throws on JSON-RPC `error`). */
  async call(method: string, params: JsonRpcPayload = {}, timeoutMs = 4_000): Promise<JsonRpcPayload> {
    const reply = await this.callRaw(method, params, timeoutMs)
    if (reply.error) {
      throw new Error(`RPC ${method} failed (${reply.error.code}): ${reply.error.message}`)
    }
    return reply.result ?? {}
  }

  /** Convenience helper for standard v35 `initialize` handshake. */
  async init(sessionKey = 'test-session', extra: JsonRpcPayload = {}): Promise<JsonRpcPayload> {
    return this.call('initialize', { session_key: sessionKey, ...extra })
  }

  abstract close(): void
}

/**
 * In-memory client driving `DaemonServer.handleLine` directly without binding a Unix
 * domain socket: ~0.1ms/call, sandbox-safe, zero OS socket teardown overhead.
 */
export class InMemoryDaemonClient extends BaseDaemonClient {
  readonly connection: DaemonTransportConnection

  constructor(private readonly server: DaemonServer, sessionKey = 'inmem:1') {
    super()
    this.connection = {
      activeSessionKey: sessionKey,
      send: (frame: object) => {
        this.pushFrame(frame as DaemonRpcFrame)
      },
    }
  }

  protected async transmit(rawLine: string): Promise<void> {
    await (
      this.server as unknown as {
        handleLine(conn: DaemonTransportConnection, line: string): Promise<void>
      }
    ).handleLine(this.connection, rawLine)
  }

  close(): void {
    ;(
      this.server as unknown as {
        disconnect(conn: DaemonTransportConnection): void
      }
    ).disconnect(this.connection)
  }
}

/** Real Unix-socket / named-pipe NDJSON client for transport-level daemon tests. */
export class SocketDaemonClient extends BaseDaemonClient {
  private buffer = ''

  private constructor(readonly socket: Socket) {
    super()
    socket.setEncoding('utf8')
    socket.on('data', (chunk: string) => {
      this.buffer += chunk
      let newline = this.buffer.indexOf('\n')
      while (newline >= 0) {
        const raw = this.buffer.slice(0, newline).trim()
        this.buffer = this.buffer.slice(newline + 1)
        if (raw) this.pushFrame(JSON.parse(raw) as DaemonRpcFrame)
        newline = this.buffer.indexOf('\n')
      }
    })
  }

  static async connect(socketPath: string): Promise<SocketDaemonClient> {
    const socket = await new Promise<Socket>((resolve, reject) => {
      const conn = connect(socketPath)
      conn.once('connect', () => resolve(conn))
      conn.once('error', reject)
    })
    return new SocketDaemonClient(socket)
  }

  protected transmit(rawLine: string): void {
    this.socket.write(`${rawLine}\n`)
  }

  send(frame: object): void {
    this.socket.write(`${JSON.stringify(frame)}\n`)
  }

  close(): void {
    this.socket.destroy()
  }
}

export interface DaemonHarnessOptions {
  readonly prefix?: string
  readonly runner?: TurnRunner
  readonly runtimeOptions?: Omit<InMemoryDaemonRuntimeOptions, 'currentProjectDirectory' | 'sessionDirectory'>
  readonly serverOptions?: Omit<DaemonServerOptions, 'socketPath' | 'runtime' | 'projectDirectory'>
}

export interface InMemoryDaemonContext {
  readonly client: InMemoryDaemonClient
  readonly dir: string
  readonly runtime: InMemoryDaemonRuntime
  readonly server: DaemonServer
  readonly connectClient: (sessionKey?: string) => InMemoryDaemonClient
}

/** Run `body` with an isolated in-memory `DaemonServer` (no OS socket required). */
export async function withInMemoryDaemon<T>(
  body: (ctx: InMemoryDaemonContext) => Promise<T>,
  options: DaemonHarnessOptions = {},
): Promise<T> {
  return withTempDir(async dir => {
    const runtime = new InMemoryDaemonRuntime(options.runner, {
      currentProjectDirectory: dir,
      model: 'test-model',
      sessionDirectory: join(dir, 'sessions'),
      ...options.runtimeOptions,
    })
    const server = new DaemonServer({
      socketPath: join(dir, 'daemon.sock'),
      projectDirectory: dir,
      runtime,
      autoTitle: false,
      autoSnapshotTurns: false,
      ...options.serverOptions,
    })
    const clients: InMemoryDaemonClient[] = []
    const connectClient = (sessionKey = `inmem:${clients.length + 1}`): InMemoryDaemonClient => {
      const c = new InMemoryDaemonClient(server, sessionKey)
      clients.push(c)
      return c
    }
    const client = connectClient()
    try {
      return await body({ client, dir, runtime, server, connectClient })
    } finally {
      for (const c of clients) c.close()
      await server.stop()
    }
  }, options.prefix ?? 'xrx-daemon-')
}

export interface SocketDaemonContext {
  readonly client: SocketDaemonClient
  readonly dir: string
  readonly runtime: InMemoryDaemonRuntime
  readonly server: DaemonServer
  readonly socketPath: string
  readonly connectClient: () => Promise<SocketDaemonClient>
}

/** Run `body` against a real listening `DaemonServer` socket with guaranteed teardown. */
export async function withSocketDaemon<T>(
  body: (ctx: SocketDaemonContext) => Promise<T>,
  options: DaemonHarnessOptions = {},
): Promise<T> {
  return withTempDir(async dir => {
    const socketPath = join(dir, 'daemon.sock')
    const runtime = new InMemoryDaemonRuntime(options.runner, {
      currentProjectDirectory: dir,
      model: 'test-model',
      sessionDirectory: join(dir, 'sessions'),
      ...options.runtimeOptions,
    })
    const server = new DaemonServer({
      socketPath,
      projectDirectory: dir,
      runtime,
      autoTitle: false,
      autoSnapshotTurns: false,
      ...options.serverOptions,
    })
    const clients: SocketDaemonClient[] = []
    await server.start()
    const connectClient = async (): Promise<SocketDaemonClient> => {
      const c = await SocketDaemonClient.connect(socketPath)
      clients.push(c)
      return c
    }
    const client = await connectClient()
    try {
      return await body({ client, dir, runtime, server, socketPath, connectClient })
    } finally {
      for (const c of clients) c.close()
      await server.stop()
    }
  }, options.prefix ?? 'xrx-sock-')
}
