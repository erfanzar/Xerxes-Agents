// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage } from '../../core/parse.js'
import type { MCPClient } from '../../mcp/client.js'
import type { MCPToolCallResult } from '../../mcp/types.js'
import type { JsonObject } from '../../types/toolCalls.js'
import { ComputerUseUnavailableError } from './backend.js'
import type { CuaDriverMcpPort } from './cuaBackend.js'

export interface MCPClientCuaDriverPortOptions {
  readonly isProvisioned?: (signal?: AbortSignal, checkConsent?: () => void) => boolean | Promise<boolean>
  readonly onReset?: () => void
  readonly timeoutMs?: number
}
const READ_ONLY = new Set(['list_apps', 'list_windows', 'get_window_state', 'get_desktop_state', 'get_cursor_position', 'check_permissions'])
const ENDED_SESSION = /session '([^'\s]{1,200})' has ended; tool call '[^']*' was rejected/

/** The session id CuaDriver 0.28 names when it refused a call because that session ended, else undefined. */
export function endedSessionId(result: MCPToolCallResult): string | undefined {
  if (result.isError !== true) return undefined
  for (const c of result.content) { if (c.type === 'text') { const m = ENDED_SESSION.exec(c.text); if (m) return m[1] } }
  return undefined
}

/** One lazy, runtime-owned stdio MCP connection with single-shot ended-session revival. */
export class MCPClientCuaDriverPort implements CuaDriverMcpPort {
  private connecting: Promise<void> | undefined
  private connected = false
  private disposed = false
  private readonly closed = new AbortController()
  private closing: Promise<void> | undefined
  private resetting: Promise<void> | undefined
  private generation = new AbortController()
  private readonly timeoutMs: number

  constructor(private readonly client: Pick<MCPClient, 'callTool' | 'connect' | 'disconnect'> & { readonly connected?: boolean }, private readonly options: MCPClientCuaDriverPortOptions = {}) {
    this.timeoutMs = options.timeoutMs ?? 30_000
    if (!Number.isSafeInteger(this.timeoutMs) || this.timeoutMs < 1 || this.timeoutMs > 120_000) throw new Error('CuaDriver timeoutMs must be an integer between 1 and 120000')
  }

  async isAvailable(signal?: AbortSignal, checkConsent?: () => void): Promise<boolean> {
    this.check(signal)
    return this.options.isProvisioned === undefined || Boolean(await this.options.isProvisioned(signal, checkConsent))
  }

  async start(signal?: AbortSignal, checkConsent?: () => void): Promise<void> {
    this.check(signal)
    // The child can close stdout between calls, when there is no pending promise to reject.
    if (this.connected && this.client.connected === false) await this.reset()
    if (this.connected) return
    if (this.resetting) await this.resetting
    this.check(signal)
    if (!await this.isAvailable(signal, checkConsent)) throw new ComputerUseUnavailableError('CuaDriver binary is missing; set computer_use_cua_driver / XERXES_CUA_DRIVER to its absolute path')
    this.check(signal)
    const own = this.connecting === undefined
    this.connecting ??= this.bounded(() => {
      checkConsent?.()
      return this.client.connect()
    }, signal).then(() => { this.check(signal); this.connected = true })
    await (own ? this.connecting : this.bounded(async () => { await this.connecting }, signal))
  }

  async stop(): Promise<void> {
    this.disposed = true; this.connected = false; this.closed.abort()
    this.closing ??= this.client.disconnect()
    await this.closing
  }

  async callTool(name: string, arguments_: JsonObject, signal?: AbortSignal, checkConsent?: () => void): Promise<MCPToolCallResult> {
    if (this.connected && this.client.connected === false && !READ_ONLY.has(name)) {
      await this.reset()
      throw new ComputerUseUnavailableError('CuaDriver disconnected; no input sent, capture again before deciding')
    }
    await this.start(signal, checkConsent); this.check(signal)
    const call = (tool: string, args: JsonObject) => this.bounded(s => {
      // Reconnect and ended-session revival may both have waited on external work.
      checkConsent?.()
      return this.client.callTool(tool, args, { signal: s })
    }, signal)
    const result = await call(name, arguments_), ended = endedSessionId(result)
    if (ended === undefined || name === 'start_session' || name === 'end_session') return result
    if ((await call('start_session', { session: ended })).isError) return result
    this.check(signal)
    // A revived session has no authority to replay a pending input.
    if (!READ_ONLY.has(name)) return result
    return call(name, arguments_)
  }

  private async reset(): Promise<void> {
    this.connected = false; this.connecting = undefined
    this.options.onReset?.()
    const dropped = this.generation; this.generation = new AbortController(); dropped.abort()
    this.resetting ??= this.client.disconnect().finally(() => { this.resetting = undefined })
    await this.resetting
  }

  private check(signal?: AbortSignal): void {
    if (signal?.aborted) throw new ComputerUseUnavailableError('CuaDriver call cancelled; no action was retried')
    if (this.disposed) throw new ComputerUseUnavailableError('CuaDriver transport is closed; no action was retried')
  }

  private async bounded<T>(invoke: (signal: AbortSignal) => Promise<T>, signal?: AbortSignal): Promise<T> {
    this.check(signal)
    const gen = this.generation.signal, ctrl = new AbortController(), cleanups: (() => void)[] = []
    let timer: ReturnType<typeof setTimeout> | undefined
    try {
      return await Promise.race([
        Promise.resolve().then(() => { this.check(signal); return invoke(ctrl.signal) }),
        new Promise<never>((_, reject) => {
          const fail = (msg: string): void => { reject(new ComputerUseUnavailableError(`${msg}; outcome may be uncertain, capture again; no action was retried`)); ctrl.abort() }
          timer = setTimeout(() => fail(`CuaDriver timed out after ${this.timeoutMs}ms`), this.timeoutMs)
          timer.unref?.()
          for (const [sig, msg] of [[signal, 'CuaDriver call cancelled'], [this.closed.signal, 'CuaDriver transport is closed'], [gen, 'CuaDriver transport was reset by another failed call']] as const) {
            if (!sig) continue
            const onAbort = (): void => fail(msg)
            sig.addEventListener('abort', onAbort, { once: true })
            cleanups.push(() => sig.removeEventListener('abort', onAbort))
            if (sig.aborted) onAbort()
          }
        }),
      ])
    } catch (error) {
      if (!this.disposed && this.generation.signal === gen) await this.reset()
      if (error instanceof ComputerUseUnavailableError) throw error
      throw new ComputerUseUnavailableError(`CuaDriver is unavailable: ${errorMessage(error)}`, error)
    } finally { clearTimeout(timer); for (const fn of cleanups) fn() }
  }
}
