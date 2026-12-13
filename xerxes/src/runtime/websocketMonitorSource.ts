// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { localOnlyActive, localOnlyRefusal } from './localOnly.js'
import { WebSocketMonitorProtocolError } from './websocketMonitorFrames.js'
import { createBoundedMonitorSocket, type MonitorSocket } from './websocketMonitorSocket.js'

const MAX_URL_CHARS = 4_096, MAX_FRAME_BYTES = 64 * 1024, INITIAL_TIMEOUT_MS = 5_000, RETRY_DELAYS_MS = [250, 1_000, 4_000] as const

export interface WebSocketMonitorEvent { readonly kind: 'message' | 'gap'; readonly text: string; readonly identity: string }
export interface WebSocketMonitorSource {
  open(url: string, onEvent: (event: WebSocketMonitorEvent) => void, onStatus: (status: string) => void, onError: (error: unknown) => void, signal?: AbortSignal): Promise<{ readonly url: string; readonly close: () => void }>
}

const nativeWebSocketMonitorSource: WebSocketMonitorSource = {
  async open(url, onEvent, onStatus, onError, signal) {
    const address = validateUrl(url)
    if (signal?.aborted) throw signal.reason ?? new Error('WebSocket monitor was aborted before opening')
    let socket: MonitorSocket | undefined, timer: ReturnType<typeof setTimeout> | undefined
    let closed = false, everOpened = false, initialSettled = false, retries = 0, generation = 0
    let resolveInitial: (() => void) | undefined, rejectInitial: ((error: unknown) => void) | undefined
    const initial = new Promise<void>((res, rej) => { resolveInitial = res; rejectInitial = rej })

    const clearTimer = (): void => { if (timer !== undefined) { clearTimeout(timer); timer = undefined } }
    const shutdown = (initialErr: unknown, notifyErr?: unknown): void => {
      if (closed) return
      closed = true; generation++; clearTimer()
      const active = socket; socket = undefined; try { active?.close() } catch {}
      signal?.removeEventListener('abort', close)
      if (!initialSettled) { initialSettled = true; rejectInitial?.(initialErr); resolveInitial = undefined; rejectInitial = undefined }
      else if (notifyErr !== undefined) try { onError(notifyErr) } catch {}
    }
    const terminal = (err: unknown): void => shutdown(err, err)
    const close = (): void => shutdown(signal?.reason ?? new Error('WebSocket monitor closed before connection'))

    const failAttempt = (err: unknown, opened: boolean, active: MonitorSocket | undefined, gen: number, done: { v: boolean }): void => {
      if (closed || done.v || gen !== generation) return
      done.v = true; clearTimer(); generation++
      if (socket === active) socket = undefined; try { active?.close() } catch {}
      if (!everOpened) return terminal(err)
      if (opened) {
        try { onEvent({ kind: 'gap', text: JSON.stringify({ event: 'gap', url: address, message: 'WebSocket disconnected; messages may have been missed' }), identity: `gap-${gen}-${Date.now()}` }) }
        catch (e) { return terminal(e) }
        if (closed) return
      }
      if (retries >= RETRY_DELAYS_MS.length) return terminal(new Error(`WebSocket monitor disconnected and exhausted ${RETRY_DELAYS_MS.length} reconnect attempts: ${String(err)}`))
      try { onStatus('reconnecting') } catch {}
      timer = setTimeout(() => { timer = undefined; connect() }, RETRY_DELAYS_MS[retries++]); timer.unref?.()
    }

    const connect = (): void => {
      if (closed) return
      const gen = ++generation, done = { v: false }; let opened = false, active: MonitorSocket
      try { active = createBoundedMonitorSocket(address) } catch (err) { return failAttempt(err, false, undefined, gen, done) }
      socket = active
      timer = setTimeout(() => { if (!closed && !done.v && gen === generation && !opened) failAttempt(new Error(`WebSocket monitor connection timed out after ${INITIAL_TIMEOUT_MS}ms`), false, active, gen, done) }, INITIAL_TIMEOUT_MS)
      timer.unref?.()
      active.onopen = () => {
        if (closed || done.v || gen !== generation) return
        opened = true; clearTimer(); everOpened = true; retries = 0
        if (!initialSettled) { initialSettled = true; resolveInitial?.(); resolveInitial = undefined; rejectInitial = undefined }
        try { onStatus('connected') } catch {}
      }
      active.onmessage = ev => {
        if (closed || gen !== generation) return
        const value: unknown = ev.data
        if (typeof value !== 'string') return terminal(new Error('WebSocket monitor received a binary frame; only text frames are supported'))
        if (Buffer.byteLength(value, 'utf8') > MAX_FRAME_BYTES) return terminal(new Error(`WebSocket monitor text frame exceeds ${MAX_FRAME_BYTES} bytes`))
        try { onEvent({ kind: 'message', text: value, identity: createHash('sha256').update(value, 'utf8').digest('hex') }) } catch (e) { terminal(e) }
      }
      active.onerror = err => { if (!closed && !done.v && gen === generation) { if (err instanceof WebSocketMonitorProtocolError) terminal(err); else failAttempt(err, opened, active, gen, done) } }
      active.onclose = ev => { if (!closed && !done.v && gen === generation) failAttempt(new Error(`WebSocket monitor closed: ${ev.reason || `close code ${ev.code}`}`), opened, active, gen, done) }
    }

    signal?.addEventListener('abort', close, { once: true }); connect(); await initial
    if (closed) throw signal?.reason ?? new Error('WebSocket monitor closed before connection')
    return Object.freeze({ url: address, close })
  },
}

export { nativeWebSocketMonitorSource }

function validateUrl(value: string): string {
  if (typeof value !== 'string' || !value || value.length > MAX_URL_CHARS || /[\0\r\n]/.test(value)) throw new Error('WebSocket monitor URL must be a bounded URL without control characters')
  let p: URL; try { p = new URL(value) } catch { throw new Error('WebSocket monitor URL is invalid') }
  if (p.protocol !== 'wss:' && p.protocol !== 'ws:') throw new Error('WebSocket monitor URL must use ws:// or wss://')
  if (p.username || p.password) throw new Error('WebSocket monitor URL must not contain credentials')
  if (p.search || p.hash) throw new Error('WebSocket monitor URL must not contain query parameters or fragments')
  const host = p.hostname.toLowerCase().replace(/^\[|\]$/g, ''), loopback = host === 'localhost' || host === '127.0.0.1' || host === '::1'
  if (p.protocol === 'ws:' && !loopback) throw new Error('Unencrypted ws:// monitors are limited to loopback hosts')
  if (localOnlyActive() && !loopback) throw localOnlyRefusal(`a WebSocket monitor to ${p.origin}`)
  return p.toString()
}
