// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createConnection, type Socket } from 'node:net'
import type { JsonRpcPayload } from '../protocol/jsonRpc.js'

const DEFAULT_TIMEOUT_MS = 30_000, MAX_FRAME_BYTES = 16 * 1024 * 1024, MAX_TIMEOUT_MS = 2_147_483_647
const UNKNOWN_OUTCOME = 'after the request was sent; outcome is unknown, inspect the daemon before repeating the mutation'
const isObj = (v: unknown): v is Record<string, unknown> => Boolean(v) && typeof v === 'object' && !Array.isArray(v)

export interface DaemonControlRequestOptions { readonly signal?: AbortSignal; readonly timeoutMs?: number }

export function requestDaemonControl(socketPath: string, method: string, params: JsonRpcPayload, options: DaemonControlRequestOptions = {}): Promise<JsonRpcPayload> {
  const path = socketPath.trim(), name = method.trim(), timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS
  if (!path) return Promise.reject(new TypeError('daemon socket path is required'))
  if (!name) return Promise.reject(new TypeError('daemon control method is required'))
  if (/[\u0000\r\n]/.test(path)) return Promise.reject(new TypeError('daemon socket path contains forbidden control characters'))
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0 || timeoutMs > MAX_TIMEOUT_MS) return Promise.reject(new TypeError(`daemon control timeout must be between 1 and ${MAX_TIMEOUT_MS}ms`))
  if (options.signal?.aborted) return Promise.reject(options.signal.reason ?? new Error('daemon control request aborted'))

  const id = `control-${crypto.randomUUID()}`
  const frame = `${JSON.stringify({ jsonrpc: '2.0', id, method: name, params })}\n`
  if (Buffer.byteLength(frame, 'utf8') > MAX_FRAME_BYTES) return Promise.reject(new Error('daemon control request exceeds the socket frame limit'))

  return new Promise<JsonRpcPayload>((resolve, reject) => {
    let socket: Socket | undefined, chunks: string[] = [], bufferedBytes = 0, settled = false, sent = false
    let timer: ReturnType<typeof setTimeout> | undefined
    const abort = () => finish(options.signal?.reason ?? new Error('daemon control request aborted'))
    const finish = (error?: unknown, result?: JsonRpcPayload): void => {
      if (settled) return
      settled = true
      if (timer !== undefined) clearTimeout(timer)
      options.signal?.removeEventListener('abort', abort)
      socket?.removeAllListeners()
      if (socket && !socket.destroyed) socket.destroy()
      if (error !== undefined) reject(error instanceof Error ? error : new Error(String(error)))
      else resolve(result ?? {})
    }
    const fail = (msg: string) => finish(new Error(msg))

    socket = createConnection(path)
    socket.setEncoding('utf8')
    socket.on('data', (chunk: Buffer | string) => {
      const text = typeof chunk === 'string' ? chunk : chunk.toString('utf8')
      chunks.push(text); bufferedBytes += Buffer.byteLength(text, 'utf8')
      if (bufferedBytes > MAX_FRAME_BYTES) return fail('daemon control response exceeds the socket frame limit')
      if (!text.includes('\n')) return
      let buffer = chunks.join(''); chunks = []; bufferedBytes = 0
      for (let nl = buffer.indexOf('\n'); nl >= 0 && !settled; nl = buffer.indexOf('\n')) {
        const line = buffer.slice(0, nl); buffer = buffer.slice(nl + 1)
        if (!line.trim()) continue
        let value: unknown
        try { value = JSON.parse(line) } catch { return fail('daemon returned malformed JSON-RPC response') }
        if (!isObj(value)) return fail('daemon returned malformed JSON-RPC response')
        if (value.jsonrpc !== '2.0') return fail('daemon returned a non-JSON-RPC response')
        if (value.method === 'event') continue
        if (value.id !== id) return fail('daemon returned a response for an unexpected request id')
        if (isObj(value.error)) return fail(`daemon control ${name} failed${typeof value.error.message === 'string' ? `: ${value.error.message}` : ''}`)
        if (!isObj(value.result)) return fail('daemon returned a malformed JSON-RPC result')
        finish(undefined, value.result as JsonRpcPayload)
      }
      if (!settled && buffer) { chunks = [buffer]; bufferedBytes = Buffer.byteLength(buffer, 'utf8') }
    })
    socket.once('error', (error: Error & { readonly code?: string }) => {
      if (!sent && (error.code === 'ENOENT' || error.code === 'ECONNREFUSED')) {
        return fail(`Xerxes daemon is not running or its socket is unavailable at ${path}; start xerxes daemon --project-dir <project> or open the TUI, and verify the socket path`)
      }
      fail(sent ? `daemon control connection failed ${UNKNOWN_OUTCOME}: ${error.message}` : `daemon control connection failed: ${error.message}`)
    })
    socket.once('close', () => fail(sent ? `daemon control connection closed ${UNKNOWN_OUTCOME}` : 'daemon control connection closed before a response'))
    socket.once('connect', () => { if (!settled) { sent = true; socket?.write(frame) } })
    options.signal?.addEventListener('abort', abort, { once: true })
    timer = setTimeout(() => fail(sent ? `daemon control request timed out ${UNKNOWN_OUTCOME}` : `daemon control request timed out after ${timeoutMs}ms`), timeoutMs)
  })
}
