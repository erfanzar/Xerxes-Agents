// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash, randomBytes } from 'node:crypto'
import { createConnection, type Socket } from 'node:net'
import { connect as connectTls, type TLSSocket } from 'node:tls'
import { WebSocketMonitorDecoder, WebSocketMonitorProtocolError } from './websocketMonitorFrames.js'

const MAX_HEADER_BYTES = 16 * 1024, MAX_PENDING_BYTES = 16 * 1024, MAX_CONTROL_PAYLOAD = 125
const CRITICAL_HEADERS = new Set(['upgrade', 'connection', 'sec-websocket-accept', 'sec-websocket-extensions', 'sec-websocket-protocol'])
const ENCODER = new TextEncoder(), DECODER = new TextDecoder()

export interface MonitorSocket { onopen?: () => void; onmessage?: (event: { data: string }) => void; onerror?: (error: Error) => void; onclose?: (event: { code: number; reason: string }) => void; close(): void }

export function createBoundedMonitorSocket(address: string): MonitorSocket {
  const parsed = parseAddress(address)
  let socket: Socket | TLSSocket | undefined, decoder: WebSocketMonitorDecoder | undefined, closeTimer: ReturnType<typeof setTimeout> | undefined
  let closed = false, opened = false, terminal = false, header = new Uint8Array(0), pending: Uint8Array[] = [], pendingBytes = 0

  const clearCloseTimer = (): void => { if (closeTimer !== undefined) { clearTimeout(closeTimer); closeTimer = undefined } }
  const release = (): void => { clearCloseTimer(); decoder?.close(); decoder = undefined; header = new Uint8Array(0); pending = []; pendingBytes = 0 }
  const sendClose = (active: Socket | TLSSocket | undefined, frame?: Uint8Array): void => {
    if (!active) return
    try { if (frame) active.end(frame); else active.end() } catch { try { active.destroy() } catch {} }
    closeTimer = setTimeout(() => { try { active.destroy() } catch {} }, 250); closeTimer.unref?.()
  }
  const fail = (err: unknown): void => {
    if (terminal || closed) return
    terminal = true; const active = socket; socket = undefined; try { active?.destroy() } catch {}
    release(); try { client.onerror?.(err instanceof Error ? err : new Error(String(err))) } catch {}
  }
  const finish = (code = 1000, reason = ''): void => {
    if (terminal) return
    terminal = true; closed = true; const active = socket; release()
    try {
      if (active && opened && code !== 1006 && code !== 1005) {
        const rb = ENCODER.encode(reason).slice(0, MAX_CONTROL_PAYLOAD - 2), p = new Uint8Array(2 + rb.byteLength)
        p[0] = code >>> 8; p[1] = code & 0xff; p.set(rb, 2); sendClose(active, maskedFrame(0x8, p))
      } else sendClose(active)
    } catch {}
    socket = undefined; try { client.onclose?.({ code, reason }) } catch {}
  }
  const flush = (): void => {
    if (!socket || closed) return
    while (pending.length) {
      const item = pending[0]!
      if (socket.writableLength + item.byteLength > MAX_PENDING_BYTES) return
      let ok: boolean; try { ok = socket.write(item) } catch (e) { return fail(e) }
      pending.shift(); pendingBytes -= item.byteLength
      if (!ok) return
    }
  }
  const client: MonitorSocket = {
    close: () => {
      if (closed || terminal) return
      closed = true; const active = socket; release()
      if (active && opened) sendClose(active, maskedFrame(0x8, new Uint8Array([0x03, 0xE8])))
      else try { active?.destroy() } catch {}
      socket = undefined
    },
  }
  decoder = new WebSocketMonitorDecoder({
    onText: text => { try { client.onmessage?.({ data: text }) } catch (e) { fail(e) } },
    onPing: payload => {
      if (payload.byteLength > MAX_CONTROL_PAYLOAD || closed) return fail(new WebSocketMonitorProtocolError('WebSocket control payload exceeds 125 bytes'))
      const frame = maskedFrame(0xA, payload)
      if (pendingBytes + (socket?.writableLength ?? 0) + frame.byteLength > MAX_PENDING_BYTES) return fail(new WebSocketMonitorProtocolError('WebSocket monitor outbound buffer is full'))
      pending.push(frame); pendingBytes += frame.byteLength; flush()
    },
    onClose: (code, reason) => finish(code, reason),
  })

  const key = randomBytes(16).toString('base64')
  const expectedAccept = createHash('sha1').update(key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest('base64')
  const req = `GET ${parsed.path} HTTP/1.1\r\nHost: ${parsed.hostHeader}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: ${key}\r\nSec-WebSocket-Version: 13\r\n\r\n`
  const active = parsed.tls ? connectTls({ host: parsed.hostname, port: parsed.port, servername: parsed.hostname, rejectUnauthorized: true }) : createConnection({ host: parsed.hostname, port: parsed.port })
  socket = active
  const onEnd = (): void => { if (!opened) fail(new Error('WebSocket monitor closed during handshake')); else finish(1006, 'Connection closed') }
  active.once(parsed.tls ? 'secureConnect' : 'connect', () => {
    if (closed || terminal) { active.destroy(); return }
    const bytes = ENCODER.encode(req)
    if (bytes.byteLength > MAX_PENDING_BYTES) return fail(new Error('WebSocket handshake request exceeds outbound buffer'))
    pending.push(bytes); pendingBytes += bytes.byteLength; flush()
  })
  active.on('data', (raw: Uint8Array) => {
    if (closed || terminal) return
    const data = raw instanceof Uint8Array ? raw : new Uint8Array(raw)
    try {
      if (!opened) {
        const prior = header.byteLength, pre = data.subarray(0, Math.min(data.byteLength, MAX_HEADER_BYTES - prior))
        const joined = new Uint8Array(prior + pre.byteLength); joined.set(header); joined.set(pre, prior); header = joined
        const end = findHeaderEnd(header)
        if (end < 0) { if (header.byteLength >= MAX_HEADER_BYTES) fail(new WebSocketMonitorProtocolError('WebSocket handshake headers exceed 16KiB')); return }
        validateHandshake(DECODER.decode(header.slice(0, end)), expectedAccept)
        opened = true; client.onopen?.()
        if (closed || terminal) return
        const rest = data.subarray(Math.max(0, end + 4 - prior)); header = new Uint8Array(0)
        if (rest.byteLength) decoder!.push(rest)
        return
      }
      decoder!.push(data)
    } catch (e) { fail(e) }
  })
  active.on('drain', flush); active.on('end', onEnd); active.on('close', () => { clearCloseTimer(); if (!terminal && !closed) onEnd() }); active.on('error', fail)
  return client
}

function maskedFrame(opcode: number, payload: Uint8Array): Uint8Array {
  const key = randomBytes(4), f = new Uint8Array(6 + payload.byteLength)
  f[0] = 0x80 | opcode; f[1] = 0x80 | payload.byteLength; f.set(key, 2)
  for (let i = 0; i < payload.byteLength; i++) f[6 + i] = payload[i]! ^ key[i % 4]!
  return f
}
function findHeaderEnd(v: Uint8Array): number { for (let i = 3; i < v.byteLength; i++) if (v[i - 3] === 13 && v[i - 2] === 10 && v[i - 1] === 13 && v[i] === 10) return i - 3; return -1 }
function validateHandshake(raw: string, expectedAccept: string): void {
  const lines = raw.split('\r\n')
  if (!/^HTTP\/1\.1 101(?:\s|$)/.test(lines[0] ?? '')) throw new WebSocketMonitorProtocolError('Invalid WebSocket handshake status')
  const h = new Map<string, string>()
  for (const line of lines.slice(1)) {
    const sep = line.indexOf(':')
    if (sep <= 0) throw new WebSocketMonitorProtocolError('Malformed WebSocket handshake header')
    const name = line.slice(0, sep).trim().toLowerCase(), val = line.slice(sep + 1).trim()
    if (CRITICAL_HEADERS.has(name) && h.has(name)) throw new WebSocketMonitorProtocolError(`Duplicate WebSocket handshake header: ${name}`)
    h.set(name, h.has(name) ? `${h.get(name)}, ${val}` : val)
  }
  if (h.get('upgrade')?.toLowerCase() !== 'websocket' || !h.get('connection')?.toLowerCase().split(',').map(s => s.trim()).includes('upgrade')) throw new WebSocketMonitorProtocolError('Invalid WebSocket upgrade headers')
  if (h.get('sec-websocket-accept') !== expectedAccept) throw new WebSocketMonitorProtocolError('Invalid WebSocket handshake accept')
  if (h.has('sec-websocket-extensions') || h.has('sec-websocket-protocol')) throw new WebSocketMonitorProtocolError('Unsolicited WebSocket handshake extension or subprotocol')
}
function parseAddress(address: string): { hostname: string; port: number; path: string; hostHeader: string; tls: boolean } {
  let u: URL; try { u = new URL(address) } catch { throw new Error('Invalid WebSocket monitor address') }
  if (u.protocol !== 'ws:' && u.protocol !== 'wss:') throw new Error('WebSocket monitor address must use ws:// or wss://')
  if (u.username || u.password || u.search || u.hash) throw new Error('WebSocket monitor address must not contain credentials, query or fragment')
  const port = u.port ? Number(u.port) : u.protocol === 'wss:' ? 443 : 80
  if (!Number.isSafeInteger(port) || port < 1 || port > 65535) throw new Error('Invalid WebSocket monitor port')
  return { hostname: u.hostname.replace(/^\[|\]$/g, ''), port, path: u.pathname || '/', hostHeader: u.host, tls: u.protocol === 'wss:' }
}
