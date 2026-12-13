// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isIP } from 'node:net'

import type { ChannelManager } from './manager.js'
import { nonBlank, positiveInteger } from './webhookRelay.js'
import { constantTimeEqualStrings } from './webhookSignatures.js'
import type { WebhookCapableChannel } from './webhooks.js'

export interface ChannelWebhookServerOptions {
  readonly authToken?: string; readonly host?: string; readonly manager: ChannelManager
  readonly maxBodyBytes?: number; readonly pathPrefix?: string; readonly port?: number
}

/** Bun-native HTTP receiver for configured webhook-capable channel adapters. */
export class ChannelWebhookServer {
  readonly authToken: string
  readonly host: string
  readonly manager: ChannelManager
  readonly maxBodyBytes: number
  readonly pathPrefix: string
  readonly port: number
  private server: Bun.Server<undefined> | undefined

  constructor(options: ChannelWebhookServerOptions) {
    this.manager = options.manager
    this.authToken = options.authToken?.trim() ?? ''
    this.host = nonBlank(options.host) ?? '127.0.0.1'
    if (!isLoopbackHost(this.host) && !this.authToken) throw new TypeError('non-loopback webhook listeners require authToken')
    const port = options.port ?? 0
    if (!Number.isInteger(port) || port < 0 || port > 65_535) throw new RangeError('port must be an integer between 0 and 65535')
    this.port = port
    this.maxBodyBytes = positiveInteger(options.maxBodyBytes ?? 1_048_576, 'maxBodyBytes')
    const prefix = (options.pathPrefix ?? '/channels').trim().replace(/\/+$/, '') || '/channels'
    if (!prefix.startsWith('/')) throw new TypeError('pathPrefix must start with a slash')
    this.pathPrefix = prefix
  }

  get url(): URL | undefined { return this.server?.url }
  get listeningPort(): number | undefined { return this.server?.port }
  start(): void { if (!this.server) this.server = Bun.serve({ hostname: this.host, port: this.port, fetch: req => this.handle(req) }) }
  async stop(): Promise<void> { const s = this.server; if (!s) return; this.server = undefined; await Promise.resolve(s.stop(true)) }

  async handle(request: Request): Promise<Response> {
    const { pathname } = new URL(request.url)
    if (pathname === this.pathPrefix) {
      if (request.method !== 'GET') return new Response('Method Not Allowed', { status: 405, headers: { Allow: 'GET' } })
      if (!this.authorized(request)) return new Response('unauthorized', { status: 401 })
      return new Response(JSON.stringify({ ok: true, channels: this.manager.list() }), { headers: { 'Content-Type': 'application/json; charset=utf-8' } })
    }
    const name = webhookName(pathname, this.pathPrefix)
    if (!name) return new Response('Not Found', { status: 404 })
    if (request.method !== 'POST') return new Response('Method Not Allowed', { status: 405, headers: { Allow: 'POST' } })
    if (!this.authorized(request)) return new Response('unauthorized', { status: 401 })
    const channel = this.manager.registry.get(name)
    if (!channel) return new Response(`unknown channel ${JSON.stringify(name)}`, { status: 404 })
    if (!('handleWebhook' in channel) || typeof channel.handleWebhook !== 'function') {
      return new Response('channel does not support webhooks', { status: 400 })
    }
    const wh = channel as WebhookCapableChannel
    const cap = 'maxWebhookBodyBytes' in wh && typeof wh.maxWebhookBodyBytes === 'number' && Number.isSafeInteger(wh.maxWebhookBodyBytes) && wh.maxWebhookBodyBytes > 0
      ? wh.maxWebhookBodyBytes
      : Number.MAX_SAFE_INTEGER
    let body: Uint8Array
    try { body = await readBody(request, Math.min(this.maxBodyBytes, cap)) } catch (error) {
      return error instanceof WebhookBodyTooLargeError ? new Response('request body too large', { status: 413 }) : new Response('invalid request body', { status: 400 })
    }
    const res = await wh.handleWebhook(Object.fromEntries(request.headers.entries()), body)
    return new Response(res.body, { status: res.status, ...(res.headers === undefined ? {} : { headers: res.headers }) })
  }

  private authorized(request: Request): boolean {
    if (!this.authToken) return true
    const m = /^Bearer\s+(\S+)\s*$/.exec(request.headers.get('authorization') ?? '')
    return m !== null && constantTimeEqualStrings(m[1] ?? '', this.authToken)
  }
}

class WebhookBodyTooLargeError extends Error {}

async function readBody(request: Request, limit: number): Promise<Uint8Array> {
  const declared = request.headers.get('content-length')
  if (declared && (!/^\d+$/.test(declared) || Number(declared) > limit)) throw new WebhookBodyTooLargeError()
  if (!request.body) return new Uint8Array()
  const reader = request.body.getReader(), chunks: Uint8Array[] = []
  let size = 0
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      size += value.byteLength
      if (size > limit) { await reader.cancel().catch(() => undefined); throw new WebhookBodyTooLargeError() }
      chunks.push(value)
    }
  } finally { reader.releaseLock() }
  const body = new Uint8Array(size)
  let off = 0
  for (const c of chunks) { body.set(c, off); off += c.byteLength }
  return body
}

function webhookName(pathname: string, prefix: string): string | undefined {
  if (!pathname.startsWith(`${prefix}/`) || !pathname.endsWith('/webhook')) return undefined
  const name = pathname.slice(prefix.length + 1, -'/webhook'.length)
  if (!name || name.includes('/')) return undefined
  try { return decodeURIComponent(name) } catch { return undefined }
}

function isLoopbackHost(host: string): boolean {
  const norm = host.trim().toLowerCase()
  if (norm === 'localhost') return true
  const bare = norm.replace(/^\[|\]$/g, '')
  if (isIP(bare) === 4) return bare.startsWith('127.')
  return isIP(bare) === 6 && (bare === '::1' || bare === '0:0:0:0:0:0:0:1' || (bare.startsWith('::ffff:127.') && isIP(bare.slice(7)) === 4))
}
