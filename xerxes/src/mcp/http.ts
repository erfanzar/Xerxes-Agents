// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage } from '../core/parse.js'
import { checkUrl } from '../security/urlSafety.js'
import { SSEParser, type SSEEvent } from '../streaming/sse.js'
import {
  MCPConnectionError, MCPProtocolError, MCPSessionExpiredError,
  type MCPClientOptions, type MCPFetch, type MCPHttpTransportKind,
  type MCPJsonRpcNotification, type MCPJsonRpcRequest, type MCPJsonRpcResponse, type MCPServerConfig,
} from './types.js'

const DEFAULT_TIMEOUT_MS = 30_000, JSON_CT = 'application/json', SSE_CT = 'text/event-stream', STREAMABLE_ACCEPT = `${JSON_CT}, ${SSE_CT}`
const HEADER_NAME = /^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$/, VISIBLE_ASCII = /^[\x21-\x7E]+$/
const PROTOCOL_HEADERS = new Set(['accept', 'content-length', 'content-type', 'host', 'last-event-id', 'mcp-protocol-version', 'mcp-session-id'])

type MCPOutboundFrame = MCPJsonRpcNotification | MCPJsonRpcRequest | MCPJsonRpcResponse
export type MCPHttpMessageHandler = (frame: unknown) => void
export type MCPHttpCloseHandler = (error: Error) => void

export class MCPHttpClientTransport {
  readonly expectsResponseInBody: boolean
  readonly kind: MCPHttpTransportKind
  private closed = false
  private legacyAbort: AbortController | undefined
  private legacyEndpoint: URL | undefined
  private legacyReject: ((reason: Error) => void) | undefined
  private legacyResolve: ((endpoint: URL) => void) | undefined
  private legacyReader: ReadableStreamDefaultReader<Uint8Array> | undefined
  private protocolVersion: string | undefined
  private sessionId: string | undefined
  private readonly endpoint: URL
  private readonly fetchImpl: MCPFetch
  private readonly onClosed: MCPHttpCloseHandler
  private readonly onMessage: MCPHttpMessageHandler
  private readonly requestHeaders: Headers
  private readonly serverName: string
  private readonly timeoutMs: number

  constructor(config: MCPServerConfig, kind: MCPHttpTransportKind, onMessage: MCPHttpMessageHandler, onClosed: MCPHttpCloseHandler, options: MCPClientOptions = {}) {
    this.kind = kind; this.expectsResponseInBody = kind === 'streamable_http'
    this.endpoint = parseHttpUrl(config, `MCP ${kind} server ${config.name}`)
    this.fetchImpl = options.fetch ?? fetch; this.onMessage = onMessage; this.onClosed = onClosed
    this.requestHeaders = parseRequestHeaders(config.headers); this.serverName = config.name
    const timeout = config.timeoutMs ?? DEFAULT_TIMEOUT_MS
    if (!Number.isFinite(timeout) || timeout <= 0) throw new MCPConnectionError('MCP timeoutMs must be a positive finite number')
    this.timeoutMs = timeout
  }

  async connect(): Promise<void> { if (this.kind === 'sse') await this.openLegacySseStream() }

  async send(frame: MCPOutboundFrame, signal?: AbortSignal): Promise<void> {
    if (this.closed) throw new MCPConnectionError(`MCP HTTP transport for ${this.serverName} is closed`)
    if (this.kind === 'sse') await this.sendLegacyFrame(frame, signal)
    else await this.sendStreamableFrame(frame, signal)
  }

  setProtocolVersion(version: string): void {
    if (!version.trim()) throw new MCPProtocolError('MCP negotiated an empty protocol version')
    this.protocolVersion = version
  }

  getSessionId(): string | undefined { return this.sessionId }

  async disconnect(): Promise<void> {
    if (this.closed) return
    this.closed = true
    this.legacyReject?.(new MCPConnectionError(`Disconnected from MCP server ${this.serverName}`))
    this.legacyReject = this.legacyResolve = undefined
    this.legacyAbort?.abort(); this.legacyAbort = undefined
    try { await this.legacyReader?.cancel() } catch { /* already closed */ }
    this.legacyReader = undefined
    const sid = this.sessionId; this.sessionId = undefined
    if (this.kind === 'streamable_http' && sid !== undefined) {
      try {
        await this.runWithTimeout(`terminating MCP session for ${this.serverName}`, async signal => {
          await cancelBody(await this.fetchImpl(this.endpoint, { headers: this.headersFor(STREAMABLE_ACCEPT, undefined, sid, true), method: 'DELETE', signal }))
        })
      } catch { /* best-effort teardown */ }
    }
  }

  private async openLegacySseStream(): Promise<void> {
    const controller = new AbortController(); this.legacyAbort = controller
    let timedOut = false
    const timer = setTimeout(() => { timedOut = true; controller.abort() }, this.timeoutMs); timer.unref?.()
    const ready = new Promise<URL>((res, rej) => { this.legacyResolve = res; this.legacyReject = rej })
    try {
      const response = await this.fetchImpl(this.endpoint, { headers: this.headersFor(SSE_CT), method: 'GET', signal: controller.signal })
      if (!response.ok) throw httpStatusError(this.serverName, response, 'opening the legacy SSE stream')
      if (!isContentType(response, SSE_CT)) throw new MCPProtocolError(`MCP legacy SSE endpoint for ${this.serverName} returned ${response.headers.get('content-type') ?? 'no content type'} instead of ${SSE_CT}`)
      if (!response.body) throw new MCPProtocolError(`MCP legacy SSE endpoint for ${this.serverName} returned no response body`)
      const reader = response.body.getReader(); this.legacyReader = reader
      void this.consumeLegacySse(reader)
      await ready
    } catch (error) {
      controller.abort()
      throw timedOut ? new MCPConnectionError(`MCP legacy SSE connection to ${this.serverName} timed out after ${this.timeoutMs}ms`) : asTransportError(error)
    } finally { clearTimeout(timer); this.legacyReject = this.legacyResolve = undefined }
  }

  private async consumeLegacySse(reader: ReadableStreamDefaultReader<Uint8Array>): Promise<void> {
    try {
      await consumeSse(reader, event => {
        if (!this.legacyEndpoint) {
          if (event.event !== 'endpoint') throw new MCPProtocolError(`MCP legacy SSE server ${this.serverName} did not send endpoint as its first event`)
          this.legacyEndpoint = parseLegacyEndpoint(event.data, this.endpoint, this.serverName)
          this.legacyResolve?.(this.legacyEndpoint)
          return
        }
        if (event.event !== 'message') throw new MCPProtocolError(`MCP legacy SSE server ${this.serverName} emitted unexpected ${event.event} event`)
        this.onMessage(parseJsonFrame(event.data, `MCP legacy SSE server ${this.serverName}`))
      })
      if (!this.closed) this.failLegacy(new MCPConnectionError(`MCP legacy SSE stream for ${this.serverName} closed`))
    } catch (error) { if (!this.closed) this.failLegacy(asTransportError(error)) }
    finally { if (this.legacyReader === reader) this.legacyReader = undefined; reader.releaseLock() }
  }

  private failLegacy(error: Error): void { this.legacyReject?.(error); this.legacyReject = this.legacyResolve = undefined; this.onClosed(error) }

  private async sendLegacyFrame(frame: MCPOutboundFrame, callerSignal?: AbortSignal): Promise<void> {
    const endpoint = this.legacyEndpoint
    if (!endpoint) throw new MCPConnectionError(`MCP legacy SSE server ${this.serverName} has not sent a message endpoint`)
    await this.runWithTimeout(`MCP legacy SSE request to ${this.serverName}`, async signal => {
      const res = await this.fetchImpl(endpoint, { body: JSON.stringify(frame), headers: this.headersFor(JSON_CT, JSON_CT), method: 'POST', signal })
      if (!res.ok) throw httpStatusError(this.serverName, res, 'sending a legacy SSE message')
      await cancelBody(res)
    }, callerSignal)
  }

  private async sendStreamableFrame(frame: MCPOutboundFrame, callerSignal?: AbortSignal): Promise<void> {
    await this.runWithTimeout(`MCP Streamable HTTP request to ${this.serverName}`, async signal => {
      const isInit = isRequest(frame) && frame.method === 'initialize'
      const res = await this.fetchImpl(this.endpoint, {
        body: JSON.stringify(frame), headers: this.headersFor(STREAMABLE_ACCEPT, JSON_CT, isInit ? undefined : this.sessionId, !isInit), method: 'POST', signal,
      })
      if (!res.ok) {
        if (res.status === 404 && this.sessionId !== undefined) {
          this.sessionId = undefined
          throw new MCPSessionExpiredError(`MCP Streamable HTTP server ${this.serverName} returned HTTP 404 for the active session`)
        }
        throw httpStatusError(this.serverName, res, 'sending a Streamable HTTP message')
      }
      if (!isRequest(frame)) {
        if (res.status !== 202) throw new MCPProtocolError(`MCP Streamable HTTP server ${this.serverName} returned HTTP ${res.status} for a notification; expected 202`)
        await cancelBody(res); return
      }
      if (isInit) {
        const sid = res.headers.get('mcp-session-id')
        if (sid !== null) {
          if (!VISIBLE_ASCII.test(sid)) throw new MCPProtocolError(`MCP Streamable HTTP server ${this.serverName} returned an invalid Mcp-Session-Id`)
          this.sessionId = sid
        }
      }
      if (isContentType(res, JSON_CT)) { this.onMessage(parseJsonFrame(await res.text(), `MCP Streamable HTTP server ${this.serverName}`)); return }
      if (isContentType(res, SSE_CT)) {
        if (!res.body) throw new MCPProtocolError(`MCP Streamable HTTP server ${this.serverName} returned an empty SSE response`)
        const reader = res.body.getReader()
        try {
          await consumeSse(reader, ev => {
            if (ev.event !== 'message') throw new MCPProtocolError(`MCP Streamable HTTP server ${this.serverName} emitted unexpected ${ev.event} event`)
            this.onMessage(parseJsonFrame(ev.data, `MCP Streamable HTTP server ${this.serverName}`))
          })
        } finally { reader.releaseLock() }
        return
      }
      throw new MCPProtocolError(`MCP Streamable HTTP server ${this.serverName} returned unsupported content type ${res.headers.get('content-type') ?? 'no content type'}`)
    }, callerSignal)
  }

  private headersFor(accept: string, contentType?: string, sessionId?: string, includeProtocol = false): Headers {
    const h = new Headers(this.requestHeaders)
    h.set('Accept', accept)
    if (contentType) h.set('Content-Type', contentType)
    if (includeProtocol && this.protocolVersion !== undefined) h.set('MCP-Protocol-Version', this.protocolVersion)
    if (sessionId !== undefined) h.set('Mcp-Session-Id', sessionId)
    return h
  }

  private async runWithTimeout<T>(label: string, op: (signal: AbortSignal) => Promise<T>, callerSignal?: AbortSignal): Promise<T> {
    if (callerSignal?.aborted) throw new MCPConnectionError(`${label} was aborted`)
    const controller = new AbortController()
    let timedOut = false, callerAborted = false
    const onAbort = (): void => { callerAborted = true; controller.abort() }
    callerSignal?.addEventListener('abort', onAbort, { once: true })
    const timer = setTimeout(() => { timedOut = true; controller.abort() }, this.timeoutMs); timer.unref?.()
    try {
      if (callerSignal?.aborted) onAbort()
      return await op(controller.signal)
    } catch (error) {
      if (callerAborted) throw new MCPConnectionError(`${label} was aborted`)
      if (timedOut) throw new MCPConnectionError(`${label} timed out after ${this.timeoutMs}ms`)
      throw asTransportError(error)
    } finally { clearTimeout(timer); callerSignal?.removeEventListener('abort', onAbort) }
  }
}

async function consumeSse(reader: ReadableStreamDefaultReader<Uint8Array>, onEvent: (event: SSEEvent) => void): Promise<void> {
  const decoder = new TextDecoder(), parser = new SSEParser()
  const emit = () => { for (const e of parser.drain()) if (e.data || e.event === 'message') onEvent(e) }
  for (;;) {
    const { done, value } = await reader.read()
    if (done) { parser.feed(decoder.decode()); parser.feed('\n\n'); emit(); return }
    parser.feed(decoder.decode(value, { stream: true })); emit()
  }
}

function parseHttpUrl(config: MCPServerConfig, label: string): URL {
  if (!config.url) throw new MCPConnectionError(`${label} requires a URL`)
  let url: URL
  try { url = new URL(config.url) } catch { throw new MCPConnectionError(`${label} URL is invalid`) }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') throw new MCPConnectionError(`${label} URL scheme must be http or https`)
  if (!url.hostname) throw new MCPConnectionError(`${label} URL must include a host`)
  if (url.username || url.password) throw new MCPConnectionError(`${label} URL must not include credentials; use headers instead`)
  if (url.hash) throw new MCPConnectionError(`${label} URL must not include a fragment`)
  if (!config.allowPrivateNetwork) {
    const verdict = checkUrl(config.url)
    if (!verdict.allowed) throw new MCPConnectionError(`${label} URL rejected by network safety policy: ${verdict.reason}`)
  }
  return url
}

function parseLegacyEndpoint(value: string, origin: URL, serverName: string): URL {
  let endpoint: URL
  try { endpoint = new URL(value, origin) } catch { throw new MCPProtocolError(`MCP legacy SSE server ${serverName} sent an invalid message endpoint`) }
  if ((endpoint.protocol !== 'http:' && endpoint.protocol !== 'https:') || endpoint.origin !== origin.origin) {
    throw new MCPProtocolError(`MCP legacy SSE server ${serverName} sent a cross-origin message endpoint`)
  }
  return endpoint
}

function parseRequestHeaders(headers: Readonly<Record<string, string>> | undefined): Headers {
  const parsed = new Headers()
  for (const [name, value] of Object.entries(headers ?? {})) {
    if (!HEADER_NAME.test(name)) throw new MCPConnectionError(`MCP HTTP header name ${name} is invalid`)
    if (PROTOCOL_HEADERS.has(name.toLowerCase())) throw new MCPConnectionError(`MCP HTTP header ${name} is controlled by the transport`)
    if (typeof value !== 'string' || value.includes('\r') || value.includes('\n')) throw new MCPConnectionError(`MCP HTTP header ${name} has an invalid value`)
    parsed.set(name, value)
  }
  return parsed
}

const isRequest = (frame: MCPOutboundFrame): frame is MCPJsonRpcRequest => 'id' in frame && 'method' in frame
const isContentType = (res: Response, expected: string): boolean => res.headers.get('content-type')?.split(';', 1)[0]?.trim().toLowerCase() === expected
const parseJsonFrame = (data: string, source: string): unknown => { try { return JSON.parse(data) } catch { throw new MCPProtocolError(`${source} emitted invalid JSON-RPC JSON`) } }
const httpStatusError = (s: string, r: Response, op: string): MCPConnectionError => new MCPConnectionError(`MCP HTTP server ${s} returned HTTP ${r.status} while ${op}`)
const asTransportError = (e: unknown): Error => e instanceof MCPConnectionError || e instanceof MCPProtocolError ? e : new MCPConnectionError(errorMessage(e))
const cancelBody = async (r: Response): Promise<void> => { try { await r.body?.cancel() } catch { /* already closed */ } }
