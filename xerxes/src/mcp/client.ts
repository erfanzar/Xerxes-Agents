// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { homedir } from 'node:os'
import { sep } from 'node:path'

import { version } from '../../package.json' with { type: 'json' }
import { defaultSleep } from '../auth/oauthFlows.js'
import { errorMessage } from '../core/parse.js'
import { planSpawn } from '../core/windowsSpawn.js'
import type { JsonObject, JsonSchema } from '../types/toolCalls.js'
import { MCPHttpClientTransport } from './http.js'
import { mcpConfigSecrets, scrubCredentials } from './reconnect.js'
import {
  MCP_PROTOCOL_VERSION, MCP_STREAMABLE_HTTP_PROTOCOL_VERSION, MCPConnectionError, MCPProtocolError,
  MCPRemoteError, MCPSessionExpiredError, isMCPJsonObject, isMCPJsonRpcId, isMCPRecord, mcpJsonRpcFailure,
  type MCPCapabilityKind, type MCPClientOptions, type MCPContent, type MCPHttpTransportKind,
  type MCPImplementation, type MCPInitializeResult, type MCPJsonRpcId, type MCPJsonRpcNotification,
  type MCPJsonRpcRequest, type MCPJsonRpcResponse, type MCPJsonRpcResult, type MCPPrompt,
  type MCPPromptArgument, type MCPPromptResult, type MCPResource, type MCPResourceContentsResult,
  type MCPServerCapabilities, type MCPServerConfig, type MCPTool, type MCPToolAnnotations, type MCPToolCallResult,
} from './types.js'

const DEFAULT_TIMEOUT_MS = 30_000, MAX_STDERR_CHARS = 16_384, MAX_STDERR_DETAIL_CHARS = 1_024
const MAX_STDOUT_BUFFER_CHARS = 1_048_576, PROCESS_KILL_GRACE_MS = 250, MAX_PAGINATION_PAGES = 10_000
const LIST_CHANGED: Readonly<Record<string, MCPCapabilityKind>> = {
  'notifications/tools/list_changed': 'tools',
  'notifications/resources/list_changed': 'resources',
  'notifications/prompts/list_changed': 'prompts',
}

function expandStdioHomePath(value: string): string {
  if (!value.startsWith('~/')) return value
  const home = homedir()
  // Only replace the prefix; normalizing the path can change how symlinks resolve.
  return `${home}${home.endsWith(sep) ? '' : sep}${value.slice(2)}`
}

interface PendingRequest { readonly detach?: () => void; readonly reject: (r: unknown) => void; readonly resolve: (v: MCPJsonRpcResult) => void; readonly timeout: ReturnType<typeof setTimeout> }
export type MCPNotificationHandler = (notification: MCPJsonRpcNotification) => void
export interface MCPToolCallOptions { readonly signal?: AbortSignal }

export class MCPClient {
  private static nextRequestId = 0
  readonly config: MCPServerConfig
  readonly prompts: MCPPrompt[] = []
  readonly resources: MCPResource[] = []
  readonly tools: MCPTool[] = []
  connected = false
  initializeResult: MCPInitializeResult | undefined
  sessionId: string | undefined
  serverCapabilities: MCPServerCapabilities = {}
  serverInfo: MCPImplementation | undefined

  private closing = false
  private connecting: Promise<void> | undefined
  private connectionGeneration = 0
  private readonly capabilityChangeHandlers = new Set<(kind: MCPCapabilityKind) => void>()
  private readonly capabilityRefreshInFlight = new Map<MCPCapabilityKind, Promise<void>>()
  private readonly capabilityRefreshQueued = new Set<MCPCapabilityKind>()
  private readonly notificationHandlers = new Set<MCPNotificationHandler>()
  private readonly pending = new Map<MCPJsonRpcId, PendingRequest>()
  private httpTransport: MCPHttpClientTransport | undefined
  private process: Bun.PipedSubprocess | undefined
  private sessionRecovery: Promise<void> | undefined
  private stderrOutput = ''
  private stdoutReader: ReadableStreamDefaultReader<Uint8Array> | undefined
  private readonly maxLineChars: number

  constructor(config: MCPServerConfig, private readonly options: MCPClientOptions = {}) {
    this.config = config
    this.maxLineChars = config.maxLineChars ?? MAX_STDOUT_BUFFER_CHARS
    if (!Number.isSafeInteger(this.maxLineChars) || this.maxLineChars < 1) {
      throw new MCPConnectionError(`MCP server ${config.name} maxLineChars must be a positive integer`)
    }
    if (options.onCapabilitiesChanged) this.capabilityChangeHandlers.add(options.onCapabilitiesChanged)
  }

  async connect(): Promise<void> {
    if (this.connected) return
    if (this.connecting) return this.connecting
    const attempt = this.connectOnce().finally(() => { if (this.connecting === attempt) this.connecting = undefined })
    this.connecting = attempt
    return attempt
  }

  private async connectOnce(): Promise<void> {
    if (this.config.enabled === false) throw new MCPConnectionError(`MCP server ${this.config.name} is disabled`)
    const generation = ++this.connectionGeneration, transport = this.config.transport ?? 'stdio'
    this.closing = false; this.stderrOutput = ''
    try {
      if (transport === 'stdio') await this.openStdioTransport()
      else if (transport === 'sse' || transport === 'streamable_http') await this.openHttpTransport(transport)
      else throw new MCPConnectionError(`MCP transport ${String(transport)} is not supported`)
      if (this.connectionGeneration !== generation) throw new MCPConnectionError(`Disconnected from MCP server ${this.config.name}`)
      await this.performHandshake()
      if (this.connectionGeneration !== generation) throw new MCPConnectionError(`Disconnected from MCP server ${this.config.name}`)
      await Promise.all([
        this.loadCap('tools', () => this.listTools(), this.tools),
        this.loadCap('resources', () => this.listResources(), this.resources),
        this.loadCap('prompts', () => this.listPrompts(), this.prompts),
      ])
    } catch (error) { if (this.connectionGeneration === generation) await this.disconnect(); throw error }
  }

  private async performHandshake(): Promise<void> {
    const transport = this.config.transport ?? 'stdio'
    const result = await this.request('initialize', {
      capabilities: this.config.clientCapabilities ?? {},
      clientInfo: this.config.clientInfo ?? { name: 'xerxes', version },
      protocolVersion: this.config.protocolVersion ?? (transport === 'streamable_http' ? MCP_STREAMABLE_HTTP_PROTOCOL_VERSION : MCP_PROTOCOL_VERSION),
    }, true)
    this.initializeResult = parseInitializeResult(result)
    this.serverCapabilities = this.initializeResult.capabilities
    this.serverInfo = this.initializeResult.serverInfo
    this.httpTransport?.setProtocolVersion(this.initializeResult.protocolVersion)
    this.sessionId = this.httpTransport?.getSessionId()
    this.connected = true
    await this.notify('notifications/initialized')
  }

  async disconnect(): Promise<void> {
    this.connectionGeneration += 1; this.connecting = undefined; this.capabilityRefreshQueued.clear()
    const proc = this.process, http = this.httpTransport
    this.closing = true; this.connected = false; this.process = this.httpTransport = this.sessionId = undefined
    this.rejectPending(new MCPConnectionError(`Disconnected from MCP server ${this.config.name}`))
    try { await this.stdoutReader?.cancel() } catch { /* already closed */ }
    this.stdoutReader = undefined
    await http?.disconnect()
    if (proc) {
      try { proc.stdin.end() } catch { /* exited */ }
      if (proc.exitCode === null) proc.kill('SIGTERM')
      await Promise.race([proc.exited, defaultSleep(PROCESS_KILL_GRACE_MS)])
      if (proc.exitCode === null) { proc.kill('SIGKILL'); await Promise.race([proc.exited, defaultSleep(PROCESS_KILL_GRACE_MS)]) }
    }
    this.closing = false
  }

  private async openStdioTransport(): Promise<void> {
    if (!this.config.command) throw new MCPConnectionError(`MCP stdio server ${this.config.name} requires a command`)
    let child: Bun.PipedSubprocess
    try {
      const plan = planSpawn(expandStdioHomePath(this.config.command), this.config.args?.map(expandStdioHomePath))
      child = Bun.spawn(plan.argv, {
        env: { ...process.env, ...this.config.env }, stderr: 'pipe', stdin: 'pipe', stdout: 'pipe',
        ...(plan.windowsVerbatimArguments ? { windowsVerbatimArguments: true } : {}),
      })
    } catch (error) { throw asConnectionError(error) }
    this.process = child
    void this.readStdout(child, child.stdout)
    void this.captureStderr(child.stderr)
    void child.exited.then(code => this.handleProcessExit(child, code))
  }

  private async openHttpTransport(kind: MCPHttpTransportKind): Promise<void> {
    const transport = new MCPHttpClientTransport(
      this.config, kind, v => this.handleInboundValue(v),
      e => { if (!this.closing) { this.connected = false; this.rejectPending(e) } }, this.options,
    )
    this.httpTransport = transport
    await transport.connect()
  }

  onNotification(handler: MCPNotificationHandler): () => void { this.notificationHandlers.add(handler); return () => this.notificationHandlers.delete(handler) }
  onCapabilitiesChanged(handler: (kind: MCPCapabilityKind) => void): () => void { this.capabilityChangeHandlers.add(handler); return () => this.capabilityChangeHandlers.delete(handler) }

  async listTools(): Promise<readonly MCPTool[]> { return this.replaceList('tools/list', 'tools', this.tools, parseTool) }
  async listResources(): Promise<readonly MCPResource[]> { return this.replaceList('resources/list', 'resources', this.resources, parseResource) }
  async listPrompts(): Promise<readonly MCPPrompt[]> { return this.replaceList('prompts/list', 'prompts', this.prompts, parsePrompt) }

  private async replaceList<T>(method: string, key: string, target: T[], parse: (v: unknown, server: string) => T): Promise<readonly T[]> {
    target.splice(0, target.length, ...(await this.listAllPages(method, key)).map(v => parse(v, this.config.name)))
    return target
  }

  async callTool(name: string, arguments_: JsonObject = {}, options: MCPToolCallOptions = {}): Promise<MCPToolCallResult> {
    const r = await this.request('tools/call', { name, arguments: arguments_ }, false, options.signal)
    if (!Array.isArray(r.content)) throw new MCPProtocolError('MCP tools/call response did not include a content array')
    if (r.isError !== undefined && typeof r.isError !== 'boolean') throw new MCPProtocolError('MCP tools/call response has an invalid isError flag')
    if (r.structuredContent !== undefined && !isMCPJsonObject(r.structuredContent)) throw new MCPProtocolError('MCP tools/call response has invalid structuredContent')
    return { content: r.content as MCPContent[], ...(r.isError === undefined ? {} : { isError: r.isError }), ...(r.structuredContent === undefined ? {} : { structuredContent: r.structuredContent }) }
  }

  async readResource(uri: string): Promise<MCPResourceContentsResult> {
    const r = await this.request('resources/read', { uri })
    if (!Array.isArray(r.contents)) throw new MCPProtocolError('MCP resources/read response did not include a contents array')
    return { contents: r.contents as MCPResourceContentsResult['contents'] }
  }

  async getPrompt(name: string, arguments_: JsonObject = {}): Promise<MCPPromptResult> {
    const r = await this.request('prompts/get', { name, arguments: arguments_ })
    if (!Array.isArray(r.messages)) throw new MCPProtocolError('MCP prompts/get response did not include a messages array')
    const description = optString(r.description, 'MCP prompts/get response has an invalid description')
    return { messages: r.messages as MCPPromptResult['messages'], ...(description === undefined ? {} : { description }) }
  }

  getStderr(): string { return this.stderrOutput }

  private async loadCap<T>(cap: MCPCapabilityKind, load: () => Promise<readonly T[]>, target: T[]): Promise<void> {
    try { await load() } catch (e) { if (cap in this.serverCapabilities) throw e; target.splice(0, target.length) }
  }

  private async listAllPages(method: string, resultKey: string): Promise<unknown[]> {
    const values: unknown[] = [], cursors = new Set<string>()
    let cursor: string | undefined
    for (let page = 0; page < MAX_PAGINATION_PAGES; page += 1) {
      const result = await this.request(method, cursor === undefined ? {} : { cursor })
      const items = result[resultKey]
      if (!Array.isArray(items)) throw new MCPProtocolError(`MCP ${method} response did not include a ${resultKey} array`)
      values.push(...items)
      const next = result.nextCursor
      if (next === undefined || next === null) return values
      if (typeof next !== 'string' || !next) throw new MCPProtocolError(`MCP ${method} response has an invalid nextCursor`)
      if (cursors.has(next)) throw new MCPProtocolError(`MCP ${method} repeated pagination cursor ${JSON.stringify(next)}`)
      cursors.add(next); cursor = next
    }
    throw new MCPProtocolError(`MCP ${method} exceeded the pagination page limit`)
  }

  private request(method: string, params: MCPJsonRpcResult, allowBeforeConnected = false, signal?: AbortSignal): Promise<MCPJsonRpcResult> {
    if ((!this.process && !this.httpTransport) || (!this.connected && !allowBeforeConnected)) {
      throw new MCPConnectionError(`Not connected to MCP server ${this.config.name}`)
    }
    if (signal?.aborted) return Promise.reject(new MCPConnectionError(`MCP request ${method} was aborted`))
    const id = ++MCPClient.nextRequestId, frame: MCPJsonRpcRequest = { jsonrpc: '2.0', id, method, params }
    const http = this.httpTransport, timeoutMs = this.timeoutMs
    const cancelOnServer = (reason: string) => {
      if (!allowBeforeConnected && this.connected && !this.closing && !http?.expectsResponseInBody) {
        void this.notify('notifications/cancelled', { requestId: id, reason }).catch(() => undefined)
      }
    }
    return new Promise<MCPJsonRpcResult>((resolve, reject) => {
      const timeout = setTimeout(() => {
        if (!this.dropPending(id)) return
        reject(new MCPConnectionError(`MCP request ${method} timed out after ${timeoutMs}ms`))
        cancelOnServer(`Request timed out after ${timeoutMs}ms`)
      }, timeoutMs)
      timeout.unref?.()
      let detach: (() => void) | undefined
      if (signal) {
        const onAbort = () => { if (!this.dropPending(id)) return; reject(new MCPConnectionError(`MCP request ${method} was aborted`)); cancelOnServer('Client cancelled request') }
        signal.addEventListener('abort', onAbort, { once: true })
        detach = () => signal.removeEventListener('abort', onAbort)
      }
      this.pending.set(id, { resolve, reject, timeout, ...(detach ? { detach } : {}) })
      if (signal?.aborted) { this.dropPending(id)?.reject(new MCPConnectionError(`MCP request ${method} was aborted`)); return }
      void this.sendWithSessionRecovery(frame, signal).then(
        () => {
          if (http?.expectsResponseInBody && this.pending.has(id)) {
            this.dropPending(id)?.reject(new MCPProtocolError(`MCP Streamable HTTP response for ${method} ended before its JSON-RPC result`))
          }
        },
        err => this.dropPending(id)?.reject(err instanceof MCPConnectionError || err instanceof MCPProtocolError ? err : asConnectionError(err)),
      )
    })
  }

  private notify(method: string, params?: MCPJsonRpcResult): Promise<void> {
    return this.send(params === undefined ? { jsonrpc: '2.0', method } : { jsonrpc: '2.0', method, params })
  }

  private async sendWithSessionRecovery(frame: MCPJsonRpcNotification | MCPJsonRpcRequest | MCPJsonRpcResponse, signal?: AbortSignal): Promise<void> {
    try { await this.send(frame, signal) }
    catch (error) {
      if (!(error instanceof MCPSessionExpiredError) || ('method' in frame && frame.method === 'initialize') || signal?.aborted) throw error
      this.sessionRecovery ??= this.performHandshake().finally(() => { this.sessionRecovery = undefined })
      await this.sessionRecovery
      if (signal?.aborted) throw new MCPConnectionError('MCP request was aborted during session recovery')
      await this.send(frame, signal)
    }
  }

  private async send(frame: MCPJsonRpcNotification | MCPJsonRpcRequest | MCPJsonRpcResponse, signal?: AbortSignal): Promise<void> {
    const stdin = this.process?.stdin
    if (stdin) { stdin.write(`${JSON.stringify(frame)}\n`); stdin.flush(); return }
    if (this.httpTransport) { await this.httpTransport.send(frame, signal); return }
    throw new MCPConnectionError(`MCP server ${this.config.name} has no writable transport`)
  }

  private async readStdout(proc: Bun.PipedSubprocess, stdout: ReadableStream<Uint8Array>): Promise<void> {
    const decoder = new TextDecoder(), reader = stdout.getReader()
    this.stdoutReader = reader
    let buffer = ''
    try {
      for (;;) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        for (let nl = buffer.indexOf('\n'); nl >= 0; nl = buffer.indexOf('\n')) {
          const line = buffer.slice(0, nl).trim(); buffer = buffer.slice(nl + 1)
          if (line) this.handleLine(line)
        }
        if (buffer.length > this.maxLineChars) {
          this.connected = false
          this.rejectPending(new MCPConnectionError(`MCP server ${this.config.name} exceeded the ${this.maxLineChars} character stdout buffer without a complete line`))
          try { await reader.cancel() } catch { /* closed */ }
          if (this.process === proc && proc.exitCode === null) proc.kill('SIGKILL')
          return
        }
      }
      buffer += decoder.decode()
      if (buffer.trim()) this.handleLine(buffer)
    } catch (error) { if (!this.closing) this.rejectPending(asConnectionError(error)) }
    finally {
      if (this.stdoutReader === reader) this.stdoutReader = undefined
      if (this.process === proc && !this.closing) { this.connected = false; this.rejectPending(new MCPConnectionError(`MCP server ${this.config.name} closed stdout`)) }
    }
  }

  private async captureStderr(stderr: ReadableStream<Uint8Array>): Promise<void> {
    const reader = stderr.getReader(), decoder = new TextDecoder()
    try { for (;;) { const { done, value } = await reader.read(); if (done) return; this.stderrOutput = `${this.stderrOutput}${decoder.decode(value, { stream: true })}`.slice(-MAX_STDERR_CHARS) } }
    finally { this.stderrOutput = `${this.stderrOutput}${decoder.decode()}`.slice(-MAX_STDERR_CHARS) }
  }

  private handleLine(line: string): void {
    try { this.handleInboundValue(JSON.parse(line)) }
    catch { this.debug(`skipping non-JSON stdout line from MCP server ${this.config.name}`) }
  }

  private handleInboundValue(value: unknown): void {
    if (!isMCPRecord(value) || value.jsonrpc !== '2.0') {
      const id = isMCPRecord(value) && isMCPJsonRpcId(value.id) ? value.id : undefined
      if (id !== undefined && this.pending.has(id)) { this.dropPending(id)?.reject(new MCPProtocolError('MCP server emitted an invalid JSON-RPC frame')); return }
      this.debug(`skipping invalid JSON-RPC frame from MCP server ${this.config.name}`); return
    }
    if (typeof value.method === 'string') {
      if (Object.hasOwn(value, 'id') && !isMCPJsonRpcId(value.id)) { this.debug(`skipping MCP server request with an invalid request id from ${this.config.name}`); return }
      if (isMCPJsonRpcId(value.id)) { void this.send(mcpJsonRpcFailure(value.id, -32601, `Client does not implement ${value.method}`)).catch(() => undefined); return }
      const notification: MCPJsonRpcNotification = isMCPRecord(value.params) ? { jsonrpc: '2.0', method: value.method, params: value.params } : { jsonrpc: '2.0', method: value.method }
      for (const h of [...this.notificationHandlers]) try { h(notification) } catch (e) { this.debug(`MCP notification handler for ${this.config.name} threw: ${errorMessage(e)}`) }
      const changed = LIST_CHANGED[notification.method]
      if (changed) this.scheduleCapabilityRefresh(changed)
      return
    }
    if (!isMCPJsonRpcId(value.id)) { this.debug(`skipping MCP server response without a valid request id from ${this.config.name}`); return }
    const pending = this.dropPending(value.id)
    if (!pending) return
    const hasError = Object.hasOwn(value, 'error'), hasResult = Object.hasOwn(value, 'result')
    if (hasError === hasResult) { pending.reject(new MCPProtocolError('MCP server response must include exactly one of result or error')); return }
    if (hasError) {
      if (!isMCPRecord(value.error)) { pending.reject(new MCPProtocolError('MCP server response has an invalid error object')); return }
      const e = value.error
      pending.reject(typeof e.code === 'number' && typeof e.message === 'string'
        ? new MCPRemoteError(e.data === undefined ? { code: e.code, message: e.message } : { code: e.code, message: e.message, data: e.data })
        : new MCPRemoteError({ code: -32603, message: 'MCP server returned a malformed error object' }))
      return
    }
    if (!isMCPRecord(value.result)) { pending.reject(new MCPProtocolError('MCP server response has no result object')); return }
    pending.resolve(value.result)
  }

  private scheduleCapabilityRefresh(kind: MCPCapabilityKind): void {
    if (!this.connected || this.closing) return
    if (this.capabilityRefreshInFlight.has(kind)) { this.capabilityRefreshQueued.add(kind); return }
    const gen = this.connectionGeneration
    const run = (async () => {
      do {
        this.capabilityRefreshQueued.delete(kind)
        if (!this.connected || this.closing || this.connectionGeneration !== gen) return
        if (kind === 'tools') await this.listTools()
        else if (kind === 'resources') await this.listResources()
        else await this.listPrompts()
        if (!this.connected || this.closing || this.connectionGeneration !== gen) return
        for (const h of [...this.capabilityChangeHandlers]) try { h(kind) } catch (e) { this.debug(`MCP capability change handler for ${this.config.name} threw: ${errorMessage(e)}`) }
      } while (this.capabilityRefreshQueued.has(kind))
    })()
      .catch(e => this.debug(`MCP ${kind} refresh after list_changed for ${this.config.name} failed: ${errorMessage(e)}`))
      .finally(() => { if (this.capabilityRefreshInFlight.get(kind) === run) this.capabilityRefreshInFlight.delete(kind) })
    this.capabilityRefreshInFlight.set(kind, run)
  }

  private handleProcessExit(proc: Bun.PipedSubprocess, exitCode: number): void {
    if (this.process !== proc || this.closing) return
    this.connected = false
    const stderr = scrubCredentials(this.stderrOutput.trim(), mcpConfigSecrets(this.config)).slice(-MAX_STDERR_DETAIL_CHARS)
    this.rejectPending(new MCPConnectionError(`MCP server ${this.config.name} exited with code ${exitCode}${stderr ? `: ${stderr}` : ''}`))
  }

  private rejectPending(error: Error): void { for (const id of [...this.pending.keys()]) this.dropPending(id)?.reject(error) }
  private dropPending(id: MCPJsonRpcId): PendingRequest | undefined {
    const p = this.pending.get(id)
    if (!p) return undefined
    this.pending.delete(id); clearTimeout(p.timeout); p.detach?.(); return p
  }
  private debug(message: string): void { try { this.options.debug?.(message) } catch { /* ignore */ } }
  private get timeoutMs(): number {
    const t = this.config.timeoutMs ?? DEFAULT_TIMEOUT_MS
    if (!Number.isFinite(t) || t <= 0) throw new MCPConnectionError('MCP timeoutMs must be a positive finite number')
    return t
  }
}

const optString = (v: unknown, label: string): string | undefined => { if (v !== undefined && typeof v !== 'string') throw new MCPProtocolError(label); return v }
const asConnectionError = (e: unknown): MCPConnectionError => e instanceof MCPConnectionError ? e : new MCPConnectionError(errorMessage(e))

function parseInitializeResult(v: MCPJsonRpcResult): MCPInitializeResult {
  if (typeof v.protocolVersion !== 'string' || !v.protocolVersion.trim()) throw new MCPProtocolError('MCP initialize response has no protocolVersion')
  if (!isMCPRecord(v.capabilities)) throw new MCPProtocolError('MCP initialize response has no capabilities object')
  if (!isMCPRecord(v.serverInfo)) throw new MCPProtocolError('MCP initialize response has no serverInfo object')
  if (typeof v.serverInfo.name !== 'string' || typeof v.serverInfo.version !== 'string') throw new MCPProtocolError('MCP serverInfo must include string name and version fields')
  const instructions = optString(v.instructions, 'MCP initialize response has invalid instructions')
  return { protocolVersion: v.protocolVersion, capabilities: v.capabilities, serverInfo: { name: v.serverInfo.name, version: v.serverInfo.version }, ...(instructions === undefined ? {} : { instructions }) }
}

function parseTool(v: unknown, serverName: string): MCPTool {
  if (!isMCPRecord(v) || typeof v.name !== 'string') throw new MCPProtocolError('MCP tools/list includes an invalid tool')
  const description = optString(v.description, `MCP tool ${v.name} has an invalid description`)
  if (v.inputSchema !== undefined && !isMCPRecord(v.inputSchema)) throw new MCPProtocolError(`MCP tool ${v.name} has an invalid inputSchema`)
  if (v.annotations !== undefined && !isMCPRecord(v.annotations)) throw new MCPProtocolError(`MCP tool ${v.name} has invalid annotations`)
  return { name: v.name, inputSchema: (v.inputSchema ?? {}) as JsonSchema, serverName, ...(description === undefined ? {} : { description }), ...(v.annotations === undefined ? {} : { annotations: v.annotations as MCPToolAnnotations }) }
}

function parseResource(v: unknown, serverName: string): MCPResource {
  if (!isMCPRecord(v) || typeof v.uri !== 'string' || typeof v.name !== 'string') throw new MCPProtocolError('MCP resources/list includes an invalid resource')
  const description = optString(v.description, `MCP resource ${v.uri} has an invalid description`)
  const mimeType = optString(v.mimeType, `MCP resource ${v.uri} has an invalid mimeType`)
  return { uri: v.uri, name: v.name, serverName, ...(description === undefined ? {} : { description }), ...(mimeType === undefined ? {} : { mimeType }) }
}

function parsePrompt(v: unknown, serverName: string): MCPPrompt {
  if (!isMCPRecord(v) || typeof v.name !== 'string') throw new MCPProtocolError('MCP prompts/list includes an invalid prompt')
  const description = optString(v.description, `MCP prompt ${v.name} has an invalid description`)
  if (v.arguments !== undefined && !Array.isArray(v.arguments)) throw new MCPProtocolError(`MCP prompt ${v.name} has invalid arguments`)
  return { name: v.name, serverName, ...(description === undefined ? {} : { description }), ...(v.arguments === undefined ? {} : { arguments: v.arguments.map(parsePromptArgument) }) }
}

function parsePromptArgument(v: unknown): MCPPromptArgument {
  if (!isMCPRecord(v) || typeof v.name !== 'string') throw new MCPProtocolError('MCP prompt has an invalid argument')
  const description = optString(v.description, `MCP prompt argument ${v.name} has an invalid description`)
  if (v.required !== undefined && typeof v.required !== 'boolean') throw new MCPProtocolError(`MCP prompt argument ${v.name} has an invalid required flag`)
  return { name: v.name, ...(description === undefined ? {} : { description }), ...(v.required === undefined ? {} : { required: v.required }) }
}
