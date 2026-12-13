// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage, positiveInteger } from '../core/parse.js'
import type { JsonObject } from '../types/toolCalls.js'
import { MCPClient, type MCPToolCallOptions } from './client.js'
import { parseMcpServerConfig } from './config.js'
import { MCPReconnectError, mcpConfigSecrets, reconnectWithBackoff, scrubCredentials, type ReconnectWithBackoffOptions } from './reconnect.js'
import type {
  MCPCapabilityKind, MCPPrompt, MCPPromptResult, MCPResource,
  MCPResourceContentsResult, MCPServerConfig, MCPTool, MCPToolCallResult,
} from './types.js'

export interface MCPClientPort {
  readonly config: MCPServerConfig
  readonly prompts: readonly MCPPrompt[]
  readonly resources: readonly MCPResource[]
  readonly tools: readonly MCPTool[]
  readonly connected?: boolean
  connect(): Promise<void>
  disconnect(): Promise<void>
  callTool(name: string, arguments_?: JsonObject, options?: MCPToolCallOptions): Promise<MCPToolCallResult>
  readResource(uri: string): Promise<MCPResourceContentsResult>
  getPrompt(name: string, arguments_?: JsonObject): Promise<MCPPromptResult>
  onCapabilitiesChanged?(handler: (kind: MCPCapabilityKind) => void): () => void
}

export type MCPClientFactory = (config: MCPServerConfig) => MCPClientPort | Promise<MCPClientPort>
export type MCPServerLifecycleOperation = 'connect' | 'disconnect' | 'reconnect' | 'replace'
export interface MCPServerFailure { readonly attempt?: number; readonly error: string; readonly name: string; readonly operation: MCPServerLifecycleOperation }
export interface MCPServerCapabilitiesSummary { readonly prompts: number; readonly resources: number; readonly tools: number }
export interface MCPCapabilitiesChangedEvent { readonly kind: MCPCapabilityKind; readonly name: string }
export interface MCPServerStatus extends MCPServerCapabilitiesSummary {
  readonly state?: 'disabled' | 'failed' | 'disconnected'
  readonly connected: boolean
  readonly lastError?: string
  readonly name: string
}
export interface MCPManagerOptions {
  readonly clientFactory?: MCPClientFactory
  readonly maxPendingOperationsPerServer?: number
  readonly onCapabilitiesChanged?: (event: MCPCapabilitiesChangedEvent) => void
  readonly onFailure?: (failure: MCPServerFailure) => void
  readonly reconnect?: ReconnectWithBackoffOptions
}

export class MCPServerQueueFullError extends Error {
  constructor(readonly serverName: string, readonly limit: number) {
    super(`MCP server '${serverName}' has reached its pending operation limit (${limit})`); this.name = new.target.name
  }
}
export class MCPCapabilityNotFoundError extends Error {
  constructor(readonly capability: 'prompt' | 'resource' | 'tool', readonly capabilityName: string) {
    super(`${capability} ${capabilityName} not found in any connected MCP server`); this.name = new.target.name
  }
}

const normalizeName = (name: string): string => {
  const n = name.trim()
  if (!n) throw new TypeError('MCP server name must not be empty')
  return n
}

export class MCPManager {
  static readonly DEFAULT_MAX_PENDING_OPERATIONS_PER_SERVER = 1_000
  private readonly clientFactory: MCPClientFactory
  private readonly maxPendingOperationsPerServer: number
  private readonly onFailure: ((failure: MCPServerFailure) => void) | undefined
  private readonly reconnectOptions: ReconnectWithBackoffOptions | undefined
  private readonly failures = new Map<string, MCPServerFailure>()
  private readonly serverOperations = new Map<string, Promise<void>>()
  private readonly pendingServerOperations = new Map<string, number>()
  private readonly capabilityListeners = new Set<(event: MCPCapabilitiesChangedEvent) => void>()
  private readonly configurations = new Map<string, MCPServerConfig>()
  private readonly registrationControllers = new Map<string, AbortController>()
  private readonly servers = new Map<string, MCPClientPort>()
  private readonly replacements = new Set<string>()
  private readonly replacementTokens = new Map<string, object>()

  constructor(options: MCPManagerOptions = {}) {
    this.clientFactory = options.clientFactory ?? (config => new MCPClient(config))
    this.maxPendingOperationsPerServer = positiveInteger(options.maxPendingOperationsPerServer ?? MCPManager.DEFAULT_MAX_PENDING_OPERATIONS_PER_SERVER, 'maxPendingOperationsPerServer')
    if (options.onCapabilitiesChanged) this.capabilityListeners.add(options.onCapabilitiesChanged)
    this.onFailure = options.onFailure
    this.reconnectOptions = options.reconnect
  }

  onCapabilitiesChanged(listener: (event: MCPCapabilitiesChangedEvent) => void): () => void {
    this.capabilityListeners.add(listener); return () => { this.capabilityListeners.delete(listener) }
  }

  addServer(config: MCPServerConfig): Promise<boolean> {
    const normalized: MCPServerConfig = { ...config, name: normalizeName(config.name) }
    return this.enqueueServer(normalized.name, async () => {
      if (this.servers.has(normalized.name)) return false
      this.registrationControllers.get(normalized.name)?.abort()
      this.registrationControllers.set(normalized.name, new AbortController())
      this.configurations.set(normalized.name, normalized)
      if (normalized.enabled === false) return false
      try {
        this.servers.set(normalized.name, await this.connectClient(normalized))
        this.failures.delete(normalized.name)
        return true
      } catch (error) {
        this.recordFailure(normalized.name, 'connect', error, undefined, mcpConfigSecrets(normalized))
        return false
      }
    })
  }

  start(config: MCPServerConfig): Promise<boolean> { return this.addServer(config) }
  replaceServer(value: unknown, signal?: AbortSignal, commit?: () => undefined): Promise<boolean> { return this.stageSettings(value, false, signal, commit) }
  createServer(value: unknown, signal?: AbortSignal, commit?: () => undefined): Promise<boolean> { return this.stageSettings(value, true, signal, commit) }

  private async stageSettings(value: unknown, create: boolean, signal?: AbortSignal, commit?: () => undefined): Promise<boolean> {
    const parsed = parseMcpServerConfig(value)
    if (!parsed.ok) throw new TypeError(parsed.error)
    const config = parsed.config, token = {}
    const baseline = await this.enqueueServer(config.name, async () => {
      const prev = this.configurations.get(config.name)
      if (create && prev) throw new Error('MCP server name already exists')
      if (!create && !prev) throw new Error('MCP registration no longer exists; refresh settings')
      if (this.replacements.has(config.name)) throw new Error('MCP configuration replacement already in progress')
      this.replacements.add(config.name); this.replacementTokens.set(config.name, token)
      return { config: prev, client: this.servers.get(config.name) }
    }, signal)
    const isCurrent = () => this.replacementTokens.get(config.name) === token
      && this.configurations.get(config.name) === baseline.config && this.servers.get(config.name) === baseline.client
    const secrets = [...mcpConfigSecrets(config), ...(baseline.config ? mcpConfigSecrets(baseline.config) : [])]
    const checkCancelled = () => { if (signal?.aborted) throw new DOMException('MCP configuration replacement cancelled', 'AbortError') }
    let candidate: MCPClientPort | undefined, installed = false
    try {
      checkCancelled()
      if (config.enabled !== false) candidate = await this.connectClient(config)
      checkCancelled()
      return await this.enqueueServer(config.name, async () => {
        checkCancelled()
        if (!isCurrent()) throw new Error('MCP registration changed; refresh settings before retrying')
        commit?.()
        this.registrationControllers.get(config.name)?.abort()
        this.registrationControllers.set(config.name, new AbortController())
        this.configurations.set(config.name, config)
        if (candidate) this.servers.set(config.name, candidate); else this.servers.delete(config.name)
        installed = true; this.failures.delete(config.name)
        try { await baseline.client?.disconnect() } catch (e) { this.recordFailure(config.name, 'disconnect', e, undefined, secrets) }
        return true
      }, signal)
    } catch (error) {
      if (isCurrent()) this.recordFailure(config.name, 'replace', error, undefined, secrets)
      if (signal?.aborted) throw new DOMException('MCP configuration replacement cancelled', 'AbortError')
      throw new Error(scrubCredentials(errorMessage(error), secrets))
    } finally {
      if (candidate && !installed) try { await candidate.disconnect() } catch (e) { if (isCurrent()) this.recordFailure(config.name, 'disconnect', e, undefined, secrets) }
      this.replacements.delete(config.name)
      if (this.replacementTokens.get(config.name) === token) this.replacementTokens.delete(config.name)
    }
  }

  removeServer(name: string): Promise<boolean> {
    const n = normalizeName(name)
    return this.enqueueServer(n, async () => {
      this.replacementTokens.delete(n)
      const configured = this.configurations.delete(n)
      this.registrationControllers.get(n)?.abort(); this.registrationControllers.delete(n)
      const client = this.servers.get(n)
      if (!client) { this.failures.delete(n); return configured }
      this.servers.delete(n)
      try { await client.disconnect(); this.failures.delete(n) }
      catch (e) { this.recordFailure(n, 'disconnect', e, undefined, mcpConfigSecrets(client.config)) }
      return true
    })
  }

  stop(name: string): Promise<boolean> { return this.removeServer(name) }

  async reconnect(name: string): Promise<boolean> {
    const n = normalizeName(name)
    const reg = await this.enqueueServer(n, async () => {
      const config = this.configurations.get(n)
      if (!config || config.enabled === false) return undefined
      const client = this.servers.get(n)
      if (client) this.servers.delete(n)
      return { client, config, signal: this.registrationControllers.get(n)!.signal }
    })
    if (!reg) return false
    const { client: previous, config, signal } = reg
    const isCurrent = () => this.configurations.get(n) === config
    const secrets = mcpConfigSecrets(config)
    try { await previous?.disconnect() } catch (e) { if (isCurrent()) this.recordFailure(n, 'disconnect', e, undefined, secrets) }
    let candidate: MCPClientPort
    try {
      const cfg = this.reconnectOptions
      candidate = await reconnectWithBackoff(
        () => { if (!isCurrent()) throw new Error('MCP registration was removed or replaced'); return this.connectClient(config) },
        {
          signal: cfg?.signal ? AbortSignal.any([signal, cfg.signal]) : signal,
          ...(cfg?.policy === undefined ? {} : { policy: cfg.policy }),
          ...(cfg?.sleep === undefined ? {} : { sleep: cfg.sleep }),
          onError: async (attempt, e) => { if (!isCurrent()) return; this.recordFailure(n, 'reconnect', e, attempt, secrets); await cfg?.onError?.(attempt, e) },
        },
      )
    } catch (e) {
      if (isCurrent()) this.recordFailure(n, 'reconnect', e, e instanceof MCPReconnectError ? e.attempts : undefined, secrets)
      return false
    }
    return this.enqueueServer(n, async () => {
      if (!isCurrent() || this.servers.has(n)) {
        try { await candidate.disconnect() } catch (e) { if (isCurrent()) this.recordFailure(n, 'disconnect', e, undefined, secrets) }
        return isCurrent() && this.servers.has(n)
      }
      this.servers.set(n, candidate); this.failures.delete(n); return true
    })
  }

  async disconnectAll(): Promise<void> { await Promise.all([...new Set([...this.listConfiguredServers(), ...this.replacements])].map(n => this.removeServer(n))) }
  stopAll(): Promise<void> { return this.disconnectAll() }
  getServer(name: string): MCPClientPort | undefined { return this.servers.get(normalizeName(name)) }
  listServers(): string[] { return [...this.servers.keys()] }
  listConfiguredServers(): string[] { return [...this.configurations.keys()] }

  status(name: string): MCPServerStatus | undefined {
    const n = normalizeName(name), client = this.servers.get(n), failure = this.failures.get(n)
    if (!client) {
      const config = this.configurations.get(n)
      if (!config) return undefined
      return { name: n, connected: false, tools: 0, resources: 0, prompts: 0, state: config.enabled === false ? 'disabled' : failure ? 'failed' : 'disconnected', ...(failure ? { lastError: failure.error } : {}) }
    }
    return { name: n, connected: client.connected ?? true, tools: client.tools.length, resources: client.resources.length, prompts: client.prompts.length, ...(failure ? { lastError: failure.error } : {}) }
  }

  listStatus(): MCPServerStatus[] { return this.listConfiguredServers().flatMap(n => { const s = this.status(n); return s ? [s] : [] }) }
  lifecycleFailures(): MCPServerFailure[] { return [...this.failures.values()].map(f => ({ ...f })) }
  lastFailure(name: string): MCPServerFailure | undefined { const f = this.failures.get(normalizeName(name)); return f ? { ...f } : undefined }

  getAllTools(): MCPTool[] {
    const tools: MCPTool[] = [], names = new Set<string>()
    for (const [serverName, client] of this.servers) for (const t of client.tools) if (!names.has(t.name)) { names.add(t.name); tools.push({ ...t, serverName }) }
    return tools
  }

  getAllResources(): MCPResource[] { return [...this.servers].flatMap(([serverName, c]) => c.resources.map(r => ({ ...r, serverName }))) }
  getAllPrompts(): MCPPrompt[] { return [...this.servers].flatMap(([serverName, c]) => c.prompts.map(p => ({ ...p, serverName }))) }

  async callTool(name: string, arguments_: JsonObject = {}, options: MCPToolCallOptions = {}): Promise<MCPToolCallResult> {
    const client = this.findClient('tool', name, c => c.tools.some(t => t.name === name))
    return this.callServerTool(client.config.name, client, name, arguments_, options)
  }

  async callServerTool(server: string, client: MCPClientPort, name: string, arguments_: JsonObject = {}, options: MCPToolCallOptions = {}): Promise<MCPToolCallResult> {
    return this.runOnClient(server, client, `MCP server '${server}' changed or disconnected; refresh the tool inventory`, () => {
      options.signal?.throwIfAborted()
      if (!client.tools.some(t => t.name === name)) throw new MCPCapabilityNotFoundError('tool', name)
      return client.callTool(name, arguments_, options)
    }, options.signal)
  }

  async readResource(uri: string): Promise<MCPResourceContentsResult> {
    const client = this.findClient('resource', uri, c => c.resources.some(r => r.uri === uri))
    return this.runOnClient(client.config.name, client, 'MCP server changed or disconnected; refresh the resource inventory', () => client.readResource(uri))
  }

  async getPrompt(name: string, arguments_: JsonObject = {}): Promise<MCPPromptResult> {
    const client = this.findClient('prompt', name, c => c.prompts.some(p => p.name === name))
    return this.runOnClient(client.config.name, client, 'MCP server changed or disconnected; refresh the prompt inventory', () => client.getPrompt(name, arguments_))
  }

  getCapabilitiesSummary(): Record<string, MCPServerCapabilitiesSummary> {
    return Object.fromEntries([...this.servers].map(([n, c]) => [n, { tools: c.tools.length, resources: c.resources.length, prompts: c.prompts.length }]))
  }

  private runOnClient<T>(server: string, client: MCPClientPort, staleMsg: string, fn: () => Promise<T>, signal?: AbortSignal): Promise<T> {
    const n = normalizeName(server)
    return this.enqueueServer(n, () => {
      if (this.servers.get(n) !== client || client.connected === false) throw new Error(staleMsg)
      return fn()
    }, signal)
  }

  private async connectClient(config: MCPServerConfig): Promise<MCPClientPort> {
    const client = await this.clientFactory(config)
    try {
      await client.connect()
      client.onCapabilitiesChanged?.(kind => {
        if (this.servers.get(config.name) !== client) return
        for (const listener of [...this.capabilityListeners]) try { listener({ name: config.name, kind }) } catch { /* ignore */ }
      })
      return client
    } catch (error) { try { await client.disconnect() } catch { /* preserve connect error */ }; throw error }
  }

  private enqueueServer<T>(name: string, operation: () => Promise<T>, signal?: AbortSignal): Promise<T> {
    const cancelled = () => new DOMException('MCP operation cancelled before execution', 'AbortError')
    if (signal?.aborted) return Promise.reject(cancelled())
    const count = this.pendingServerOperations.get(name) ?? 0
    if (count >= this.maxPendingOperationsPerServer) return Promise.reject(new MCPServerQueueFullError(name, this.maxPendingOperationsPerServer))
    this.pendingServerOperations.set(name, count + 1)
    const previous = this.serverOperations.get(name) ?? Promise.resolve()
    let started = false, rejectWaiting: ((reason: unknown) => void) | undefined
    const abort = () => { if (!started) rejectWaiting?.(cancelled()) }
    const run = () => { started = true; signal?.removeEventListener('abort', abort); if (signal?.aborted) throw cancelled(); return operation() }
    const pending = previous.then(run, run), settled = pending.then(() => undefined, () => undefined)
    this.serverOperations.set(name, settled)
    void settled.finally(() => {
      const rem = (this.pendingServerOperations.get(name) ?? 1) - 1
      if (rem === 0) this.pendingServerOperations.delete(name); else this.pendingServerOperations.set(name, rem)
      if (this.serverOperations.get(name) === settled) this.serverOperations.delete(name)
    })
    if (!signal) return pending
    return new Promise<T>((resolve, reject) => {
      rejectWaiting = reject; signal.addEventListener('abort', abort, { once: true })
      if (signal.aborted) abort()
      pending.then(v => { signal.removeEventListener('abort', abort); resolve(v) }, e => { signal.removeEventListener('abort', abort); reject(e) })
    })
  }

  private findClient(capability: 'prompt' | 'resource' | 'tool', name: string, match: (c: MCPClientPort) => boolean): MCPClientPort {
    for (const c of this.servers.values()) if (match(c)) return c
    throw new MCPCapabilityNotFoundError(capability, name)
  }

  private recordFailure(name: string, operation: MCPServerLifecycleOperation, error: unknown, attempt?: number, secrets: readonly string[] = []): void {
    const failure: MCPServerFailure = { name, operation, error: scrubCredentials(errorMessage(error), secrets), ...(attempt === undefined ? {} : { attempt }) }
    this.failures.set(name, failure)
    try { this.onFailure?.(failure) } catch { /* ignore */ }
  }
}
