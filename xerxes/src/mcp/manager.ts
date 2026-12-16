// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isDeepStrictEqual } from 'node:util'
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
export class MCPCandidateConnectionError extends Error {
  constructor() {
    super('Could not connect to the MCP server or discover its capabilities; no settings were saved')
    this.name = new.target.name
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

type FileSource = boolean | 'project'
type SettingsChange = { kind: 'remove'; name: string } | { kind: 'create' | 'replace' | 'upsert'; config: MCPServerConfig }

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
  private readonly fileConfigurations = new WeakMap<MCPServerConfig, 'user' | 'project'>()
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

  fileSource(name: string): 'user' | 'project' | undefined {
    const config = this.configurations.get(name)
    return config && this.fileConfigurations.get(config)
  }

  isFileRegistration(name: string): boolean {
    return this.fileSource(name) !== undefined
  }

  matchesConfiguration(config: MCPServerConfig): boolean {
    return isDeepStrictEqual(this.configurations.get(config.name), config)
  }

  addServer(config: MCPServerConfig, fromFile: FileSource = false): Promise<boolean> {
    const normalized: MCPServerConfig = { ...config, name: normalizeName(config.name) }
    return this.enqueueServer(normalized.name, async () => {
      if (this.servers.has(normalized.name) || (fromFile && this.configurations.has(normalized.name))) return false
      if (fromFile) this.fileConfigurations.set(normalized, fromFile === 'project' ? 'project' : 'user')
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
  replaceServer(value: unknown, signal?: AbortSignal, commit?: () => undefined, fromFile: FileSource = false): Promise<boolean> { return this.replace(value, false, signal, commit, fromFile) }
  createServer(value: unknown, signal?: AbortSignal, commit?: () => undefined, fromFile: FileSource = false): Promise<boolean> { return this.replace(value, true, signal, commit, fromFile) }

  private async replace(value: unknown, create: boolean, signal?: AbortSignal, commit?: () => undefined, fromFile: FileSource = false): Promise<boolean> {
    const parsed = parseMcpServerConfig(value)
    if (!parsed.ok) throw new TypeError(parsed.error)
    return MCPManager.stageSettings([this], { kind: create ? 'create' : 'replace', config: parsed.config }, signal, commit, fromFile)
  }

  // A single user file backs multiple workspaces. Prepare clients outside the
  // queues so working tools remain usable until every candidate is ready.
  static async stageSettings(managers: readonly MCPManager[], change: SettingsChange, signal?: AbortSignal, commit?: () => undefined, fromFile: FileSource = false): Promise<boolean> {
    const name = change.kind === 'remove' ? change.name : change.config.name
    const config = change.kind === 'remove' ? undefined : change.config
    const token = {}
    const stages = [...new Set(managers)].map(manager => ({
      manager, reserved: false, previous: manager.configurations.get(name), client: manager.servers.get(name),
      candidate: undefined as MCPClientPort | undefined,
    }))
    if (!stages.length) throw new Error('MCP settings host unavailable')
    const checkCancelled = () => { if (signal?.aborted) throw new DOMException('MCP configuration replacement cancelled', 'AbortError') }
    let installed = false
    const prepare = async (stage: typeof stages[number]) => {
      const { manager } = stage
      await manager.enqueueServer(name, async () => {
        stage.previous = manager.configurations.get(name)
        stage.client = manager.servers.get(name)
        if (change.kind === 'create' && stage.previous) throw new Error('MCP server name already exists')
        if (change.kind === 'replace' && !stage.previous) throw new Error('MCP registration no longer exists; refresh settings')
        if ((change.kind === 'remove' || change.kind === 'upsert') && stage.previous && manager.fileSource(name) !== 'user') {
          throw new Error('MCP registration is not owned by the user settings file')
        }
        if (manager.replacements.has(name)) throw new Error('MCP configuration replacement already in progress')
        manager.replacements.add(name)
        manager.replacementTokens.set(name, token)
        stage.reserved = true
      }, signal)
      checkCancelled()
      if (config && config.enabled !== false) {
        try { stage.candidate = await manager.connectClient(config) }
        catch {
          const failure = new MCPCandidateConnectionError()
          if (manager.replacementTokens.get(name) === token) manager.recordFailure(name, 'replace', failure)
          throw failure
        }
      }
    }
    // Reservations exclude other replacements for this name. Drain in-flight
    // calls, then commit and swap all registrations in one synchronous section.
    const publish = async (index: number): Promise<void> => {
      const stage = stages[index]
      if (stage) return stage.manager.enqueueServer(name, async () => {
        const { manager } = stage
        if (manager.replacementTokens.get(name) !== token || manager.configurations.get(name) !== stage.previous || manager.servers.get(name) !== stage.client) {
          throw new Error('MCP registration changed; refresh settings before retrying')
        }
        await publish(index + 1)
      }, signal)
      checkCancelled()
      if (stages.some(s => s.candidate?.connected === false)) throw new MCPCandidateConnectionError()
      commit?.()
      for (const { manager, candidate } of stages) {
        manager.registrationControllers.get(name)?.abort()
        if (config) {
          if (fromFile) manager.fileConfigurations.set(config, fromFile === 'project' ? 'project' : 'user')
          manager.registrationControllers.set(name, new AbortController())
          manager.configurations.set(name, config)
        } else {
          manager.registrationControllers.delete(name)
          manager.configurations.delete(name)
        }
        if (candidate) manager.servers.set(name, candidate)
        else manager.servers.delete(name)
        manager.failures.delete(name)
      }
      installed = true
    }
    try {
      const results = await Promise.allSettled(stages.map(prepare))
      checkCancelled()
      const failed = results.find(r => r.status === 'rejected')
      if (failed) throw failed.reason
      await publish(0)
      return true
    } finally {
      await Promise.all(stages.map(async ({ manager, client, candidate, reserved }) => {
        if (!reserved) return
        try { await (installed ? client : candidate)?.disconnect() }
        catch { manager.recordFailure(name, 'disconnect', new Error('MCP client cleanup failed')) }
        finally { manager.replacementTokens.delete(name); manager.replacements.delete(name) }
      }))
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
    // File-backed transports can echo arbitrary launch data, including short tokens.
    const message = this.isFileRegistration(name) ? 'MCP operation failed; check server settings and connection.' : scrubCredentials(errorMessage(error), secrets)
    const failure: MCPServerFailure = { name, operation, error: message, ...(attempt === undefined ? {} : { attempt }) }
    this.failures.set(name, failure)
    try { this.onFailure?.(failure) } catch { /* ignore */ }
  }
}
