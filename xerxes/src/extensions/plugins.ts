// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { statSync } from 'node:fs'
import { readdir, stat } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

import { isWindows } from '../core/hostPlatform.js'
import { errorMessage, isRecord } from '../core/parse.js'
import type { FetchImplementation, LlmClient } from '../llms/client.js'
import type { ProviderOverrides } from '../llms/providerRegistry.js'
import { DependencyResolver, parseDependency, VersionConstraint } from './dependency.js'
import type { HookCallback, HookPoint } from './hooks.js'
import type { SlashHandler, SlashPluginOptions } from './slashPlugins.js'

export const PluginType = { TOOL: 'tool', HOOK: 'hook', PROVIDER: 'provider', CHANNEL: 'channel', SEARCH: 'search', SPEECH: 'speech' } as const
export type PluginType = (typeof PluginType)[keyof typeof PluginType]
export type PluginTool = (...args: unknown[]) => unknown | Promise<unknown>

export interface PluginToolContext { readonly signal?: AbortSignal; readonly sessionId?: string; readonly agentId?: string; readonly secrets?: Readonly<Record<string, string>> }
export interface PluginPermissions { readonly network?: readonly string[]; readonly env?: readonly string[]; readonly filesystem?: readonly string[]; readonly secrets?: readonly string[] }
export interface NormalizedPluginPermissions { readonly network: readonly string[]; readonly env: readonly string[]; readonly filesystem: readonly string[]; readonly secrets: readonly string[] }
export interface PluginToolDefinition { readonly description: string; readonly parameters: Readonly<Record<string, unknown>>; readonly timeoutMs?: number; execute(input: Record<string, unknown>, context: PluginToolContext): unknown | Promise<unknown> }
export interface PluginToolSchema { readonly description: string; readonly parameters: Readonly<Record<string, unknown>>; readonly timeoutMs?: number }
export interface PluginCommand { readonly handler: SlashHandler; readonly options: SlashPluginOptions }
export interface PluginLlmProviderOptions { readonly apiKey?: string; readonly baseUrl?: string; readonly fetchImplementation?: FetchImplementation; readonly promptCaching?: boolean; readonly responsesApi?: boolean }
export interface PluginLlmProviderRequest { readonly model: string; readonly options: PluginLlmProviderOptions; readonly overrides: ProviderOverrides; readonly providerName: string; readonly requestedModel: string }
export interface PluginLlmProviderFactory { createClient(request: PluginLlmProviderRequest): LlmClient }
export interface PluginLlmProviderRegistry { getProvider(name: string): PluginLlmProviderFactory | undefined }
export interface PluginMeta { readonly author?: string; readonly dependencies?: readonly string[]; readonly description?: string; readonly name: string; readonly pluginType?: PluginType; readonly version?: string; readonly versionConstraints?: Readonly<Record<string, string>>; readonly permissions?: PluginPermissions }
export interface RegisteredPlugin { readonly sourcePath?: string; readonly channels: Map<string, unknown>; readonly commands: Map<string, PluginCommand>; readonly hooks: Map<string, HookCallback>; readonly meta: RequiredPluginMeta; provider: PluginLlmProviderFactory | undefined; readonly tools: Map<string, PluginTool> }
export interface PluginInventoryEntry { readonly name: string; readonly description: string; readonly version: string; readonly source: { readonly kind: 'module'; readonly path: string } | { readonly kind: 'host-registration' }; readonly tools: readonly string[]; readonly hooks: readonly string[]; readonly channels: readonly string[]; readonly providers: readonly string[]; readonly dependencies: readonly string[]; readonly commands: readonly string[]; readonly toolDescriptions: Readonly<Record<string, string>>; readonly permissions: NormalizedPluginPermissions }
export interface XerxesPluginModule { readonly register?: (registry: PluginRegistry) => void | Promise<void> }
export interface PluginDiscoveryOptions { readonly allowedModules?: readonly string[] }

interface RequiredPluginMeta { readonly author: string; readonly dependencies: readonly string[]; readonly description: string; readonly name: string; readonly pluginType: PluginType; readonly version: string; readonly versionConstraints: Readonly<Record<string, string>>; readonly permissions: NormalizedPluginPermissions }
interface OwnedEntry<T> { readonly owner: string; readonly value: T }
type OwnedMap<T> = Map<string, OwnedEntry<T>>
interface RegistrationSnapshot { readonly channels: ReadonlySet<string>; readonly commands: ReadonlySet<string>; readonly hooks: ReadonlyMap<string, number>; readonly plugins: ReadonlySet<string>; readonly providers: ReadonlySet<string>; readonly tools: ReadonlySet<string> }

export const PLUGIN_SECRET_NAME = /^[A-Z][A-Z0-9_]{0,63}$/
const PLUGIN_ENV_NAME = /^[A-Za-z_][A-Za-z0-9_]{0,127}$/, PLUGIN_HOST_NAME = /^(?:\*\.)?[a-z0-9](?:[a-z0-9-]{0,62})(?:\.[a-z0-9](?:[a-z0-9-]{0,62}))*$/
const PLUGIN_COMMAND_TOKEN = /^[a-z0-9][a-z0-9_-]*$/, MAX_PERMISSION_ENTRIES = 64, MAX_TOOL_TIMEOUT_MS = 3_600_000, MAX_TOOL_DESCRIPTION = 1_024
const EMPTY_PERMS: NormalizedPluginPermissions = Object.freeze({ network: Object.freeze([]), env: Object.freeze([]), filesystem: Object.freeze([]), secrets: Object.freeze([]) })
const TOOL_SCHEMAS = new WeakMap<PluginTool, PluginToolSchema>()

const PERMISSION_RULES: ReadonlyArray<readonly [keyof NormalizedPluginPermissions, (e: string) => string | undefined]> = [
  ['network', e => (PLUGIN_HOST_NAME.test(e.toLowerCase()) ? undefined : `'${e}' is not a hostname (no scheme, port or path; '*.example.com' admits subdomains)`)],
  ['env', e => (PLUGIN_ENV_NAME.test(e) ? undefined : `'${e}' is not an environment variable name`)],
  ['filesystem', e => (e.startsWith('/') || /^[A-Za-z]:[\\/]/.test(e) ? undefined : `'${e}' must be an absolute path prefix`)],
  ['secrets', e => (PLUGIN_SECRET_NAME.test(e) ? undefined : `'${e}' must be UPPER_SNAKE_CASE (A-Z, 0-9, _; at most 64 characters)`)],
]

/** Validate a declared permissions object at the registration boundary. */
export function normalizePluginPermissions(value: unknown, plugin: string): NormalizedPluginPermissions {
  if (value === undefined || value === null) return EMPTY_PERMS
  if (!isRecord(value)) throw new TypeError(`Plugin '${plugin}' permissions must be an object`)
  for (const key of Object.keys(value)) {
    if (!PERMISSION_RULES.some(([k]) => k === key)) throw new TypeError(`Plugin '${plugin}' permissions has unknown key '${key}' (use network, env, filesystem or secrets)`)
  }
  const out: Record<string, readonly string[]> = {}
  for (const [key, check] of PERMISSION_RULES) {
    const raw = value[key]
    if (raw === undefined) { out[key] = Object.freeze([]); continue }
    if (!Array.isArray(raw) || raw.length > MAX_PERMISSION_ENTRIES) throw new TypeError(`Plugin '${plugin}' permissions.${key} must be an array of at most ${MAX_PERMISSION_ENTRIES} strings`)
    const entries: string[] = []
    for (const entry of raw) {
      if (typeof entry !== 'string') throw new TypeError(`Plugin '${plugin}' permissions.${key} must contain only strings`)
      const problem = check(entry)
      if (problem) throw new TypeError(`Plugin '${plugin}' permissions.${key}: ${problem}`)
      const norm = key === 'network' ? entry.toLowerCase() : entry
      if (!entries.includes(norm)) entries.push(norm)
    }
    out[key] = Object.freeze(entries)
  }
  return Object.freeze(out as unknown as NormalizedPluginPermissions)
}

export const pluginToolSchema = (tool: PluginTool | undefined): PluginToolSchema | undefined => (tool ? TOOL_SCHEMAS.get(tool) : undefined)
export const isPluginLlmProviderFactory = (value: unknown): value is PluginLlmProviderFactory =>
  typeof value === 'object' && value !== null && typeof (value as { createClient?: unknown }).createClient === 'function'

export class PluginConflictError extends Error {
  constructor(readonly resource: string, readonly existing: string) {
    super(`Plugin '${resource}' conflicts with existing plugin '${existing}'`); this.name = 'PluginConflictError'
  }
}

function pluginToolCallable(name: string, value: PluginTool | PluginToolDefinition): PluginTool {
  if (typeof value === 'function') return value
  if (!value || typeof value !== 'object') throw new TypeError(`Plugin tool '${name}' must be a function or { description, parameters, execute }`)
  const description = typeof value.description === 'string' ? value.description.trim() : ''
  if (!description || description.length > MAX_TOOL_DESCRIPTION) throw new TypeError(`Plugin tool '${name}' needs a description of 1–${MAX_TOOL_DESCRIPTION} characters`)
  if (typeof value.execute !== 'function') throw new TypeError(`Plugin tool '${name}' must define execute(input, context)`)
  const raw = value.parameters as unknown
  if (!isRecord(raw) || raw.type !== 'object') throw new TypeError(`Plugin tool '${name}' parameters must be a JSON schema with type "object"`)
  let parameters: Readonly<Record<string, unknown>>
  try { parameters = JSON.parse(JSON.stringify(raw)) as Record<string, unknown> } catch { throw new TypeError(`Plugin tool '${name}' parameters must be JSON-serializable`) }
  const timeoutMs = value.timeoutMs as unknown
  if (timeoutMs !== undefined && (typeof timeoutMs !== 'number' || !Number.isInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > MAX_TOOL_TIMEOUT_MS)) {
    throw new TypeError(`Plugin tool '${name}' timeoutMs must be an integer from 1 to ${MAX_TOOL_TIMEOUT_MS}`)
  }
  const tool: PluginTool = (input, ctx) => value.execute(isRecord(input) ? input : {}, isRecord(ctx) ? ctx as PluginToolContext : {})
  TOOL_SCHEMAS.set(tool, Object.freeze({ description, parameters: Object.freeze(parameters), ...(timeoutMs === undefined ? {} : { timeoutMs }) }))
  return tool
}

const mapEntries = <T>(map: OwnedMap<T>): Record<string, T> => Object.fromEntries([...map].map(([k, v]) => [k, v.value]))
const deleteOwned = <T>(map: OwnedMap<T>, owner: string): void => { for (const [k, e] of map) if (e.owner === owner) map.delete(k) }
const copyMap = <T>(dst: OwnedMap<T>, src: OwnedMap<T>): void => { for (const [k, v] of src) dst.set(k, v) }
const deltaEntries = <T>(dst: OwnedMap<T>, src: OwnedMap<T>, before: ReadonlySet<string>, prefix: string): Array<[string, OwnedEntry<T>]> => {
  const added = [...src].filter(([k]) => !before.has(k))
  for (const [k] of added) { const ex = dst.get(k); if (ex) throw new PluginConflictError(`${prefix}:${k}`, ex.owner) }
  return added
}

/** Owns plugin capability indexes and validates dependency-compatible load order. */
export class PluginRegistry {
  private readonly channels: OwnedMap<unknown> = new Map()
  private readonly commands: OwnedMap<PluginCommand> = new Map()
  private readonly hooks = new Map<string, Array<{ readonly callback: HookCallback; readonly owner: string }>>()
  private readonly plugins = new Map<string, RegisteredPlugin>()
  private readonly providers: OwnedMap<PluginLlmProviderFactory> = new Map()
  private readonly tools: OwnedMap<PluginTool> = new Map()
  private readonly failures: string[] = []
  private readonly loadedModules = new Set<string>()
  private discoveryQueue: Promise<void> = Promise.resolve()
  private registrationClosed = false
  private committedRegistry: PluginRegistry | undefined
  private activeDiscovery: { readonly names: Set<string>; readonly path: string } | undefined

  private get target(): PluginRegistry { return this.committedRegistry ?? this }
  get pluginNames(): string[] { return [...this.target.plugins.keys()] }
  get loadErrors(): readonly string[] { return [...this.target.failures] }

  inventory(): PluginInventoryEntry[] {
    const reg = this.target
    return [...reg.plugins.values()].map(p => ({
      name: p.meta.name, description: p.meta.description, version: p.meta.version,
      source: p.sourcePath ? { kind: 'module' as const, path: p.sourcePath } : { kind: 'host-registration' as const },
      tools: [...p.tools.keys()], hooks: [...p.hooks.keys()], channels: [...p.channels.keys()],
      providers: [...reg.providers].filter(([, e]) => e.owner === p.meta.name).map(([n]) => n),
      dependencies: [...p.meta.dependencies], commands: [...p.commands.keys()],
      toolDescriptions: Object.fromEntries([...p.tools].flatMap(([n, t]) => { const s = TOOL_SCHEMAS.get(t); return s ? [[n, s.description]] : [] })),
      permissions: p.meta.permissions,
    }))
  }

  async discover(directory: string, options: PluginDiscoveryOptions = {}): Promise<string[]> {
    this.assertOpen()
    if (this.activeDiscovery) throw new Error('Nested plugin discovery during registration is unsupported')
    const op = this.discoveryQueue.then(() => this.discoverPass(directory, options), () => this.discoverPass(directory, options))
    this.discoveryQueue = op.then(() => undefined, () => undefined)
    return op
  }

  private async discoverPass(directory: string, options: PluginDiscoveryOptions): Promise<string[]> {
    try { await stat(directory) } catch { return [] }
    if (isWorldWritable(directory)) { console.warn(`Plugin discovery skipped: directory is world-writable: ${directory}`); return [] }
    const allowed = options.allowedModules === undefined ? undefined : new Set(options.allowedModules.map(e => resolve(directory, e)))
    const entries = (await readdir(directory, { withFileTypes: true })).sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))
    const discovered: string[] = []
    for (const entry of entries) {
      if (!entry.isFile() || entry.name.startsWith('_') || !/\.(?:[cm]?js|ts)$/.test(entry.name)) continue
      const path = join(directory, entry.name)
      if (allowed && !allowed.has(resolve(path))) { console.warn(`Plugin discovery skipped module without explicit host opt-in: ${path}`); continue }
      if (isWorldWritable(path)) { console.warn(`Plugin discovery skipped: module is world-writable: ${path}`); continue }
      const href = pathToFileURL(path).href
      if (this.loadedModules.has(href)) continue
      let staged: PluginRegistry | undefined
      try {
        const mod = await import(href) as XerxesPluginModule
        staged = this.stage(path)
        const snap = staged.snapshot()
        await mod.register?.(staged)
        staged.registrationClosed = true
        discovered.push(...this.commit(staged, snap))
        staged.committedRegistry = this; staged.closeStage()
        this.loadedModules.add(href)
      } catch (error) {
        staged?.closeStage()
        const msg = `${path}: ${errorMessage(error)}`
        this.failures.push(msg); console.error(`Plugin discovery failed: ${msg}`)
      }
    }
    return discovered
  }

  registerFromModule(path: string, register: (registry: PluginRegistry) => void): string[] {
    this.assertOpen()
    if (this.activeDiscovery) throw new Error('Nested plugin registration is unsupported')
    const staged = this.stage(path)
    try {
      const snap = staged.snapshot()
      register(staged)
      staged.registrationClosed = true
      const added = this.commit(staged, snap)
      staged.committedRegistry = this
      return added
    } finally { staged.closeStage() }
  }

  getAllChannels(): Record<string, unknown> { return mapEntries(this.target.channels) }
  getAllCommands(): Record<string, PluginCommand> { return mapEntries(this.target.commands) }
  getAllTools(): Record<string, PluginTool> { return mapEntries(this.target.tools) }
  toolOwner(name: string): string | undefined { return this.target.tools.get(name)?.owner }
  getChannel(name: string): unknown | undefined { return this.target.channels.get(name)?.value }
  getHooks(name: string): HookCallback[] { return (this.target.hooks.get(name) ?? []).map(e => e.callback) }
  getPlugin(name: string): RegisteredPlugin | undefined { return this.target.plugins.get(name) }
  getProvider(name: string): PluginLlmProviderFactory | undefined { return this.target.providers.get(name)?.value }
  getTool(name: string): PluginTool | undefined { return this.target.tools.get(name)?.value }

  getLoadOrder(): string[] {
    const graph: Record<string, string[]> = {}
    for (const [name, p] of this.target.plugins) {
      const deps = p.meta.dependencies.map(parseDependency).map(s => s.name)
      for (const dep of Object.keys(p.meta.versionConstraints)) if (!deps.includes(dep)) deps.push(dep)
      graph[name] = deps
    }
    return new DependencyResolver().topologicalSort(graph)
  }

  registerPlugin(meta: PluginMeta): RegisteredPlugin {
    this.assertOpen()
    if (this.plugins.has(meta.name)) throw new PluginConflictError(meta.name, meta.name)
    this.activeDiscovery?.names.add(meta.name)
    const plugin: RegisteredPlugin = {
      ...(this.activeDiscovery ? { sourcePath: resolve(this.activeDiscovery.path) } : {}),
      meta: normalizeMeta(meta), tools: new Map(), hooks: new Map(), channels: new Map(), commands: new Map(), provider: undefined,
    }
    this.plugins.set(meta.name, plugin)
    return plugin
  }

  registerChannel(name: string, channel: unknown, meta?: PluginMeta, pluginName?: string): void {
    const owner = this.registerUnique(this.channels, `channel:${name}`, name, channel, meta, pluginName)
    this.plugins.get(owner)?.channels.set(name, channel)
  }

  registerHook(name: HookPoint | string, callback: HookCallback, meta?: PluginMeta, pluginName?: string): void {
    this.assertOpen()
    const owner = this.resolveOwner(meta, pluginName), values = this.hooks.get(name) ?? []
    values.push({ callback, owner }); this.hooks.set(name, values)
    this.plugins.get(owner)?.hooks.set(name, callback)
  }

  registerProvider(name: string, provider: PluginLlmProviderFactory, meta?: PluginMeta, pluginName?: string): void {
    if (!isPluginLlmProviderFactory(provider)) throw new TypeError(`Provider '${name}' must expose createClient(request)`)
    const owner = this.registerUnique(this.providers, `provider:${name}`, name, provider, meta, pluginName)
    const plugin = this.plugins.get(owner); if (plugin) plugin.provider = provider
  }

  registerTool(name: string, tool: PluginTool | PluginToolDefinition, meta?: PluginMeta, pluginName?: string): void {
    this.assertOpen()
    const callable = pluginToolCallable(name, tool)
    const owner = this.registerUnique(this.tools, `tool:${name}`, name, callable, meta, pluginName)
    this.plugins.get(owner)?.tools.set(name, callable)
  }

  registerCommand(name: string, handler: SlashHandler, options: SlashPluginOptions = {}, meta?: PluginMeta, pluginName?: string): void {
    this.assertOpen()
    if (typeof handler !== 'function') throw new TypeError(`Plugin command '${name}' handler must be a function`)
    const token = typeof name === 'string' ? name.trim().replace(/^\/+/, '').toLowerCase() : ''
    if (!PLUGIN_COMMAND_TOKEN.test(token)) throw new TypeError('Plugin command names may contain only letters, numbers, hyphens, or underscores')
    const command: PluginCommand = Object.freeze({ handler, options: Object.freeze({ ...options }) })
    const owner = this.registerUnique(this.commands, `command:${token}`, token, command, meta, pluginName)
    this.plugins.get(owner)?.commands.set(token, command)
  }

  unregisterPlugin(name: string): void {
    this.assertOpen()
    const disc = this.activeDiscovery
    if (disc && this.plugins.has(name) && !disc.names.has(name)) throw new Error(`Plugin module ${disc.path} cannot unregister existing plugin '${name}' during registration`)
    if (!this.plugins.delete(name)) return
    deleteOwned(this.tools, name); deleteOwned(this.providers, name); deleteOwned(this.channels, name); deleteOwned(this.commands, name)
    for (const [hook, entries] of this.hooks) {
      const kept = entries.filter(e => e.owner !== name)
      kept.length ? this.hooks.set(hook, kept) : this.hooks.delete(hook)
    }
  }

  validateDependencies(): string[] {
    const reg = this.target, resolver = new DependencyResolver(), errors: string[] = []
    const available = Object.fromEntries([...reg.plugins].map(([n, p]) => [n, p.meta.version]))
    for (const [name, p] of reg.plugins) {
      const reqs = [...p.meta.dependencies.map(parseDependency), ...Object.entries(p.meta.versionConstraints).map(([d, c]) => parseDependency(`${d}${c}`))]
      const res = resolver.resolve(available, reqs)
      errors.push(...res.missing.map(d => `Plugin '${name}' requires missing dependency '${d}'`), ...res.conflicts.map(c => `Plugin '${name}' has version conflict: ${c}`))
    }
    return errors
  }

  versionConflicts(name: string, version: string): string[] {
    const conflicts: string[] = []
    for (const [pluginName, p] of this.target.plugins) {
      const specs = [...p.meta.dependencies.map(parseDependency).filter(s => s.name === name), ...Object.entries(p.meta.versionConstraints).filter(([d]) => d === name).map(([d, c]) => ({ name: d, versionConstraint: c }))]
      for (const s of specs) {
        if (s.versionConstraint && !new VersionConstraint(s.versionConstraint).satisfies(version)) {
          conflicts.push(`Plugin '${pluginName}' requires ${name}${s.versionConstraint}, but version ${version} would be registered`)
        }
      }
    }
    return conflicts
  }

  private registerUnique<T>(index: OwnedMap<T>, resource: string, name: string, value: T, meta?: PluginMeta, pluginName?: string): string {
    this.assertOpen()
    const owner = this.resolveOwner(meta, pluginName), existing = index.get(name)
    if (existing) throw new PluginConflictError(resource, existing.owner)
    index.set(name, { value, owner })
    return owner
  }

  private snapshot(): RegistrationSnapshot {
    return { plugins: new Set(this.plugins.keys()), tools: new Set(this.tools.keys()), providers: new Set(this.providers.keys()), channels: new Set(this.channels.keys()), commands: new Set(this.commands.keys()), hooks: new Map([...this.hooks].map(([k, v]) => [k, v.length])) }
  }

  private closeStage(): void {
    this.registrationClosed = true; this.activeDiscovery = undefined
    this.plugins.clear(); this.tools.clear(); this.providers.clear(); this.channels.clear(); this.commands.clear(); this.hooks.clear()
  }

  private assertOpen(): void { if (this.registrationClosed) throw new Error('Plugin registration is closed; capabilities must be registered before register() settles') }

  private stage(path: string): PluginRegistry {
    const s = new PluginRegistry()
    for (const [name, p] of this.plugins) s.plugins.set(name, { ...p, meta: normalizeMeta(p.meta), tools: new Map(p.tools), hooks: new Map(p.hooks), channels: new Map(p.channels), commands: new Map(p.commands) })
    copyMap(s.tools, this.tools); copyMap(s.providers, this.providers); copyMap(s.channels, this.channels); copyMap(s.commands, this.commands)
    for (const [k, v] of this.hooks) s.hooks.set(k, [...v])
    s.activeDiscovery = { names: new Set(), path }
    return s
  }

  private commit(stage: PluginRegistry, before: RegistrationSnapshot): string[] {
    const plugins = [...stage.plugins].filter(([k]) => !before.plugins.has(k))
    for (const [name] of plugins) if (this.plugins.has(name)) throw new PluginConflictError(name, name)
    const commands = deltaEntries(this.commands, stage.commands, before.commands, 'command')
    const tools = deltaEntries(this.tools, stage.tools, before.tools, 'tool')
    const providers = deltaEntries(this.providers, stage.providers, before.providers, 'provider')
    const channels = deltaEntries(this.channels, stage.channels, before.channels, 'channel')
    for (const [k, v] of plugins) this.plugins.set(k, v)
    for (const [k, v] of tools) this.tools.set(k, v)
    for (const [k, v] of providers) this.providers.set(k, v)
    for (const [k, v] of channels) this.channels.set(k, v)
    for (const [k, v] of commands) this.commands.set(k, v)
    for (const [name, entries] of stage.hooks) {
      const added = entries.slice(before.hooks.get(name) ?? 0)
      if (added.length) this.hooks.set(name, [...(this.hooks.get(name) ?? []), ...added])
    }
    return plugins.map(([name]) => name)
  }

  private resolveOwner(meta: PluginMeta | undefined, explicitOwner: string | undefined): string {
    if (meta && !this.plugins.has(meta.name)) this.registerPlugin(meta)
    let owner = explicitOwner ?? meta?.name ?? '__standalone__'
    const disc = this.activeDiscovery
    if (disc && owner !== '__standalone__' && !disc.names.has(owner)) {
      const rebound = disc.names.size === 1 ? [...disc.names][0]! : '__standalone__'
      console.warn(`Plugin module ${disc.path} cannot register under foreign plugin '${owner}'; attributing to '${rebound}' instead`)
      owner = rebound
    }
    return owner
  }
}

/** Fail-closed POSIX world-writable check; returns false on Windows where POSIX mode bits are synthetic. */
export function isWorldWritable(path: string, platform: NodeJS.Platform = process.platform): boolean {
  if (isWindows(platform)) return false
  try { return (statSync(path).mode & 0o002) !== 0 } catch { return true }
}

function normalizeMeta(meta: PluginMeta): RequiredPluginMeta {
  return {
    name: meta.name, version: meta.version ?? '0.1.0', pluginType: meta.pluginType ?? PluginType.TOOL,
    description: meta.description ?? '', author: meta.author ?? '', dependencies: [...(meta.dependencies ?? [])],
    versionConstraints: { ...(meta.versionConstraints ?? {}) }, permissions: normalizePluginPermissions(meta.permissions, meta.name),
  }
}
