// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { readFile, realpath, stat } from 'node:fs/promises'
import { dirname, sep } from 'node:path'

import { resolveCommand } from '../bridge/commands.js'
import { errorMessage, isRecord } from '../core/parse.js'
import type { ToolRegistry } from '../executors/toolRegistry.js'
import { PluginProcess, type PluginInvokeOptions } from './pluginHost.js'
import type { PluginSecretStore } from './pluginSecrets.js'
import {
  isWorldWritable, normalizePluginPermissions, PluginRegistry, pluginToolSchema, PluginType,
  type PluginInventoryEntry, type PluginMeta, type PluginPermissions, type PluginTool, type PluginToolContext, type PluginToolDefinition,
} from './plugins.js'
import type { SlashPluginOptions } from './slashPlugins.js'

export type ManagedPluginInventoryEntry = PluginInventoryEntry & {
  readonly enabled: boolean; readonly module: string; readonly loadError?: string; readonly stale?: boolean
  readonly temporary?: boolean; readonly usage: Readonly<Record<string, PluginToolUsage>>; readonly running: boolean
  readonly scope: 'installed' | 'project'; readonly trusted?: boolean
}
export interface PluginModuleView { readonly path: string; readonly enabled: boolean; readonly names: readonly string[]; readonly registry: PluginRegistry; readonly runtime?: PluginModuleRuntime; readonly error?: string; readonly stale?: boolean; readonly temporary?: boolean }
export interface PluginToolServices { readonly usage: PluginUsageLedger; readonly secrets?: PluginSecretStore }
export interface LivePluginTool { readonly tool: PluginTool; readonly registry: PluginRegistry }
export type PluginInvoke = (kind: 'call' | 'command', payload: Readonly<Record<string, unknown>>, options: PluginInvokeOptions) => Promise<unknown>
export interface PluginToolUsage { readonly calls: number; readonly failures: number; readonly totalMs: number; readonly meanMs: number; readonly lastError?: string; readonly lastUsedAt?: string }
export interface LoadedPluginModule { readonly registry: PluginRegistry; readonly runtime: PluginModuleRuntime; readonly files: readonly string[] }
export interface PluginModuleLoadOptions { readonly environment?: Readonly<Record<string, string | undefined>>; readonly executable?: string; readonly loadTimeoutMs?: number }
interface RuntimeSpec { readonly path: string; readonly folders: readonly string[]; readonly env: Readonly<Record<string, string>>; readonly digest: string; readonly signature: string; readonly executable?: string; readonly loadTimeoutMs?: number }

export const DEFAULT_PLUGIN_CALL_TIMEOUT_MS = 60_000
const MAX_LAST_ERROR_CHARS = 300, MAX_USAGE_ENTRIES = 1_024, EMPTY_PERMISSIONS = normalizePluginPermissions(undefined, '')

export const statSig = (s: { mtimeMs: number; ctimeMs: number; size: number; ino: number }): string => `${s.mtimeMs}:${s.ctimeMs}:${s.size}:${s.ino}`

export function publishWeakRegistries(refs: WeakRef<ToolRegistry>[], populate: (tools: ToolRegistry) => void): void {
  for (let i = refs.length - 1; i >= 0; i -= 1) { const t = refs[i]!.deref(); t ? populate(t) : refs.splice(i, 1) }
}

/** Inventory rows for one module: its registered plugins, or a stub per name when nothing is loaded. */
export function moduleInventory(item: PluginModuleView, scope: 'installed' | 'project', usage: PluginUsageLedger, trusted?: boolean, disabledDescription = 'Disabled module'): ManagedPluginInventoryEntry[] {
  const running = item.runtime?.running === true, extra = scope === 'project' && trusted !== undefined ? { trusted } : {}, inv = item.registry.inventory()
  if (inv.length) {
    return inv.map(p => ({ ...p, enabled: item.enabled, module: item.path, usage: usage.forTools(p.tools), running, scope, ...(item.stale ? { stale: true } : {}), ...(item.temporary ? { temporary: true } : {}), ...extra }))
  }
  return item.names.map(name => ({
    name, version: '', description: item.error ? `Failed to load: ${item.error}` : disabledDescription,
    source: { kind: 'module' as const, path: item.path },
    tools: [], hooks: [], channels: [], providers: [], dependencies: [], commands: [], toolDescriptions: {},
    permissions: EMPTY_PERMISSIONS, enabled: false, module: item.path, usage: {}, running: false, scope,
    ...(item.error ? { loadError: item.error } : {}), ...extra,
  }))
}

/** Register one plugin tool as `plugin_<name>` with live reload resolution, secrets, and usage tracking. */
export function publishPluginTool(
  tools: ToolRegistry, registry: PluginRegistry, name: string, callback: PluginTool,
  live: () => Promise<LivePluginTool>, services: PluginToolServices, origin = 'plugin',
): string {
  const toolName = `plugin_${name}`
  if (!/^[a-zA-Z0-9_-]{1,64}$/.test(toolName)) throw new Error(`Invalid plugin tool name: ${name}`)
  const owner = registry.toolOwner(name), meta = owner ? registry.getPlugin(owner)?.meta : undefined
  const from = meta ? `${origin} ${meta.name}` : `a native ${origin}`, schema = pluginToolSchema(callback)
  const definition = schema
    ? { type: 'function' as const, function: { name: toolName, description: `${schema.description} (from ${from})`, parameters: schema.parameters } }
    : { type: 'function' as const, function: { name: toolName, description: [meta?.description, `Positional tool ${name} from ${from}: pass the arguments it expects, in order, as {"args": [...]}.`].filter(Boolean).join(' — '), parameters: { type: 'object', properties: { args: { type: 'array', items: {} } }, required: ['args'], additionalProperties: false } } }
  tools.register(definition, async (inputs, context, signal) => {
    const current = await live(), started = performance.now()
    try {
      let value: unknown
      if (pluginToolSchema(current.tool)) {
        const curOwner = current.registry.toolOwner(name)
        const declared = curOwner ? current.registry.getPlugin(curOwner)?.meta.permissions.secrets ?? [] : []
        const secrets = curOwner && declared.length && services.secrets ? await services.secrets.values(curOwner, declared) : undefined
        value = await current.tool(inputs, { ...(signal ? { signal } : {}), ...(context.sessionId ? { sessionId: context.sessionId } : {}), ...(context.agentId ? { agentId: context.agentId } : {}), ...(secrets ? { secrets } : {}) } satisfies PluginToolContext)
      } else {
        if (!Array.isArray(inputs.args)) throw new Error('args must be an array')
        value = await current.tool(...inputs.args)
      }
      services.usage.record(name, performance.now() - started)
      return value
    } catch (error) { services.usage.record(name, performance.now() - started, error); throw error }
  }, 'default', { defer: false })
  return toolName
}

/** Counts calls, failures, and timing per plugin tool in memory (bounded). */
export class PluginUsageLedger {
  private readonly stats = new Map<string, { calls: number; failures: number; totalMs: number; lastError?: string; lastUsedAt?: number }>()
  constructor(private readonly now: () => number = Date.now) {}

  record(tool: string, durationMs: number, error?: unknown): void {
    const entry = this.stats.get(tool) ?? { calls: 0, failures: 0, totalMs: 0 }
    entry.calls += 1; entry.totalMs += Math.max(0, Math.round(durationMs)); entry.lastUsedAt = this.now()
    if (error !== undefined) {
      entry.failures += 1
      const t = errorMessage(error)
      entry.lastError = t.length > MAX_LAST_ERROR_CHARS ? `${t.slice(0, MAX_LAST_ERROR_CHARS - 1)}…` : t
    }
    this.stats.delete(tool); this.stats.set(tool, entry)
    if (this.stats.size > MAX_USAGE_ENTRIES) this.stats.delete(this.stats.keys().next().value!)
  }

  get(tool: string): PluginToolUsage {
    const e = this.stats.get(tool)
    if (!e) return { calls: 0, failures: 0, totalMs: 0, meanMs: 0 }
    return { calls: e.calls, failures: e.failures, totalMs: e.totalMs, meanMs: e.calls ? Math.round(e.totalMs / e.calls) : 0, ...(e.lastError === undefined ? {} : { lastError: e.lastError }), ...(e.lastUsedAt === undefined ? {} : { lastUsedAt: new Date(e.lastUsedAt).toISOString() }) }
  }

  forTools(tools: readonly string[]): Record<string, PluginToolUsage> { return Object.fromEntries(tools.map(t => [t, this.get(t)])) }
}

/** Live child-process supervisor for one loaded plugin module with tamper-checked respawns. */
export class PluginModuleRuntime {
  private starting: Promise<PluginProcess> | undefined
  private generation = 0
  constructor(private readonly spec: RuntimeSpec, private current: PluginProcess | undefined) {}

  get path(): string { return this.spec.path }
  get running(): boolean { return this.current?.alive === true }

  async invoke(kind: 'call' | 'command', payload: Readonly<Record<string, unknown>>, options: PluginInvokeOptions): Promise<unknown> {
    return (await this.process()).invoke(kind, payload, options)
  }

  terminate(): void { this.generation += 1; this.current?.terminate(); this.current = undefined }

  private process(): Promise<PluginProcess> {
    if (this.current?.alive) return Promise.resolve(this.current)
    return (this.starting ??= this.respawn().finally(() => { this.starting = undefined }))
  }

  private async respawn(): Promise<PluginProcess> {
    const gen = this.generation
    const child = new PluginProcess({ path: this.spec.path, folders: this.spec.folders, env: this.spec.env, ...(this.spec.executable ? { executable: this.spec.executable } : {}), ...(this.spec.loadTimeoutMs ? { loadTimeoutMs: this.spec.loadTimeoutMs } : {}) })
    try {
      const loaded = await child.load(), files = await loadedFiles(this.spec.path, loaded.files)
      if (JSON.stringify(loaded.calls) !== this.spec.signature || await filesDigest(files) !== this.spec.digest) {
        throw new Error('the plugin source changed since it was loaded; run /plugins reload <name> to load the new code')
      }
      if (gen !== this.generation) throw new Error('the plugin was stopped')
    } catch (error) { child.terminate(); throw new Error(`Could not restart the plugin process: ${errorMessage(error)}`) }
    return (this.current = child)
  }
}

/** Load one plugin module in an isolated child process and rebuild its registry proxy. */
export async function loadPluginModule(path: string, options: PluginModuleLoadOptions = {}): Promise<LoadedPluginModule> {
  if (!/\.(?:[cm]?js|ts)$/.test(path) || !(await stat(path)).isFile()) throw new Error('Install expects a local native .ts/.js module exporting register(registry)')
  if (isWorldWritable(dirname(path)) || isWorldWritable(path)) throw new Error('The plugin module or its folder is world-writable; refusing to run it')
  const folders = [...new Set([dirname(path), dirname(await realpath(path))])].map(f => (f.endsWith(sep) ? f : f + sep))
  const exec = { ...(options.executable ? { executable: options.executable } : {}), ...(options.loadTimeoutMs ? { loadTimeoutMs: options.loadTimeoutMs } : {}) }
  const holder: { runtime?: PluginModuleRuntime } = {}
  const invoke: PluginInvoke = (kind, payload, opts) => (holder.runtime ? holder.runtime.invoke(kind, payload, opts) : Promise.reject(new Error('Plugin is not running')))
  let child = new PluginProcess({ path, folders, ...exec })
  try {
    let loaded = await child.load()
    const registry = new PluginRegistry()
    replayRegistration(registry, path, loaded.calls, invoke)
    validateManagedRegistry(registry)
    const env: Record<string, string> = {}, source = options.environment ?? process.env
    for (const p of registry.inventory()) for (const n of p.permissions.env) { const v = source[n]; if (typeof v === 'string') env[n] = v }
    if (Object.keys(env).length) {
      child.terminate('was restarted with its declared environment')
      child = new PluginProcess({ path, folders, env, ...exec })
      const second = await child.load()
      if (JSON.stringify(second.calls) !== JSON.stringify(loaded.calls)) {
        throw new Error('The plugin registered different capabilities once given its declared environment; register() must not depend on environment variables')
      }
      loaded = second
    }
    const files = await loadedFiles(path, loaded.files)
    holder.runtime = new PluginModuleRuntime({ path, folders, env, digest: await filesDigest(files), signature: JSON.stringify(loaded.calls), ...exec }, child)
    return { registry, runtime: holder.runtime, files }
  } catch (error) { child.terminate(); throw error }
}

/** Validate capability, naming, and dependency rules for every managed or project plugin. */
export function validateManagedRegistry(registry: PluginRegistry): void {
  const inv = registry.inventory()
  if (!inv.length) throw new Error('Module did not register a plugin')
  if (inv.flatMap(p => p.tools).some(n => !/^[a-zA-Z0-9_-]{1,57}$/.test(n))) throw new Error('Plugin tool names must use at most 57 letters, numbers, underscores or hyphens')
  if (inv.some(p => p.hooks.length || p.providers.length || p.channels.length)) throw new Error('Managed installation supports tool and slash-command plugins. Provider, hook, and channel plugins require an embedding host.')
  const builtIn = inv.flatMap(p => p.commands).find(n => resolveCommand(n) !== undefined)
  if (builtIn) throw new Error(`Plugin command /${builtIn} conflicts with a built-in command; rename it`)
  const depErrors = registry.validateDependencies()
  if (depErrors.length) throw new Error(depErrors.join('\n'))
}

const loadedFiles = async (path: string, reported: readonly string[]): Promise<string[]> => [...new Set([await realpath(path), ...reported])].sort()

async function filesDigest(files: readonly string[]): Promise<string> {
  const contents = await Promise.all(files.map(f => readFile(f).catch(() => null)))
  const hash = createHash('sha256')
  for (let i = 0; i < files.length; i += 1) hash.update(files[i]!).update('\0').update(contents[i] ?? '\0missing\0').update('\0')
  return hash.digest('hex')
}

function metaOf(value: unknown): PluginMeta | undefined {
  if (value === undefined || value === null) return undefined
  if (!isRecord(value) || typeof value.name !== 'string' || !value.name.trim()) throw new TypeError('Plugin meta needs a non-empty string name')
  const str = (key: string): string | undefined => { const f = value[key]; if (f !== undefined && typeof f !== 'string') throw new TypeError(`Plugin '${String(value.name)}' meta.${key} must be a string`); return f }
  const deps = value.dependencies, constraints = value.versionConstraints
  if (deps !== undefined && (!Array.isArray(deps) || !deps.every(i => typeof i === 'string'))) throw new TypeError(`Plugin '${value.name}' meta.dependencies must be an array of strings`)
  if (constraints !== undefined && (!isRecord(constraints) || !Object.values(constraints).every(i => typeof i === 'string'))) throw new TypeError(`Plugin '${value.name}' meta.versionConstraints must map names to strings`)
  const pluginType = str('pluginType'), description = str('description'), version = str('version'), author = str('author')
  if (pluginType !== undefined && !(Object.values(PluginType) as string[]).includes(pluginType)) throw new TypeError(`Plugin '${value.name}' meta.pluginType is not a known plugin type`)
  return { name: value.name, ...(description === undefined ? {} : { description }), ...(version === undefined ? {} : { version }), ...(author === undefined ? {} : { author }), ...(pluginType === undefined ? {} : { pluginType: pluginType as PluginType }), ...(deps === undefined ? {} : { dependencies: deps as string[] }), ...(constraints === undefined ? {} : { versionConstraints: constraints as Record<string, string> }), ...(value.permissions === undefined ? {} : { permissions: value.permissions as PluginPermissions }) }
}

function toolEntry(name: string, raw: unknown, invoke: PluginInvoke): PluginTool | PluginToolDefinition {
  if (!isRecord(raw) || raw.kind === 'invalid') return null as unknown as PluginTool
  const label = `Plugin tool ${name}`
  if (raw.kind === 'positional') return (...args: unknown[]) => invoke('call', { name, args }, { timeoutMs: DEFAULT_PLUGIN_CALL_TIMEOUT_MS, label })
  if (raw.parametersError === true) throw new TypeError(`Plugin tool '${name}' parameters must be JSON-serializable`)
  const timeoutMs = raw.timeoutMs
  return {
    description: raw.description as string, parameters: raw.parameters as Record<string, unknown>,
    ...(timeoutMs === undefined || timeoutMs === null ? {} : { timeoutMs: timeoutMs as number }),
    execute: (raw.hasExecute === true
      ? (input: Record<string, unknown>, ctx: PluginToolContext) => invoke('call', { name, input, context: { ...(ctx.sessionId ? { sessionId: ctx.sessionId } : {}), ...(ctx.agentId ? { agentId: ctx.agentId } : {}), ...(ctx.secrets ? { secrets: { ...ctx.secrets } } : {}) } }, { timeoutMs: typeof timeoutMs === 'number' ? timeoutMs : DEFAULT_PLUGIN_CALL_TIMEOUT_MS, label, ...(ctx.signal ? { signal: ctx.signal } : {}) })
      : undefined) as PluginToolDefinition['execute'],
  }
}

function replayRegistration(registry: PluginRegistry, path: string, calls: readonly unknown[], invoke: PluginInvoke): void {
  registry.registerFromModule(path, staged => {
    for (const raw of calls) {
      if (!isRecord(raw)) throw new Error('Malformed plugin registration')
      const meta = metaOf(raw.meta), owner = typeof raw.pluginName === 'string' ? raw.pluginName : undefined, name = typeof raw.name === 'string' ? raw.name : ''
      if (raw.op === 'plugin') { if (!meta) throw new TypeError('registerPlugin needs { name }'); staged.registerPlugin(meta) }
      else if (raw.op === 'tool') staged.registerTool(name, toolEntry(name, raw.tool, invoke), meta, owner)
      else if (raw.op === 'command') {
        if (raw.options !== undefined && raw.options !== null && !isRecord(raw.options)) throw new TypeError(`Plugin command '${name}' options must be an object`)
        const fn = raw.handler === true ? (args: string, ctx: unknown) => invoke('command', { name, args, context: isRecord(ctx) ? { ...ctx } : {} }, { timeoutMs: DEFAULT_PLUGIN_CALL_TIMEOUT_MS, label: `Plugin command /${name}` }) : undefined
        staged.registerCommand(name, fn as never, (raw.options ?? {}) as SlashPluginOptions, meta, owner)
      }
      else if (raw.op === 'hook') staged.registerHook(name, () => undefined, meta, owner)
      else if (raw.op === 'provider') staged.registerProvider(name, { createClient: () => { throw new Error('Provider plugins require an embedding host') } }, meta, owner)
      else if (raw.op === 'channel') staged.registerChannel(name, {}, meta, owner)
      else if (raw.op === 'unregister') staged.unregisterPlugin(name)
      else throw new Error('Malformed plugin registration')
    }
  })
}
