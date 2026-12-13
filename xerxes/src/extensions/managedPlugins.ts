// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { readFile, stat } from 'node:fs/promises'
import { dirname, isAbsolute, join, resolve } from 'node:path'

import { atomicWriteJson, isMissingFileError } from '../core/atomicFs.js'
import { errorMessage, isRecord } from '../core/parse.js'
import type { ToolRegistry } from '../executors/toolRegistry.js'
import { withFileLock } from '../session/daemonTranscript.js'
import {
  loadPluginModule, moduleInventory, publishPluginTool, publishWeakRegistries, PluginUsageLedger, statSig,
  type LivePluginTool, type ManagedPluginInventoryEntry, type PluginModuleLoadOptions, type PluginModuleRuntime, type PluginToolServices,
} from './pluginRuntime.js'
import { PluginSecretStore } from './pluginSecrets.js'
import { exportPluginSources, looksLikeGitSource, PluginSourceCache, renderGitPreview, type GitPluginPreview, type GitRunner } from './pluginShare.js'
import { PluginRegistry, type PluginInventoryEntry, type PluginTool } from './plugins.js'
import { ProjectPlugins } from './projectPlugins.js'
import type { SlashPluginContext, SlashPluginRegistry } from './slashPlugins.js'

export type { ManagedPluginInventoryEntry } from './pluginRuntime.js'
export type ManagedPluginAction = 'install' | 'enable' | 'disable' | 'uninstall' | 'reload'
export const MANAGED_PLUGIN_ACTIONS: readonly ManagedPluginAction[] = Object.freeze(['install', 'enable', 'disable', 'uninstall', 'reload'])
export interface ManagedPluginChangeOptions { readonly temporary?: boolean }
export interface ManagedPluginsOptions { readonly secrets?: PluginSecretStore; readonly usage?: PluginUsageLedger; readonly sourcesDirectory?: string; readonly git?: GitRunner; readonly load?: PluginModuleLoadOptions; readonly projectTrustFile?: string }
export interface PluginSecretStatus { readonly plugin: string; readonly declared: readonly string[]; readonly set: readonly string[] }

interface InstalledModule { path: string; enabled: boolean; names: string[] }
interface LoadedModule extends InstalledModule { registry: PluginRegistry; runtime?: PluginModuleRuntime; fingerprint?: string; error?: string; files?: readonly string[]; stale?: boolean; temporary?: boolean }

const nameKey = (names: readonly string[]): string => names.slice().sort().join('\0')
const hasDupes = (items: readonly string[]): boolean => new Set(items).size !== items.length
const NOT_FOUND = 'Managed plugin not found; use /plugins list and its name or module path'

/** Explicit local module opt-in running each plugin module in its own Bun child process. */
export class ManagedPlugins {
  private modules: LoadedModule[] = []
  private queue: Promise<unknown> = Promise.resolve()
  private synced: { readonly registry: SlashPluginRegistry; readonly names: Set<string> } | undefined
  private manifestCache: { readonly sig: string; readonly items: readonly InstalledModule[] } | undefined
  private readonly registries: WeakRef<ToolRegistry>[] = []
  private readonly published = new WeakMap<ToolRegistry, readonly string[]>()
  private readonly listeners = new Set<() => void>()
  private created: PluginModuleRuntime[] = []
  readonly usage: PluginUsageLedger
  readonly secrets: PluginSecretStore
  readonly sources: PluginSourceCache
  readonly project: ProjectPlugins
  private readonly services: PluginToolServices

  constructor(private readonly manifest: string, private readonly options: ManagedPluginsOptions = {}) {
    const home = dirname(manifest)
    this.usage = options.usage ?? new PluginUsageLedger()
    this.secrets = options.secrets ?? new PluginSecretStore(join(home, 'plugin-secrets.json'))
    this.sources = new PluginSourceCache(options.sourcesDirectory ?? join(home, 'plugins', 'sources'), options.git ? { git: options.git } : {})
    this.services = { usage: this.usage, secrets: this.secrets }
    this.project = new ProjectPlugins({
      trustFile: options.projectTrustFile ?? join(home, 'project-plugin-trust.json'), services: this.services, ...(options.load ? { load: options.load } : {}),
      reservedTools: () => new Set(this.modules.filter(m => m.enabled && !m.error).flatMap(m => Object.keys(m.registry.getAllTools()))),
    })
  }

  onChange(listener: () => void): () => void { this.listeners.add(listener); return () => { this.listeners.delete(listener) } }

  private async readManifest(): Promise<InstalledModule[]> {
    let sig: string
    try { sig = statSig(await stat(this.manifest)) } catch (e) { if (isMissingFileError(e)) { this.manifestCache = undefined; return [] } throw e }
    if (this.manifestCache?.sig === sig) return this.manifestCache.items.map(m => ({ ...m, names: [...m.names] }))
    const raw: unknown = JSON.parse(await readFile(this.manifest, 'utf8'))
    if (!Array.isArray(raw) || raw.length > 100) throw new Error('Invalid managed plugin manifest')
    const parsed = raw.map(item => {
      if (!isRecord(item) || typeof item.path !== 'string' || !isAbsolute(item.path) || resolve(item.path) !== item.path || typeof item.enabled !== 'boolean' || !Array.isArray(item.names) || !item.names.length || !item.names.every((n: unknown) => typeof n === 'string' && n.length > 0)) {
        throw new Error('Invalid managed plugin entry')
      }
      return { path: item.path, enabled: item.enabled, names: item.names as string[] }
    })
    if (hasDupes(parsed.map(m => m.path)) || hasDupes(parsed.flatMap(m => m.names))) throw new Error('Duplicate managed plugin paths or names')
    this.manifestCache = { sig, items: parsed }
    return parsed.map(m => ({ ...m, names: [...m.names] }))
  }

  private async writeManifest(): Promise<void> {
    const saved = this.modules.filter(m => !m.temporary).map(({ path, enabled, names }) => ({ path, enabled, names }))
    await atomicWriteJson(this.manifest, saved, { mode: 0o600 })
    try { this.manifestCache = { sig: statSig(await stat(this.manifest)), items: saved } } catch { this.manifestCache = undefined }
  }

  private async fingerprint(path: string): Promise<string> { return createHash('sha256').update(await readFile(path)).digest('hex') }

  private retire(from: readonly LoadedModule[], to: readonly LoadedModule[]): void {
    const kept = new Set(to.flatMap(m => (m.runtime ? [m.runtime] : [])))
    for (const item of from) if (item.runtime && !kept.has(item.runtime)) item.runtime.terminate()
    for (const rt of this.created) if (!kept.has(rt)) rt.terminate()
    this.created = []
  }

  async load(): Promise<void> {
    const before = this.modules; this.created = []
    try { await this.hydrate() } catch (e) { this.retire([], before); throw e }
    this.retire(before, this.modules); publishWeakRegistries(this.registries, t => this.populate(t))
  }

  private async hydrate(target: { readonly disable?: string; readonly skip?: string } = {}): Promise<void> {
    const hit = (m: InstalledModule, val: string | undefined) => val !== undefined && (m.path === val || m.names.includes(val))
    const loaded: LoadedModule[] = []
    for (const stored of await this.readManifest()) {
      const item = hit(stored, target.disable) ? { ...stored, enabled: false } : stored
      const prev = this.modules.find(e => e.path === item.path)
      const carried = { ...(prev?.fingerprint ? { fingerprint: prev.fingerprint } : {}), ...(prev?.files ? { files: prev.files } : {}) }
      const kept = prev?.runtime && !prev.error ? { runtime: prev.runtime } : {}
      if (!item.enabled || hit(stored, target.skip)) { loaded.push({ ...item, registry: prev?.registry ?? new PluginRegistry(), ...carried, ...kept, ...(item.enabled && prev?.error ? { error: prev.error } : {}) }); continue }
      if (prev?.error) { loaded.push({ ...item, registry: prev.registry, ...carried, error: prev.error }); continue }
      try {
        if (prev?.registry.pluginNames.length && nameKey(prev.registry.pluginNames) === nameKey(item.names)) {
          const cur = await this.fingerprint(item.path).catch(() => undefined)
          loaded.push({ ...item, registry: prev.registry, ...carried, ...kept, ...(prev.fingerprint && cur !== prev.fingerprint ? { stale: true } : {}) }); continue
        }
        const fingerprint = await this.fingerprint(item.path), mod = await this.readModule(item.path)
        if (nameKey(mod.registry.pluginNames) !== nameKey(item.names)) throw new Error('Plugin registration names changed; run /plugins reload to accept the new names')
        loaded.push({ ...item, registry: mod.registry, runtime: mod.runtime, fingerprint, files: mod.files })
      } catch (e) { loaded.push({ ...item, registry: new PluginRegistry(), ...carried, error: errorMessage(e) }) }
    }
    for (const kept of this.modules) if (kept.temporary && !loaded.some(e => e.path === kept.path)) loaded.push(kept)
    this.validate(loaded); this.modules = loaded
  }

  private validate(modules: readonly LoadedModule[]): void {
    if (hasDupes(modules.flatMap(m => m.names))) throw new Error('Plugin name conflicts with another installed module')
    const active = modules.filter(m => m.enabled && !m.error)
    if (hasDupes(active.flatMap(m => Object.keys(m.registry.getAllTools())))) throw new Error('Plugin tool names conflict')
    if (hasDupes(active.flatMap(m => Object.keys(m.registry.getAllCommands())))) throw new Error('Plugin command names conflict with another installed module')
  }

  inventory(): ManagedPluginInventoryEntry[] { return this.modules.flatMap(item => moduleInventory(item, 'installed', this.usage)) }
  private async readModule(path: string) { const mod = await loadPluginModule(path, this.options.load ?? {}); this.created.push(mod.runtime); return mod }
  private find(value: string): LoadedModule | undefined { return this.modules.find(e => e.path === value || e.names.includes(value)) }

  async change(action: ManagedPluginAction, value: string, options: ManagedPluginChangeOptions = {}): Promise<string> {
    const operation = this.queue.then(() => withFileLock(`${this.manifest}.lock`, async () => {
      const previous = [...this.modules]; this.created = []; let message: string
      try {
        await this.hydrate(action === 'disable' ? { disable: value } : action === 'uninstall' || action === 'reload' ? { skip: value } : {})
        if (action === 'install') {
          const path = resolve(value), existing = this.modules.find(m => m.path === path)
          if (existing?.temporary && !options.temporary) {
            const { temporary: _t, ...kept } = existing
            this.modules = this.modules.map(e => (e === existing ? kept : e))
            message = `Kept ${existing.names.join(', ')} permanently: it is saved and loads every time Xerxes starts.`
          } else {
            if (existing) throw new Error('Module is already installed; use enable, disable or reload')
            const { registry, runtime, files } = await this.readModule(path), fingerprint = await this.fingerprint(path)
            this.modules = [...this.modules, { path, registry, runtime, enabled: true, names: registry.pluginNames, fingerprint, files, ...(options.temporary ? { temporary: true } : {}) }]
            message = options.temporary
              ? `Installed ${value} for this run of Xerxes only (not saved; gone after a restart). Its tools can be called from the next step. Install it again without the temporary option to keep it.`
              : `Installed and enabled ${value}. Its tools can be called from the next step. The module file stays where it is; after editing it run /plugins reload ${registry.pluginNames[0] ?? value}.`
            const declared = permissionSummary(registry); if (declared) message += `\n${declared}`
          }
        } else {
          const item = this.find(value); if (!item) throw new Error(NOT_FOUND)
          if (action === 'uninstall') {
            this.modules = this.modules.filter(e => e !== item)
            message = `Uninstalled ${value}. Its tools and commands are gone from the next turn; the module file at ${item.path} was not touched.`
          } else if (action === 'disable') {
            this.modules = this.modules.map(e => (e === item ? { ...e, enabled: false } : e))
            message = `Disabled ${value}. Calls are refused from now on; /plugins enable ${value} turns it back on.`
          } else {
            const fingerprint = await this.fingerprint(item.path)
            const fresh = action === 'reload' || !item.registry.pluginNames.length || item.error !== undefined || item.fingerprint !== fingerprint || !item.runtime
            const mod = fresh ? await this.readModule(item.path) : { registry: item.registry, runtime: item.runtime, files: [...(item.files ?? [])] }
            const names = mod.registry.pluginNames, enabled = action === 'enable' ? true : item.enabled
            if (action === 'enable' && nameKey(names) !== nameKey(item.names)) throw new Error('Plugin registration names changed; run /plugins reload to accept the new names')
            this.modules = this.modules.map(e => (e === item ? { path: item.path, enabled, names, registry: mod.registry, fingerprint, files: mod.files, ...(mod.runtime ? { runtime: mod.runtime } : {}), ...(item.temporary ? { temporary: true } : {}) } : e))
            message = action === 'reload'
              ? `Reloaded ${value} from ${item.path} in a fresh plugin process${nameKey(names) !== nameKey(item.names) ? ` (now provides ${names.join(', ')})` : ''}.${enabled ? ' The new code serves calls from now on.' : ' It is still disabled.'}`
              : `Enabled ${value}${fresh ? ' with the current code on disk' : ''}. Its tools are available from the next turn.`
          }
        }
        this.validate(this.modules); await this.writeManifest()
      } catch (e) { this.retire([], previous); this.modules = previous; throw e }
      this.retire(previous, this.modules)
      for (const item of this.modules) if (!item.enabled) item.runtime?.terminate()
      publishWeakRegistries(this.registries, t => this.populate(t))
      for (const fn of this.listeners) { try { fn() } catch (e) { console.error(`Plugin change listener failed: ${errorMessage(e)}`) } }
      return message
    }, { waitMs: 30_000, staleMs: 60_000, label: 'plugin settings' }))
    this.queue = operation.catch(() => undefined)
    return operation
  }

  static describePermissions(permissions: ManagedPluginInventoryEntry['permissions']): string { return describePermissions(permissions) }
  static isManagedEntry(entry: PluginInventoryEntry): entry is ManagedPluginInventoryEntry { return 'scope' in entry && 'usage' in entry && 'module' in entry }
  static isGitSource(text: string): boolean { return looksLikeGitSource(text) }

  async previewSource(url: string): Promise<{ readonly text: string; readonly preview: GitPluginPreview }> { const preview = await this.sources.preview(url); return { text: renderGitPreview(preview), preview } }
  async installFromSource(token: string, options: ManagedPluginChangeOptions = {}): Promise<string> { const s = this.sources.consume(token); return `${await this.change('install', s.entry, options)}\nSource: ${s.url} (cloned to ${s.directory}).` }
  async exportPlugin(nameOrPath: string, destination: string): Promise<string[]> { const item = this.find(nameOrPath); if (!item) throw new Error(NOT_FOUND); return exportPluginSources(item.path, item.files ?? [], destination) }
  async secretStatus(plugin: string, workspace?: string): Promise<PluginSecretStatus> { const entry = this.pluginEntry(plugin, workspace); return { plugin, declared: entry ? [...entry.permissions.secrets] : [], set: await this.secrets.names(plugin) } }
  unsetSecret(plugin: string, name: string): Promise<boolean> { return this.secrets.unset(plugin, name) }

  async setSecret(plugin: string, name: string, value: string, workspace?: string): Promise<void> {
    const entry = this.pluginEntry(plugin, workspace)
    if (!entry) throw new Error(`No plugin named ${plugin} is installed`)
    if (!entry.permissions.secrets.includes(name)) throw new Error(`Plugin ${plugin} does not declare secret ${name}${entry.permissions.secrets.length ? ` (it declares ${entry.permissions.secrets.join(', ')})` : ''}`)
    await this.secrets.set(plugin, name, value)
  }

  private pluginEntry(plugin: string, workspace?: string) { return this.inventory().find(e => e.name === plugin) ?? (workspace ? this.project.inventory(workspace).find(e => e.name === plugin) : undefined) }
  private async isLive(path: string): Promise<boolean> { const m = this.modules.find(e => e.path === path); return m?.temporary ? m.enabled && !m.error : (await this.readManifest()).some(c => c.path === path && c.enabled) }

  private async liveTool(path: string, name: string, fallback: PluginTool, registry: PluginRegistry): Promise<LivePluginTool> {
    if (!(await this.isLive(path))) throw new Error('Plugin was disabled or uninstalled')
    const mod = this.modules.find(e => e.path === path)
    if (!mod || mod.error || !mod.registry.pluginNames.length) return { tool: fallback, registry }
    const tool = mod.registry.getTool(name); if (!tool) throw new Error(`Plugin no longer provides tool ${name}; it was reloaded without it`)
    return { tool, registry: mod.registry }
  }

  registerTools(tools: ToolRegistry): void { if (!this.registries.some(r => r.deref() === tools)) this.registries.push(new WeakRef(tools)); this.populate(tools) }

  private populate(tools: ToolRegistry): void {
    for (const name of this.published.get(tools) ?? []) tools.unregister(name)
    const names: string[] = []; this.published.set(tools, names)
    for (const item of this.modules) {
      if (!item.enabled || item.error) continue
      const reg = item.registry
      for (const [name, cb] of Object.entries(reg.getAllTools())) names.push(publishPluginTool(tools, reg, name, cb, () => this.liveTool(item.path, name, cb, reg), this.services))
    }
  }

  syncCommands(registry: SlashPluginRegistry): string[] {
    this.clearCommands()
    const names = new Set<string>(), problems: string[] = []
    this.synced = { registry, names }
    for (const item of this.modules) {
      if (!item.enabled || item.error) continue
      for (const [name, cmd] of Object.entries(item.registry.getAllCommands())) {
        try { registry.register(name, (args, ctx) => this.runCommand(item.path, name, args, ctx), cmd.options); names.add(name) }
        catch (e) { problems.push(`/${name} from ${item.path}: ${errorMessage(e)}`) }
      }
    }
    return problems
  }

  clearCommands(): void { if (!this.synced) return; for (const n of this.synced.names) this.synced.registry.unregister(n); this.synced = undefined }
  close(): void { for (const item of this.modules) item.runtime?.terminate(); this.project.close() }

  private async runCommand(path: string, name: string, args: string, context: SlashPluginContext): Promise<unknown> {
    if (!(await this.isLive(path))) throw new Error('Plugin was disabled or uninstalled')
    const cmd = this.modules.find(e => e.path === path)?.registry.getAllCommands()[name]
    if (!cmd) throw new Error(`Plugin no longer provides /${name}`)
    return cmd.handler(args, context)
  }
}

export const permissionSummary = (registry: PluginRegistry): string =>
  registry.inventory().map(p => { const t = describePermissions(p.permissions); return t ? `${p.name} declares: ${t}` : '' }).filter(Boolean).join('\n')

export const describePermissions = (p: ManagedPluginInventoryEntry['permissions']): string => [
  p.network.length ? `network ${p.network.join(', ')} (fetch guard rail)` : '',
  p.env.length ? `env ${p.env.join(', ')} (only these reach its process)` : '',
  p.filesystem.length ? `filesystem ${p.filesystem.join(', ')} (declared, not enforced)` : '',
  p.secrets.length ? `secrets ${p.secrets.join(', ')}` : '',
].filter(Boolean).join('; ')
