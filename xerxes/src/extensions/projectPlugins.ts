// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { lstat, readdir, readFile, realpath, stat } from 'node:fs/promises'
import { join, relative, resolve, sep } from 'node:path'

import { isMissingFileError } from '../core/atomicFs.js'
import { errorMessage, isRecord } from '../core/parse.js'
import type { ToolRegistry } from '../executors/toolRegistry.js'
import { loadPluginModule, moduleInventory, publishPluginTool, publishWeakRegistries, statSig, type ManagedPluginInventoryEntry, type PluginModuleLoadOptions, type PluginModuleRuntime, type PluginToolServices } from './pluginRuntime.js'
import { writePrivateFile } from './pluginSecrets.js'
import { PluginRegistry } from './plugins.js'

const PROJECT_PLUGIN_NAME = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/, ENTRY_NAMES = ['index.ts', 'index.js', 'index.mjs']
const HASH_SKIP = new Set(['.git', 'node_modules']), MAX_HASHED_FILES = 2_000, HASH_CONCURRENCY = 32

interface ProjectPlugin { readonly name: string; readonly folder: string; readonly entry: string; readonly hash: string; readonly trusted: boolean; registry: PluginRegistry; runtime?: PluginModuleRuntime; error?: string }
interface WorkspaceState { readonly root: string; readonly plugins: ProjectPlugin[] }
export interface ProjectPluginsOptions { readonly trustFile: string; readonly services: PluginToolServices; readonly load?: PluginModuleLoadOptions; readonly reservedTools?: () => ReadonlySet<string> }

/** Workspace-scoped plugins under `<workspace>/.xerxes/plugins/<name>/`, gated on exact folder-hash trust. */
export class ProjectPlugins {
  private readonly workspaces = new Map<string, WorkspaceState>()
  private readonly loading = new Map<string, Promise<WorkspaceState>>()
  private readonly registries = new Map<string, WeakRef<ToolRegistry>[]>()
  private readonly published = new WeakMap<ToolRegistry, readonly string[]>()
  private trustCache: { readonly sig: string; readonly trust: Record<string, string> } | undefined

  constructor(private readonly options: ProjectPluginsOptions) {}
  static directory(workspace: string): string { return join(resolve(workspace), '.xerxes', 'plugins') }

  refresh(workspace: string): Promise<WorkspaceState> {
    const root = resolve(workspace)
    const tracked = (this.loading.get(root) ?? Promise.resolve()).then(() => this.scan(root)).finally(() => { if (this.loading.get(root) === tracked) this.loading.delete(root) })
    this.loading.set(root, tracked)
    return tracked
  }

  async whenReady(workspace: string, timeoutMs = 5_000): Promise<void> {
    const root = resolve(workspace)
    if (this.workspaces.has(root) && !this.loading.has(root)) return
    const pending = this.loading.get(root) ?? this.refresh(root)
    let timer: ReturnType<typeof setTimeout> | undefined
    await Promise.race([pending.then(() => undefined, () => undefined), new Promise<void>(done => { timer = setTimeout(done, timeoutMs); timer.unref?.() })])
    if (timer) clearTimeout(timer)
  }

  private async scan(root: string): Promise<WorkspaceState> {
    const previous = this.workspaces.get(root), trust = await this.readTrust(), plugins: ProjectPlugin[] = []
    const directory = ProjectPlugins.directory(root), entries = await readdir(directory, { withFileTypes: true }).catch(() => [])
    for (const entry of entries.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))) {
      if (!entry.isDirectory() || !PROJECT_PLUGIN_NAME.test(entry.name)) continue
      const folder = join(directory, entry.name), file = await entryFile(folder)
      if (!file) continue
      let hash: string
      try { hash = await hashFolder(folder) } catch (e) { plugins.push({ name: entry.name, folder, entry: file, hash: '', trusted: false, registry: new PluginRegistry(), error: errorMessage(e) }); continue }
      const trusted = trust[folder] === hash, old = previous?.plugins.find(p => p.folder === folder)
      if (old && old.hash === hash && old.trusted === trusted && !old.error) { plugins.push(old); continue }
      const plugin: ProjectPlugin = { name: entry.name, folder, entry: file, hash, trusted, registry: new PluginRegistry() }
      if (trusted) {
        try {
          const loaded = await loadPluginModule(file, this.options.load ?? {})
          plugin.registry = loaded.registry; plugin.runtime = loaded.runtime
          const taken = new Set([...plugins.flatMap(o => Object.keys(o.registry.getAllTools())), ...(this.options.reservedTools?.() ?? [])])
          const clash = Object.keys(loaded.registry.getAllTools()).find(n => taken.has(n))
          if (clash) throw new Error(`tool ${clash} is already provided by another plugin`)
          if (Object.keys(loaded.registry.getAllCommands()).length) throw new Error('project plugins may register tools only; slash commands need an installed plugin')
        } catch (e) { plugin.runtime?.terminate(); delete plugin.runtime; plugin.registry = new PluginRegistry(); plugin.error = errorMessage(e) }
      }
      plugins.push(plugin)
    }
    const kept = new Set(plugins.flatMap(p => (p.runtime ? [p.runtime] : [])))
    for (const old of previous?.plugins ?? []) if (old.runtime && !kept.has(old.runtime)) old.runtime.terminate()
    const state = { root, plugins }
    this.workspaces.set(root, state); publishWeakRegistries(this.registries.get(root) ?? [], t => this.populate(t, root))
    return state
  }

  async trust(workspace: string, name: string): Promise<string> {
    const root = resolve(workspace)
    if (!PROJECT_PLUGIN_NAME.test(name)) throw new Error('Project plugin names are folder names under .xerxes/plugins')
    const folder = join(ProjectPlugins.directory(root), name)
    if (!(await lstat(folder).catch(() => undefined))?.isDirectory()) throw new Error(`No project plugin folder ${folder}`)
    if (!(await entryFile(folder))) throw new Error(`${folder} has no index.ts, index.js or index.mjs`)
    const hash = await hashFolder(folder), trust = { ...(await this.readTrust()), [folder]: hash }
    await writePrivateFile(this.options.trustFile, `${JSON.stringify(trust, null, 2)}\n`)
    try { this.trustCache = { sig: statSig(await stat(this.options.trustFile)), trust } } catch { this.trustCache = undefined }
    const plugin = (await this.refresh(root)).plugins.find(e => e.folder === folder)
    if (plugin?.error) return `Trusted ${name} (content ${hash.slice(0, 12)}), but it failed to load: ${plugin.error}`
    const tools = Object.keys(plugin?.registry.getAllTools() ?? {}).map(t => `plugin_${t}`)
    return `Trusted ${name} (content ${hash.slice(0, 12)}) for ${root}. ${tools.length ? `Tools: ${tools.join(', ')}.` : 'It registered no tools.'} Editing any file in ${folder} withdraws trust until you run /plugins trust ${name} again.`
  }

  inventory(workspace: string): ManagedPluginInventoryEntry[] {
    return (this.workspaces.get(resolve(workspace))?.plugins ?? []).flatMap(p => moduleInventory(
      !p.trusted || p.error
        ? { path: p.entry, enabled: false, names: [p.name], registry: new PluginRegistry(), ...(p.error ? { error: p.error } : {}) }
        : { path: p.entry, enabled: true, names: p.registry.pluginNames, registry: p.registry, ...(p.runtime ? { runtime: p.runtime } : {}) },
      'project', this.options.services.usage, p.trusted, `Untrusted project plugin; run /plugins trust ${p.name} after reviewing ${p.folder}`,
    ))
  }

  registerTools(tools: ToolRegistry, workspace: string): void {
    const root = resolve(workspace), refs = this.registries.get(root) ?? []
    if (!refs.some(r => r.deref() === tools)) refs.push(new WeakRef(tools))
    this.registries.set(root, refs); this.populate(tools, root)
  }

  close(): void { for (const state of this.workspaces.values()) for (const p of state.plugins) p.runtime?.terminate() }

  private populate(tools: ToolRegistry, root: string): void {
    for (const name of this.published.get(tools) ?? []) tools.unregister(name)
    const names: string[] = []; this.published.set(tools, names)
    for (const p of this.workspaces.get(root)?.plugins ?? []) {
      if (!p.trusted || p.error) continue
      const reg = p.registry
      for (const [name, cb] of Object.entries(reg.getAllTools())) {
        if (tools.get(name === '' ? '' : `plugin_${name}`)) continue
        names.push(publishPluginTool(tools, reg, name, cb, async () => {
          const cur = this.workspaces.get(root)?.plugins.find(e => e.folder === p.folder)
          if (!cur || !cur.trusted || cur.error) throw new Error('Project plugin is no longer trusted or loaded')
          const tool = cur.registry.getTool(name); if (!tool) throw new Error(`Project plugin no longer provides tool ${name}`)
          return { tool, registry: cur.registry }
        }, this.options.services, 'project plugin'))
      }
    }
  }

  private async readTrust(): Promise<Record<string, string>> {
    let sig: string
    try { sig = statSig(await stat(this.options.trustFile)) } catch (e) { if (isMissingFileError(e)) { this.trustCache = undefined; return {} } throw e }
    if (this.trustCache?.sig === sig) return { ...this.trustCache.trust }
    const parsed: unknown = JSON.parse(await readFile(this.options.trustFile, 'utf8'))
    if (!isRecord(parsed)) throw new Error('Project plugin trust file is malformed')
    const trust = Object.fromEntries(Object.entries(parsed).filter((e): e is [string, string] => typeof e[1] === 'string'))
    this.trustCache = { sig, trust }; return { ...trust }
  }
}

async function entryFile(folder: string): Promise<string | undefined> {
  for (const name of ENTRY_NAMES) { const p = join(folder, name); if ((await lstat(p).catch(() => undefined))?.isFile()) return p }
  return undefined
}

/** Deterministic SHA-256 over every regular file below a folder (rejects symlinks and >2000 files). */
export async function hashFolder(folder: string): Promise<string> {
  const root = await realpath(folder), files: string[] = []
  const walk = async (dir: string): Promise<void> => {
    for (const entry of (await readdir(dir, { withFileTypes: true })).sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))) {
      if (HASH_SKIP.has(entry.name)) continue
      const path = join(dir, entry.name)
      if (entry.isSymbolicLink()) throw new Error(`${path} is a symlink; project plugins must not contain symlinks`)
      if (entry.isDirectory()) { await walk(path); continue }
      if (!entry.isFile()) continue
      if (files.length >= MAX_HASHED_FILES) throw new Error(`more than ${MAX_HASHED_FILES} files under ${folder}`)
      files.push(path)
    }
  }
  await walk(root)
  const hash = createHash('sha256')
  for (let i = 0; i < files.length; i += HASH_CONCURRENCY) {
    const slice = files.slice(i, i + HASH_CONCURRENCY), bufs = await Promise.all(slice.map(p => readFile(p)))
    for (let j = 0; j < slice.length; j += 1) hash.update(relative(root, slice[j]!).split(sep).join('/')).update('\0').update(bufs[j]!).update('\0')
  }
  return hash.digest('hex')
}
