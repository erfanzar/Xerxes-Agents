// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { chmodSync, mkdirSync, readFileSync, readdirSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, extname, join, resolve } from 'node:path'

import { AgentSpecError } from '../core/errors.js'
import { xerxesHome } from '../daemon/paths.js'
import { loadAgentSpec, loadAgentSpecTracked, stampsMatch, statStamp } from './agentSpec.js'
import { BUILTIN_AGENT_DIRECTORY, loadAgentCatalog, parseAgentMarkdown, type AgentDefinition } from './definitions.js'

const PRESET_ID = /^[a-z0-9][a-z0-9-]*$/
const SETTINGS_VERSION = 1
const METADATA_FILE = 'preset.json'
const COMPOSITION_FILE = 'agent.yaml'
const MAX_ROSTER_CACHE = 16

export type AgentPresetTrust = 'project' | 'system' | 'user'
export interface AgentPresetEntry {
  readonly broken?: string; readonly description: string; readonly id: string; readonly isDefault: boolean
  readonly manageable: boolean; readonly name: string; readonly path?: string; readonly trust: AgentPresetTrust
}
export interface AgentPresetReadResult extends AgentPresetEntry { readonly content: string }
export interface AgentPresetRosterOptions {
  readonly builtinDirectory?: string; readonly home?: string; readonly projectDirectory?: string
  readonly settingsPath?: string; readonly userDirectory?: string
}

interface PresetSettings { readonly default: string; readonly version: typeof SETTINGS_VERSION }
interface PresetMetadata { readonly description?: string; readonly name?: string; readonly source?: string; readonly version: typeof SETTINGS_VERSION }
interface RosterSnapshot { readonly byId: ReadonlyMap<string, AgentPresetEntry>; readonly entries: readonly AgentPresetEntry[]; readonly watched: ReadonlyMap<string, string> }

/** Live mtime-cached roster over built-in, user, and project agent compositions. */
export class AgentPresetRoster {
  readonly builtinDirectory: string
  readonly projectDirectory: string
  readonly settingsPath: string
  readonly userDirectory: string
  private readonly cache = new Map<string, RosterSnapshot>()
  private settingsCache: { readonly stamp: string; readonly value: PresetSettings } | undefined

  constructor(options: AgentPresetRosterOptions = {}) {
    const home = resolve(options.home ?? xerxesHome())
    this.builtinDirectory = resolve(options.builtinDirectory ?? BUILTIN_AGENT_DIRECTORY)
    this.projectDirectory = resolve(options.projectDirectory ?? process.cwd())
    this.userDirectory = resolve(options.userDirectory ?? join(home, 'agents'))
    this.settingsPath = resolve(options.settingsPath ?? join(home, 'agent-presets.json'))
  }

  get defaultId(): string { return this.readSettings().default }
  list(cwd = this.projectDirectory): AgentPresetEntry[] { return [...this.snapshot(cwd).entries] }

  definition(id: string, cwd = this.projectDirectory): AgentDefinition | undefined {
    const root = resolve(cwd)
    return loadAgentCatalog({ cwd: root, userDirectory: this.userDirectory, projectDirectory: join(root, '.xerxes', 'agents') }).definitions.get(id)
  }

  resolve(id: string, cwd = this.projectDirectory): AgentPresetEntry {
    const wanted = cleanPresetId(id), snap = this.snapshot(cwd), found = snap.byId.get(wanted)
    if (!found) throw new AgentSpecError(`Unknown agent preset '${wanted}'. Available presets: ${snap.entries.map(r => r.id).join(', ')}`)
    return found
  }

  read(id: string, cwd = this.projectDirectory): AgentPresetReadResult {
    const preset = this.resolve(id, cwd)
    if (!preset.path) throw new AgentSpecError(`Agent preset '${preset.id}' has no readable composition file`)
    try { return { ...preset, content: readFileSync(preset.path, 'utf8') } }
    catch (e) { if (isEnoent(e)) throw new AgentSpecError(`Agent preset '${preset.id}' has no readable composition file`); throw e }
  }

  setDefault(id: string, cwd = this.projectDirectory): AgentPresetEntry {
    const preset = this.resolve(id, cwd)
    if (preset.broken) throw new AgentSpecError(`Agent preset '${id}' cannot be the default: ${preset.broken}`)
    this.writeSettings({ version: SETTINGS_VERSION, default: preset.id })
    return { ...preset, isDefault: true }
  }

  copy(from: string, id: string, name?: string, cwd = this.projectDirectory): AgentPresetEntry {
    const source = this.resolve(from, cwd)
    if (source.broken) throw new AgentSpecError(`Cannot copy broken agent preset '${source.id}': ${source.broken}`)
    const targetId = cleanPresetId(id)
    if (this.snapshot(cwd).byId.has(targetId)) throw new AgentSpecError(`Agent preset '${targetId}' already exists`)
    const root = resolve(cwd)
    const definitions = loadAgentCatalog({ cwd: root, userDirectory: this.userDirectory, projectDirectory: join(root, '.xerxes', 'agents') }).definitions
    const definition = definitions.get(source.id)
    if (!definition) throw new AgentSpecError(`Agent preset '${source.id}' is not loadable`)
    const directory = resolve(this.userDirectory, targetId)
    mkdirSync(join(directory, 'subagents'), { recursive: true, mode: 0o700 })
    this.writeDefinitionTree(directory, targetId, definition, definitions, new Set(), true)
    writePrivateJson(join(directory, METADATA_FILE), { version: SETTINGS_VERSION, name: name?.trim() || targetId, description: definition.description, source: source.id } satisfies PresetMetadata)
    this.invalidate()
    return this.resolve(targetId, cwd)
  }

  write(id: string, content: string, cwd = this.projectDirectory): AgentPresetEntry {
    const preset = this.resolve(id, cwd)
    if (!preset.manageable || preset.trust !== 'user' || !preset.path) throw new AgentSpecError(`Agent preset '${preset.id}' is not user-writable`)
    if (!content.trim()) throw new AgentSpecError('Agent preset composition cannot be empty')
    const temporary = join(dirname(preset.path), `.agent.${process.pid}.${Date.now()}.yaml`)
    writeFileSync(temporary, content, { encoding: 'utf8', mode: 0o600 })
    try {
      const loaded = loadAgentSpec(temporary, { defaultAgentSpecPath: join(this.builtinDirectory, COMPOSITION_FILE) })
      if (loaded.name !== preset.id) throw new AgentSpecError(`Agent preset id is '${preset.id}', but its composition declares '${loaded.name}'`)
      renameSync(temporary, preset.path)
      chmodSync(preset.path, 0o600)
    } catch (error) { rmSync(temporary, { force: true }); throw error }
    this.invalidate()
    return this.resolve(preset.id, cwd)
  }

  validate(id: string, cwd = this.projectDirectory): AgentPresetEntry {
    const preset = this.resolve(id, cwd)
    if (preset.broken) throw new AgentSpecError(`Agent preset '${preset.id}' failed validation: ${preset.broken}`)
    if (!preset.path) throw new AgentSpecError(`Agent preset '${preset.id}' has no composition file`)
    const loaded = loadAgentSpec(preset.path, { defaultAgentSpecPath: join(this.builtinDirectory, COMPOSITION_FILE) })
    if (loaded.name !== preset.id) throw new AgentSpecError(`Agent preset id is '${preset.id}', but its composition declares '${loaded.name}'`)
    return preset
  }

  remove(id: string, cwd = this.projectDirectory): void {
    const preset = this.resolve(id, cwd)
    if (!preset.manageable || preset.trust !== 'user' || !preset.path) throw new AgentSpecError(`Agent preset '${preset.id}' is not user-removable`)
    const directory = dirname(preset.path)
    if (resolve(directory) !== resolve(this.userDirectory, cleanPresetId(preset.id))) throw new AgentSpecError(`Refusing to remove unmanaged preset path: ${directory}`)
    rmSync(directory, { recursive: true, force: false })
    if (this.defaultId === preset.id) this.writeSettings({ version: SETTINGS_VERSION, default: 'default' })
    this.invalidate()
  }

  private invalidate(): void { this.cache.clear(); this.settingsCache = undefined }

  private snapshot(cwd: string): RosterSnapshot {
    const root = resolve(cwd), cached = this.cache.get(root)
    if (cached && stampsMatch(cached.watched)) { this.cache.delete(root); this.cache.set(root, cached); return cached }
    const catalog = loadAgentCatalog({ cwd: root, userDirectory: this.userDirectory, projectDirectory: join(root, '.xerxes', 'agents') })
    const watched = new Map(catalog.watched), paths = new Map(catalog.paths)
    if (this.builtinDirectory !== BUILTIN_AGENT_DIRECTORY) this.scanCustomBuiltinPaths(paths, watched)
    watched.set(this.settingsPath, statStamp(this.settingsPath))
    const defaultId = this.readSettings().default
    const generated = this.generatedMetadata(catalog.definitions, paths, watched)
    const rows = new Map<string, AgentPresetEntry>()
    for (const [id, def] of catalog.definitions) {
      const path = paths.get(id), trust: AgentPresetTrust = def.source === 'built-in' ? 'system' : def.source === 'project' ? 'project' : 'user', gen = generated.get(id)
      rows.set(id, Object.freeze({
        id, name: gen?.metadata.name?.trim() || id, description: gen?.metadata.description?.trim() || def.description,
        trust, isDefault: id === defaultId, manageable: trust === 'user' && gen?.path === path, ...(path ? { path } : {}),
      }))
    }
    for (const [id, rec] of generated) {
      if (rows.has(id)) continue
      rows.set(id, Object.freeze({
        id, name: rec.metadata.name?.trim() || id, description: rec.metadata.description?.trim() || '', trust: 'user' as const,
        isDefault: id === defaultId, manageable: true, path: rec.path, broken: rec.error || 'composition is missing or failed to load',
      }))
    }
    const rank = (t: AgentPresetTrust) => (t === 'system' ? 0 : t === 'user' ? 1 : 2)
    const snap: RosterSnapshot = { entries: Object.freeze([...rows.values()].sort((a, b) => rank(a.trust) - rank(b.trust) || a.name.localeCompare(b.name))), byId: rows, watched }
    if (this.cache.size >= MAX_ROSTER_CACHE) { const oldest = this.cache.keys().next().value; if (oldest !== undefined) this.cache.delete(oldest) }
    this.cache.set(root, snap)
    return snap
  }

  private scanCustomBuiltinPaths(paths: Map<string, string>, watched: Map<string, string>): void {
    const visit = (dir: string): void => {
      const stamp = statStamp(dir)
      watched.set(dir, stamp)
      if (!stamp) return
      let entries
      try { entries = readdirSync(dir, { withFileTypes: true }) } catch (e) { if (isEnoent(e)) return; throw e }
      for (const e of entries) {
        const full = join(dir, e.name)
        if (e.isDirectory()) visit(full)
        else if (e.isFile() && ['.yaml', '.yml', '.md'].includes(extname(e.name))) {
          watched.set(full, statStamp(full))
          try {
            const name = extname(full) === '.md' ? parseAgentMarkdown(full, 'system').name
              : loadAgentSpecTracked(full, { defaultAgentSpecPath: join(this.builtinDirectory, COMPOSITION_FILE) }, watched).name
            if (!paths.has(name)) paths.set(name, full)
          } catch { /* Handled separately. */ }
        }
      }
    }
    visit(this.builtinDirectory)
  }

  private generatedMetadata(
    definitions: ReadonlyMap<string, AgentDefinition>, paths: ReadonlyMap<string, string>, watched: Map<string, string>,
  ): Map<string, { error?: string; metadata: PresetMetadata; path: string }> {
    const result = new Map<string, { error?: string; metadata: PresetMetadata; path: string }>()
    const rootStamp = statStamp(this.userDirectory)
    if (!watched.has(this.userDirectory)) watched.set(this.userDirectory, rootStamp)
    if (!rootStamp) return result
    let entries
    try { entries = readdirSync(this.userDirectory, { withFileTypes: true }) } catch (e) { if (isEnoent(e)) return result; throw e }
    const defaultSpec = join(this.builtinDirectory, COMPOSITION_FILE)
    for (const entry of entries) {
      if (!entry.isDirectory()) continue
      const dir = join(this.userDirectory, entry.name), metaPath = join(dir, METADATA_FILE), metaStamp = statStamp(metaPath)
      if (!watched.has(dir)) watched.set(dir, statStamp(dir))
      watched.set(metaPath, metaStamp)
      if (!metaStamp) continue
      let metadata: PresetMetadata = { version: SETTINGS_VERSION }, error: string | undefined
      try {
        const p = JSON.parse(readFileSync(metaPath, 'utf8')) as Record<string, unknown>
        metadata = { version: SETTINGS_VERSION, ...(typeof p.name === 'string' ? { name: p.name } : {}), ...(typeof p.description === 'string' ? { description: p.description } : {}), ...(typeof p.source === 'string' ? { source: p.source } : {}) }
      } catch (e) { error = `invalid ${METADATA_FILE}: ${e instanceof Error ? e.message : String(e)}` }
      const path = join(dir, COMPOSITION_FILE), compStamp = statStamp(path)
      watched.set(path, compStamp)
      if (!compStamp) error = `${COMPOSITION_FILE} is missing`
      else if (!(definitions.has(entry.name) && paths.get(entry.name) === path)) {
        try {
          const loaded = loadAgentSpecTracked(path, { defaultAgentSpecPath: defaultSpec }, watched)
          if (loaded.name !== entry.name) error = `composition declares '${loaded.name}', expected '${entry.name}'`
        } catch (e) { error = e instanceof Error ? e.message : String(e) }
      }
      result.set(entry.name, { metadata, path, ...(error ? { error } : {}) })
    }
    return result
  }

  private writeDefinitionTree(root: string, name: string, def: AgentDefinition, defs: ReadonlyMap<string, AgentDefinition>, emitted: Set<string>, includeChildren: boolean): void {
    if (emitted.has(name)) return
    emitted.add(name)
    const childRows: Array<{ alias: string; description: string; file: string }> = []
    if (includeChildren) {
      for (const [alias, childSpec] of Object.entries(def.subagents ?? {})) {
        const child = defs.get(childSpec.resolvedProfile ?? alias)
        if (!child) continue
        const s = alias.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '') || 'agent'
        childRows.push({ alias, description: childSpec.description, file: `./${join('subagents', `${s}.yaml`)}` })
        this.writeDefinitionTree(join(root, 'subagents'), `${name}-${s}`, child, defs, emitted, false)
      }
    }
    const target = root.endsWith('subagents') ? join(root, `${name.slice(name.lastIndexOf('-') + 1)}.yaml`) : join(root, COMPOSITION_FILE)
    mkdirSync(dirname(target), { recursive: true, mode: 0o700 })
    writeFileSync(target, renderAgentDefinition(name, def, childRows), { encoding: 'utf8', mode: 0o600 })
  }

  private readSettings(): PresetSettings {
    const stamp = statStamp(this.settingsPath)
    if (this.settingsCache?.stamp === stamp) return this.settingsCache.value
    let value: PresetSettings = { version: SETTINGS_VERSION, default: 'default' }
    if (stamp) {
      try {
        const p = JSON.parse(readFileSync(this.settingsPath, 'utf8')) as Record<string, unknown>
        if (p.version === SETTINGS_VERSION && typeof p.default === 'string' && PRESET_ID.test(p.default)) value = { version: SETTINGS_VERSION, default: p.default }
      } catch { /* Expose deployment default. */ }
    }
    this.settingsCache = { stamp, value }
    return value
  }

  private writeSettings(settings: PresetSettings): void {
    mkdirSync(dirname(this.settingsPath), { recursive: true, mode: 0o700 })
    const temporary = `${this.settingsPath}.${process.pid}.${Date.now()}.tmp`
    writePrivateJson(temporary, settings)
    renameSync(temporary, this.settingsPath)
    chmodSync(this.settingsPath, 0o600)
    this.invalidate()
  }
}

function renderAgentDefinition(name: string, d: AgentDefinition, children: readonly { alias: string; description: string; file: string }[]): string {
  const q = JSON.stringify, lines = ['version: 1', 'agent:', `  name: ${q(name)}`]
  const block = (k: string, v: string): void => { lines.push(`  ${k}: |-`, ...v.replace(/\r\n/g, '\n').split('\n').map(l => `    ${l}`)) }
  const list = (k: string, vs: readonly string[]): void => { if (vs.length) lines.push(`  ${k}:`, ...vs.map(v => `    - ${q(v)}`)) }
  if (d.description) block('when_to_use', d.description)
  block('system_prompt', d.systemPrompt)
  if (d.model) lines.push(`  model: ${q(d.model)}`)
  if (d.isolation) lines.push(`  isolation: ${q(d.isolation)}`)
  if (Number.isFinite(d.maxDepth)) lines.push(`  max_depth: ${d.maxDepth}`)
  list('tools', d.tools)
  if (d.allowedTools !== null) list('allowed_tools', d.allowedTools)
  list('exclude_tools', d.excludeTools)
  if (children.length) lines.push('  subagents:', ...children.flatMap(c => [`    ${q(c.alias)}:`, `      path: ${q(c.file)}`, `      description: ${q(c.description)}`]))
  return `${lines.join('\n')}\n`
}

function cleanPresetId(value: string): string {
  const clean = value.trim()
  if (!PRESET_ID.test(clean)) throw new AgentSpecError('Agent preset id must use lowercase letters, digits, and hyphens, starting with a letter or digit')
  return clean
}
function writePrivateJson(path: string, value: unknown): void { writeFileSync(path, `${JSON.stringify(value, null, 2)}\n`, { encoding: 'utf8', mode: 0o600 }); chmodSync(path, 0o600) }
function isEnoent(e: unknown): boolean { return typeof e === 'object' && e !== null && 'code' in e && e.code === 'ENOENT' }
