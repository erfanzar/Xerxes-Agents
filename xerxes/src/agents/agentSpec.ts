// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFileSync, statSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { AgentSpecError } from '../core/errors.js'
import { parseYaml, yamlMap, type YamlMap, type YamlValue } from './yaml.js'

export const DEFAULT_AGENT_SPEC_VERSION = '1'
export const SUPPORTED_AGENT_SPEC_VERSIONS = [DEFAULT_AGENT_SPEC_VERSION] as const
export const AGENT_SPEC_ISOLATION_MODES = ['', 'shared', 'worktree'] as const

const INHERIT = Symbol('agent-spec-inherit')
type Inherit = typeof INHERIT

let pendingDiagnostics: readonly string[] = []
export function drainAgentSpecDiagnostics(): readonly string[] {
  const drained = pendingDiagnostics
  pendingDiagnostics = []
  return drained
}

export function agentSpecIsolationError(value: string, source: string): string | undefined {
  if ((AGENT_SPEC_ISOLATION_MODES as readonly string[]).includes(value)) return undefined
  return `${source} must be one of: ${AGENT_SPEC_ISOLATION_MODES.filter(Boolean).join(', ')}, or an empty string for no isolation; got '${value}'`
}

const TOP_KEYS: ReadonlySet<string> = new Set(['agent', 'version'])
const AGENT_FIELDS: ReadonlySet<string> = new Set([
  'allowed_tools', 'description', 'exclude_tools', 'extend', 'isolation', 'max_depth',
  'model', 'name', 'subagents', 'system_prompt', 'system_prompt_args', 'system_prompt_path', 'tools', 'when_to_use',
])
const SUBAGENT_FIELDS: ReadonlySet<string> = new Set(['description', 'path'])

export interface SubagentSpec { readonly description: string; readonly path: string }
export interface ResolvedAgentSpec {
  readonly allowedTools: readonly string[] | null; readonly excludeTools: readonly string[]; readonly isolation: string
  readonly maxDepth: number; readonly model: string | null; readonly name: string; readonly source: 'yaml'
  readonly subagents: Readonly<Record<string, SubagentSpec>>; readonly systemPrompt: string; readonly tools: readonly string[]; readonly whenToUse: string
}
export interface AgentSpecLoadOptions { readonly defaultAgentSpecPath?: string }

interface RawAgentSpec {
  readonly allowedTools: Inherit | readonly string[] | null; readonly excludeTools: Inherit | readonly string[] | null
  readonly extend: string | undefined; readonly isolation: Inherit | string; readonly maxDepth: Inherit | number
  readonly model: Inherit | null | string; readonly name: Inherit | string; readonly sourcePath: string
  readonly subagents: Inherit | Readonly<Record<string, SubagentSpec>>; readonly systemPrompt: Inherit | string
  readonly systemPromptArgs: Readonly<Record<string, string>>; readonly systemPromptPath: Inherit | string
  readonly tools: Inherit | readonly string[] | null; readonly version: string; readonly whenToUse: Inherit | null | string
}

/** Nanosecond file/directory stat stamp for mtime-gated caches; empty string when absent. */
export function statStamp(path: string): string {
  const s = statSync(path, { bigint: true, throwIfNoEntry: false })
  return s ? `${s.mtimeNs}:${s.ctimeNs}:${s.size}:${s.ino}` : ''
}

export function stampsMatch(watched: ReadonlyMap<string, string>): boolean {
  for (const [path, stamp] of watched) if (statStamp(path) !== stamp) return false
  return true
}

const MAX_SPEC_CACHE = 64
const specCache = new Map<string, { readonly spec: ResolvedAgentSpec; readonly diagnostics: readonly string[]; readonly watched: ReadonlyMap<string, string> }>()
const watchPath = (watched: Map<string, string> | undefined, path: string): void => { if (watched && !watched.has(path)) watched.set(path, statStamp(path)) }
const defaultAgentSpecPath = (): string => resolve(dirname(fileURLToPath(import.meta.url)), 'default', 'agent.yaml')

function readTextOrThrow(path: string, missingMessage: string): string {
  try { return readFileSync(path, 'utf8') }
  catch (error) {
    if (typeof error === 'object' && error !== null && 'code' in error && error.code === 'ENOENT') throw new AgentSpecError(missingMessage)
    throw error
  }
}

export function loadAgentSpec(path: string, options: AgentSpecLoadOptions = {}): ResolvedAgentSpec {
  return loadAgentSpecTracked(path, options)
}

export function loadAgentSpecTracked(path: string, options: AgentSpecLoadOptions = {}, outerWatch?: Map<string, string>): ResolvedAgentSpec {
  pendingDiagnostics = []
  const absolutePath = resolve(path)
  const defaultPath = resolve(options.defaultAgentSpecPath ?? defaultAgentSpecPath())
  const cacheKey = `${absolutePath}\0${defaultPath}`
  const cached = specCache.get(cacheKey)
  if (cached && stampsMatch(cached.watched)) {
    specCache.delete(cacheKey)
    specCache.set(cacheKey, cached)
    pendingDiagnostics = [...cached.diagnostics]
    if (outerWatch) for (const [p, s] of cached.watched) outerWatch.set(p, s)
    return cached.spec
  }
  const watched = new Map<string, string>()
  try {
    const spec = finalizeSpec(absolutePath, loadRecursive(absolutePath, { defaultAgentSpecPath: defaultPath }, new Set(), watched), watched)
    if (specCache.size >= MAX_SPEC_CACHE) { const oldest = specCache.keys().next().value; if (oldest !== undefined) specCache.delete(oldest) }
    specCache.set(cacheKey, { spec, diagnostics: [...pendingDiagnostics], watched })
    return spec
  } finally {
    if (outerWatch) for (const [p, s] of watched) outerWatch.set(p, s)
  }
}

export function loadAgentSpecData(path: string, data: YamlValue, options: AgentSpecLoadOptions = {}): ResolvedAgentSpec {
  pendingDiagnostics = []
  const absolutePath = resolve(path)
  return finalizeSpec(absolutePath, loadDataRecursive(absolutePath, data, options, new Set([absolutePath])))
}

export function resolveSystemPrompt(path: string | undefined, args: Readonly<Record<string, string>>): string {
  if (!path) return ''
  const text = dropEmptyPlaceholderLines(readTextOrThrow(path, `System prompt file not found: ${path}`), args)
  return text.replace(/\$\{([^}]+)\}/g, (match, expr: string) => substitutePlaceholder(match, expr, args))
}

function substitutePlaceholder(match: string, expr: string, args: Readonly<Record<string, string>>): string {
  const idx = expr.indexOf(':-')
  return idx >= 0 ? (args[expr.slice(0, idx)] ?? expr.slice(idx + 2)) : (args[expr] ?? match)
}

/**
 * A line that is only a placeholder resolving to '' is removed, so an empty role slot leaves no gap.
 * When blank lines frame it, one of them goes too, keeping a single blank line. Other text is untouched.
 */
function dropEmptyPlaceholderLines(text: string, args: Readonly<Record<string, string>>): string {
  const lines = text.split('\n'), out: string[] = []
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i]!
    const whole = /^[ \t]*(\$\{([^}]+)\})[ \t]*$/.exec(line)
    if (whole && substitutePlaceholder(whole[1]!, whole[2]!, args) === '') {
      if (out.length > 0 && out[out.length - 1] === '' && lines[i + 1] === '') i += 1
      continue
    }
    out.push(line)
  }
  return out.length === lines.length ? text : out.join('\n')
}

function finalizeSpec(absolutePath: string, raw: RawAgentSpec, watched?: Map<string, string>): ResolvedAgentSpec {
  if (raw.name === INHERIT) throw new AgentSpecError(`Agent name is required: ${absolutePath}`)
  if (raw.systemPrompt === INHERIT && raw.systemPromptPath === INHERIT) throw new AgentSpecError(`system_prompt or system_prompt_path is required: ${absolutePath}`)
  const promptPath = raw.systemPromptPath === INHERIT ? undefined : raw.systemPromptPath
  if (raw.systemPrompt === INHERIT && promptPath) watchPath(watched, promptPath)
  const systemPrompt = raw.systemPrompt === INHERIT ? resolveSystemPrompt(promptPath, raw.systemPromptArgs) : raw.systemPrompt
  return Object.freeze({
    name: raw.name, systemPrompt, model: raw.model === INHERIT ? null : raw.model,
    whenToUse: raw.whenToUse === INHERIT || raw.whenToUse === null ? '' : raw.whenToUse,
    tools: Object.freeze(raw.tools === INHERIT || raw.tools === null ? [] : [...raw.tools]),
    allowedTools: raw.allowedTools === INHERIT || raw.allowedTools === null ? null : Object.freeze([...raw.allowedTools]),
    excludeTools: Object.freeze(raw.excludeTools === INHERIT || raw.excludeTools === null ? [] : [...raw.excludeTools]),
    subagents: Object.freeze({ ...(raw.subagents === INHERIT ? {} : raw.subagents) }),
    maxDepth: raw.maxDepth === INHERIT ? Number.POSITIVE_INFINITY : raw.maxDepth,
    isolation: raw.isolation === INHERIT ? '' : raw.isolation, source: 'yaml' as const,
  })
}

function loadRecursive(path: string, options: AgentSpecLoadOptions, ancestors: ReadonlySet<string>, watched?: Map<string, string>): RawAgentSpec {
  if (ancestors.has(path)) throw new AgentSpecError(`Circular agent spec inheritance: ${[...ancestors, path].join(' -> ')}`)
  watchPath(watched, path)
  let data: YamlValue
  try { data = parseYaml(readTextOrThrow(path, `Agent spec file not found: ${path}`), path) }
  catch (error) {
    if (error instanceof AgentSpecError) throw error
    throw new AgentSpecError(`Invalid YAML in agent spec file ${path}: ${error instanceof Error ? error.message : String(error)}`)
  }
  return loadDataRecursive(path, data, options, new Set([...ancestors, path]), watched)
}

function loadDataRecursive(path: string, data: YamlValue, options: AgentSpecLoadOptions, ancestors: ReadonlySet<string>, watched?: Map<string, string>): RawAgentSpec {
  const spec = parseRawAgentSpec(path, data)
  if (!spec.extend) return spec
  const basePath = spec.extend === 'default' ? resolve(options.defaultAgentSpecPath ?? defaultAgentSpecPath()) : resolve(dirname(path), spec.extend)
  return mergeRawAgentSpecs(loadRecursive(basePath, options, ancestors, watched), spec)
}

function parseRawAgentSpec(path: string, input: YamlValue): RawAgentSpec {
  const data = yamlMap(input, path)
  rejectUnknownKeys(data, path, TOP_KEYS, 'section')
  const version = String(data.version ?? DEFAULT_AGENT_SPEC_VERSION)
  if (!SUPPORTED_AGENT_SPEC_VERSIONS.includes(version as typeof DEFAULT_AGENT_SPEC_VERSION)) throw new AgentSpecError(`Unsupported agent spec version: ${version}`)
  const agent = yamlMap(data.agent ?? {}, `${path}.agent`)
  rejectUnknownKeys(agent, `${path}.agent`, AGENT_FIELDS, 'field')
  const scalar = (key: string): string | undefined => {
    if (!Object.hasOwn(agent, key) || agent[key] == null) return undefined
    if (typeof agent[key] === 'object') throw new AgentSpecError(`${path}.agent.${key} must be a scalar, not a mapping or list`)
    return String(agent[key])
  }
  const hasWhen = Object.hasOwn(agent, 'when_to_use'), hasDesc = Object.hasOwn(agent, 'description')
  if (hasWhen && hasDesc) {
    pendingDiagnostics = [...pendingDiagnostics, `${path}.agent: 'description' is deprecated for YAML agent specs; using 'when_to_use' and ignoring 'description'`]
  }
  const rawIso = scalar('isolation')
  if (rawIso !== undefined) { const err = agentSpecIsolationError(rawIso, `${path}.agent.isolation`); if (err !== undefined) throw new AgentSpecError(err) }
  const argsMap = agent.system_prompt_args == null ? {} : Object.fromEntries(Object.entries(yamlMap(agent.system_prompt_args, `${path}.agent.system_prompt_args`)).map(([k, v]) => [k, String(v)]))
  const maxDepth = Object.hasOwn(agent, 'max_depth')
    ? (() => { const n = typeof agent.max_depth === 'number' ? agent.max_depth : Number(agent.max_depth); if (!Number.isSafeInteger(n) || n < 0) throw new AgentSpecError(`${path}.agent.max_depth must be a non-negative safe integer`); return n })()
    : INHERIT
  return {
    version, sourcePath: path, extend: scalar('extend'), name: scalar('name') ?? INHERIT,
    systemPrompt: scalar('system_prompt') ?? INHERIT,
    systemPromptPath: Object.hasOwn(agent, 'system_prompt_path') ? resolve(dirname(path), String(agent.system_prompt_path)) : INHERIT,
    systemPromptArgs: argsMap,
    model: Object.hasOwn(agent, 'model') ? (agent.model === null ? null : String(agent.model)) : INHERIT,
    whenToUse: hasWhen ? (agent.when_to_use === null ? null : String(agent.when_to_use)) : hasDesc ? (agent.description === null ? null : String(agent.description)) : INHERIT,
    tools: stringListField(agent, 'tools', path), allowedTools: stringListField(agent, 'allowed_tools', path),
    excludeTools: stringListField(agent, 'exclude_tools', path), subagents: parseSubagents(agent, path),
    maxDepth, isolation: rawIso ?? INHERIT,
  }
}

function rejectUnknownKeys(map: YamlMap, source: string, recognized: ReadonlySet<string>, kind: 'field' | 'section'): void {
  for (const key of Object.keys(map)) {
    if (!recognized.has(key)) throw new AgentSpecError(`${source} contains unknown agent-spec ${kind} '${key}' (recognized: ${[...recognized].sort().join(', ')})`)
  }
}

function mergeRawAgentSpecs(base: RawAgentSpec, child: RawAgentSpec): RawAgentSpec {
  const pick = <T>(b: T, c: T): T => (c === INHERIT ? b : c)
  return {
    version: child.version, sourcePath: child.sourcePath, extend: undefined,
    name: pick(base.name, child.name), systemPrompt: pick(base.systemPrompt, child.systemPrompt),
    systemPromptPath: pick(base.systemPromptPath, child.systemPromptPath),
    systemPromptArgs: { ...base.systemPromptArgs, ...child.systemPromptArgs },
    model: pick(base.model, child.model), whenToUse: pick(base.whenToUse, child.whenToUse),
    tools: pick(base.tools, child.tools), allowedTools: pick(base.allowedTools, child.allowedTools),
    excludeTools: pick(base.excludeTools, child.excludeTools),
    subagents: child.subagents === INHERIT ? base.subagents : { ...(base.subagents === INHERIT ? {} : base.subagents), ...child.subagents },
    maxDepth: pick(base.maxDepth, child.maxDepth), isolation: pick(base.isolation, child.isolation),
  }
}

function stringListField(agent: YamlMap, field: string, source: string): Inherit | readonly string[] | null {
  if (!Object.hasOwn(agent, field)) return INHERIT
  const v = agent[field]
  if (v === null) return null
  if (Array.isArray(v)) return v.map(String)
  if (typeof v === 'object') throw new AgentSpecError(`${source}.agent.${field} must be a list, scalar, or null`)
  return [String(v)]
}

function parseSubagents(agent: YamlMap, path: string): Inherit | Readonly<Record<string, SubagentSpec>> {
  const raw = agent.subagents
  if (!Object.hasOwn(agent, 'subagents') || raw == null) return INHERIT
  const entries: Record<string, SubagentSpec> = {}
  for (const [name, entry] of Object.entries(yamlMap(raw, `${path}.agent.subagents`))) {
    const src = `${path}.agent.subagents.${name}`
    if (entry !== null && !Array.isArray(entry) && typeof entry === 'object') {
      const map = entry as YamlMap
      rejectUnknownKeys(map, src, SUBAGENT_FIELDS, 'field')
      if (!Object.hasOwn(map, 'path') || typeof map.path !== 'string' || !map.path.trim()) throw new AgentSpecError(`${src} must declare a non-empty string 'path'`)
      entries[name] = Object.freeze({ path: resolve(dirname(path), map.path), description: String(map.description ?? '') })
    } else if (typeof entry === 'string') {
      if (!entry.trim()) throw new AgentSpecError(`${src} must declare a non-empty string 'path'`)
      entries[name] = Object.freeze({ path: resolve(dirname(path), entry), description: '' })
    } else throw new AgentSpecError(`${src} must be a mapping with a 'path' field or a relative path string`)
  }
  return entries
}
