// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, readdir, readFile, rename, rm } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'

import type { AgentDefinition } from '../agents/definitions.js'
import { isMissingFileError } from '../core/atomicFs.js'
import { ValidationError } from '../core/errors.js'
import { errorMessage, isRecord } from '../core/parse.js'
import { ToolRegistry, type ToolExecutionContext } from '../executors/toolRegistry.js'
import { touchesSkillHooks } from '../extensions/autoHooks.js'
import { lintHarness, renderLintReport, type HarnessLintFinding } from '../extensions/harnessLint.js'
import { isStrictDescendant, parseSkillMarkdown, type Skill, type SkillRegistry } from '../extensions/skills.js'
import type { SearchHit, SearchOptions } from '../session/search.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { optionalBoolean, optionalInteger, optionalString, optionalStringArray, requiredString } from './inputs.js'
import { WorkspacePathResolver } from './pathSafety.js'
import { sArr, sBool, sEnum, sInt, sRec, sStr, toolDef } from './schemaKit.js'

type Awaitable<T> = Promise<T> | T
export type MixtureMember = (prompt: string) => Awaitable<unknown>
export interface MixtureOfAgentsConfig { readonly members: Readonly<Record<string, MixtureMember>>; readonly synthesizer?: MixtureMember; readonly voting: boolean }
export interface ConfigureMixtureOfAgentsOptions { readonly synthesizer?: MixtureMember; readonly voting?: boolean }
export interface MixtureOfAgentsInvocation { readonly members?: readonly string[]; readonly prompt: string; readonly synthesise?: boolean }

let configuredMixture: MixtureOfAgentsConfig = { members: {}, voting: false }
export function configureMixtureOfAgents(members: Readonly<Record<string, MixtureMember>> | undefined = undefined, options: ConfigureMixtureOfAgentsOptions = {}): void {
  configuredMixture = { members: { ...(members ?? {}) }, voting: options.voting ?? false, ...(options.synthesizer === undefined ? {} : { synthesizer: options.synthesizer }) }
}
export const getMixtureOfAgentsConfig = (): MixtureOfAgentsConfig => ({
  members: { ...configuredMixture.members }, voting: configuredMixture.voting,
  ...(configuredMixture.synthesizer === undefined ? {} : { synthesizer: configuredMixture.synthesizer }),
})

/** Fan one prompt out to the configured members in parallel and optionally vote or synthesise. */
export async function mixtureOfAgents(invocation: MixtureOfAgentsInvocation, config: MixtureOfAgentsConfig = getMixtureOfAgentsConfig()): Promise<JsonObject> {
  if (Object.keys(config.members).length === 0) return { error: 'no MoA members configured', members: [], answers: {} }
  const names = invocation.members === undefined ? Object.keys(config.members) : [...invocation.members]
  const answers: Record<string, string> = Object.fromEntries(await Promise.all(names.map(async (name): Promise<[string, string]> => {
    const member = config.members[name]
    if (member === undefined) return [name, `[unknown member '${name.replaceAll("'", "\\'")}']`]
    try { return [name, String(await member(invocation.prompt))] } catch (error) { return [name, `[error: ${errorMessage(error)}]`] }
  })))
  const result: JsonObject = { members: names, answers }
  if (config.voting) { const voted = majorityAnswer(answers); if (voted !== undefined) result.voted = voted }
  if ((invocation.synthesise ?? true) && config.synthesizer !== undefined && Object.keys(answers).length > 0) {
    try { result.final = String(await config.synthesizer(`Combine these answers:\n${Object.entries(answers).map(([n, a]) => `[${n}] ${a}`).join('\n')}`)) }
    catch (error) { result.final_error = errorMessage(error) }
  }
  return result
}

export interface SessionSearchRequest { readonly agentId?: string; readonly callerSessionId?: string; readonly limit: number; readonly query: string; readonly sessionId?: string }
export interface SessionSearchPort { search(request: SessionSearchRequest): Awaitable<JsonObject> }
export interface IndexedSessionSearchPort { search(query: string, options?: SearchOptions): Awaitable<readonly SearchHit[]> }
export interface HistorySessionSearchPort { search(query: string, options?: { readonly agentId?: string; readonly limit?: number; readonly sessionId?: string }): Awaitable<JsonObject> }

let configuredSessionSearch: SessionSearchPort | undefined
export const setSessionSearchPort = (port: SessionSearchPort | undefined): void => { configuredSessionSearch = port }
export const getSessionSearchPort = (): SessionSearchPort | undefined => configuredSessionSearch

export const sessionSearchPortFromIndex = (index: IndexedSessionSearchPort): SessionSearchPort => ({
  async search(r) {
    const hits = await index.search(r.query, { k: r.limit, ...(r.agentId === undefined ? {} : { agentId: r.agentId }), ...(r.sessionId === undefined ? {} : { sessionId: r.sessionId }) })
    return { query: r.query, count: hits.length, hits: hits.map(h => ({ session_id: h.sessionId, turn_id: h.turnId, agent_id: h.agentId, prompt: h.prompt, response: h.response, score: Math.round(h.score * 10_000) / 10_000, timestamp: h.timestamp })) }
  },
})

export const sessionSearchPortFromHistory = (history: HistorySessionSearchPort): SessionSearchPort => ({
  search: r => history.search(r.query, { limit: r.limit, ...(r.agentId === undefined ? {} : { agentId: r.agentId }), ...(r.sessionId === undefined ? {} : { sessionId: r.sessionId }) }),
})

export interface SkillCatalog { all(): Awaitable<readonly Skill[]>; get(name: string): Awaitable<Skill | undefined> }
export interface SkillManageRequest { readonly action: string; readonly description: string; readonly files?: Readonly<Record<string, string>>; readonly instructions: string; readonly name: string; readonly tags: readonly string[]; readonly version: string }
export interface SkillManagementStore extends SkillCatalog { manage(request: SkillManageRequest): Awaitable<JsonObject> }
export interface SkillBundleStoreOptions { readonly directory: string; readonly registry?: SkillRegistry }

/** File-backed SKILL.md store for hosts that intentionally expose authoring. */
export class SkillBundleStore implements SkillManagementStore {
  readonly directory: string
  private readonly paths: WorkspacePathResolver
  private readonly registry: SkillRegistry | undefined

  constructor(options: SkillBundleStoreOptions) {
    this.directory = resolve(options.directory)
    this.paths = new WorkspacePathResolver(this.directory)
    this.registry = options.registry
  }

  async all(): Promise<readonly Skill[]> {
    const loaded = await Promise.all((await skillMarkdownFiles(this.directory)).map(async p => {
      try { return parseSkillMarkdown(await readFile(p, 'utf8'), p) } catch { return undefined }
    }))
    return loaded.filter((s): s is Skill => s !== undefined).sort((a, b) => a.metadata.name.localeCompare(b.metadata.name))
  }

  async get(name: string): Promise<Skill | undefined> {
    if (!isValidSkillName(name)) return undefined
    const path = await this.paths.resolve(join(name, 'SKILL.md'))
    try { return parseSkillMarkdown(await readFile(path, 'utf8'), path) }
    catch (error) { if (isMissingFileError(error)) return undefined; throw error }
  }

  async manage(request: SkillManageRequest): Promise<JsonObject> {
    assertValidSkillName(request.name)
    const path = await this.paths.resolve(join(request.name, 'SKILL.md'))
    if (request.action === 'delete') {
      const checkedPath = await this.paths.recheck(path)
      try { await rm(checkedPath) }
      catch (error) { if (isMissingFileError(error)) return { ok: false, name: request.name, error: 'not_found' }; throw error }
      const result: JsonObject = { ok: true, name: request.name, deleted: checkedPath, action: request.action }
      if (this.registry !== undefined) {
        result.registry_updated = false
        result.registry_error = 'SkillRegistry has no public removal API; rebuild or replace the host registry to evict this skill.'
      }
      return result
    }
    if (request.action !== 'create' && request.action !== 'update') return { ok: false, error: `unknown action ${JSON.stringify(request.action)}` }
    if (touchesSkillHooks(dirname(path), Object.keys(request.files ?? {}))) return { ok: false, name: request.name, error: 'Skills with hooks can only be installed or changed by the user, because hooks run by themselves.' }
    const content = skillMarkdown(request)
    const findings = lintHarness([{ path, content, bundleFiles: Object.keys(request.files ?? {}), includeInstalledFiles: true }])
    const files: Array<{ path: string; content: string }> = []
    for (const [file, body] of Object.entries(request.files ?? {})) {
      try {
        const target = await this.paths.resolve(join(request.name, file))
        if (!isStrictDescendant(dirname(path), target) || target === path) throw new Error('not inside this skill bundle')
        files.push({ path: target, content: body })
      } catch (error) {
        findings.push({ code: 'bundle-file-invalid', severity: 'fail', path, message: `Cannot ship '${file}': ${errorMessage(error)}`, fixHint: 'Use regular files contained by this skill bundle, not traversal paths or escaping symlinks.' })
      }
    }
    if (findings.some(f => f.severity === 'fail')) return rejectedSkillLint(findings)
    const targets: Array<{ path: string; content: string }> = []
    for (const file of files) targets.push({ path: await this.paths.recheck(file.path), content: file.content })
    targets.push({ path: await this.paths.recheck(path), content })
    await writeBundle(targets)
    const result: JsonObject = { ok: true, name: request.name, path, action: request.action }
    if (this.registry !== undefined) {
      try { this.registry.register(parseSkillMarkdown(content, path)); result.registry_updated = true }
      catch (error) { result.registry_updated = false; result.registry_error = errorMessage(error) }
    }
    return skillLintSuccess(result, findings)
  }
}

let configuredSkillRegistry: SkillRegistry | undefined
export const setSkillRegistry = (registry: SkillRegistry | undefined): void => { configuredSkillRegistry = registry }
export const getSkillRegistry = (): SkillRegistry | undefined => configuredSkillRegistry
export const skillCatalogFromRegistry = (registry: SkillRegistry): SkillCatalog => ({ all: () => registry.all(), get: name => registry.get(name) })

export interface AgentMetaToolsOptions { readonly mixture?: MixtureOfAgentsConfig; readonly sessionSearch?: SessionSearchPort; readonly skillRegistry?: SkillRegistry; readonly skillStore?: SkillManagementStore }

export const MIXTURE_OF_AGENTS_DEFINITION: ToolDefinition = toolDef('mixture_of_agents', 'Fan one prompt out to configured agent members and optionally vote or synthesize the real responses.', { prompt: sStr(), members: sArr(sStr()), synthesise: sBool(undefined, { default: true }) }, ['prompt'])
export const SESSION_SEARCH_DEFINITION: ToolDefinition = toolDef('session_search', "Search this session's full history, including older turns that compaction summarized out of your context (they are archived verbatim). Use it to recover exact values, paths, errors or decisions the summary lost. Matches words case-insensitively; defaults to the current session.", { query: sStr(), limit: sInt(undefined, { minimum: 1, default: 5 }), agent_id: sStr(), session_id: sStr() }, ['query'])
export const SKILLS_LIST_DEFINITION: ToolDefinition = toolDef('skills_list', 'List skills from the configured SkillRegistry or explicit skill store. Search uses transparent lexical matching.', { search: sStr() })
export const SKILL_VIEW_DEFINITION: ToolDefinition = toolDef('skill_view', 'Read one skill from the configured SkillRegistry or explicit skill store.', { name: sStr() }, ['name'])
export const AGENT_META_SKILL_MANAGE_DEFINITION: ToolDefinition = toolDef('skill_manage', 'Create, update, or delete a skill only through a host-provided writable skill store. Create/update lint the full proposed bundle first; fix every failure in the returned report. Warnings accompany success.', {
  action: sEnum(['create', 'update', 'delete']), name: sStr(), instructions: sStr(),
  files: sRec('Additional UTF-8 files keyed by paths relative to SKILL.md, such as scripts/check.ts.', { additionalProperties: { type: 'string' } }),
  description: sStr(), version: sStr(undefined, { default: '0.1.0' }), tags: sArr(sStr()),
}, ['action', 'name'])

export const AGENT_META_TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  MIXTURE_OF_AGENTS_DEFINITION, SESSION_SEARCH_DEFINITION, SKILLS_LIST_DEFINITION, SKILL_VIEW_DEFINITION, AGENT_META_SKILL_MANAGE_DEFINITION,
]

export const SESSION_SEARCH_GUIDANCE = 'When the conversation starts with a compaction summary, or you need an exact value, path, error message, command or decision from earlier in this session that is no longer in your context, call session_search with a few distinctive words before guessing or asking the user to repeat it. The archive holds the replaced turns verbatim.'
const READ_ONLY_CAPS = { concurrencySafe: true, destructive: false, openWorld: false, readOnly: true } as const

export function registerAgentMetaTools(registry: ToolRegistry, options: AgentMetaToolsOptions = {}, agentId = 'default'): void {
  registry.register(MIXTURE_OF_AGENTS_DEFINITION, i => mixtureOfAgentsTool(i, options), agentId)
  registry.register(SESSION_SEARCH_DEFINITION, (i, c) => sessionSearchTool(i, c, options), agentId)
  registry.register(SKILLS_LIST_DEFINITION, i => skillsListTool(i, options), agentId)
  registry.register(SKILL_VIEW_DEFINITION, i => skillViewTool(i, options), agentId)
  registry.register(AGENT_META_SKILL_MANAGE_DEFINITION, i => skillManageTool(i, options), agentId)
}

export const registerSessionSearchTool = (registry: ToolRegistry, port: SessionSearchPort, agentId = 'default'): void => {
  registry.replace(SESSION_SEARCH_DEFINITION, (i, c) => sessionSearchTool(i, c, { sessionSearch: port }), agentId, READ_ONLY_CAPS, SESSION_SEARCH_GUIDANCE)
}

export function registerSkillCatalogTools(registry: ToolRegistry, skillRegistry: SkillRegistry, agentId = 'default'): void {
  const options: AgentMetaToolsOptions = { skillRegistry }
  registry.register(SKILLS_LIST_DEFINITION, i => skillsListTool(i, options), agentId, READ_ONLY_CAPS)
  registry.register(SKILL_VIEW_DEFINITION, i => skillViewTool(i, options), agentId, READ_ONLY_CAPS)
}

export function addLearningToolsToBuiltinAgents(definitions: Map<string, AgentDefinition>, names: readonly string[]): void {
  for (const [name, def] of definitions) {
    if (def.source !== 'built-in' || def.tools.length === 0) continue
    const admitted = names.filter(t => !def.excludeTools.includes(t))
    if (admitted.length > 0) {
      definitions.set(name, { ...def, tools: [...new Set([...def.tools, ...admitted])], allowedTools: def.allowedTools === null ? null : [...new Set([...def.allowedTools, ...admitted])] })
    }
  }
}

export const mixtureOfAgentsTool = (inputs: JsonObject, options: AgentMetaToolsOptions = {}): Promise<JsonObject> =>
  mixtureOfAgents({ prompt: requiredString(inputs, 'prompt'), members: optionalStringArray(inputs, 'members'), synthesise: optionalBoolean(inputs, 'synthesise', true) }, options.mixture ?? getMixtureOfAgentsConfig())

export async function sessionSearchTool(inputs: JsonObject, context: ToolExecutionContext, options: AgentMetaToolsOptions = {}): Promise<JsonObject> {
  const port = options.sessionSearch ?? getSessionSearchPort()
  if (port === undefined) return { error: 'no session searcher configured', hits: [] }
  const limit = optionalInteger(inputs, 'limit', 5)
  if (limit < 1) throw new ValidationError('limit', 'must be at least 1', limit)
  const agentId = optionalString(inputs, 'agent_id'), sessionId = optionalString(inputs, 'session_id')
  const callerSessionId = typeof context?.sessionId === 'string' && context.sessionId ? context.sessionId : undefined
  return port.search({ query: requiredString(inputs, 'query'), limit, ...(agentId === undefined ? {} : { agentId }), ...(sessionId === undefined ? {} : { sessionId }), ...(callerSessionId === undefined ? {} : { callerSessionId }) })
}

export async function skillsListTool(inputs: JsonObject, options: AgentMetaToolsOptions = {}): Promise<JsonObject> {
  const catalog = resolveSkillCatalog(options)
  if (catalog === undefined) return { error: 'no skill registry configured', skills: [] }
  const search = optionalString(inputs, 'search'), skills = await catalog.all()
  if (search === undefined || !search.trim()) return { count: skills.length, skills: skills.map(s => skillMetadataRecord(s)) }
  const matches = rankSkills(skills, search, 20)
  return { count: matches.length, skills: matches.map(m => skillMetadataRecord(m.skill, m.score)), query: search, match_strategy: 'lexical' }
}

export async function skillViewTool(inputs: JsonObject, options: AgentMetaToolsOptions = {}): Promise<JsonObject> {
  const name = requiredString(inputs, 'name'), catalog = resolveSkillCatalog(options)
  if (catalog === undefined) return { error: 'no skill registry configured', name }
  const exact = await catalog.get(name)
  if (exact !== undefined) return { name: exact.metadata.name, version: exact.metadata.version, description: exact.metadata.description, tags: [...exact.metadata.tags], instructions: exact.instructions, source_path: exact.sourcePath }
  return { candidates: rankSkills(await catalog.all(), name, 5).map(m => m.skill.metadata.name), error: 'not_found', name }
}

export async function skillManageTool(inputs: JsonObject, options: AgentMetaToolsOptions = {}): Promise<JsonObject> {
  if (options.skillStore === undefined) return { ok: false, error: 'no writable skill store configured; the host must provide SkillManagementStore explicitly' }
  const files = skillBundleFiles(inputs.files)
  const request: SkillManageRequest = {
    action: requiredString(inputs, 'action'), name: requiredString(inputs, 'name'),
    instructions: optionalString(inputs, 'instructions') ?? '', description: optionalString(inputs, 'description') ?? '',
    version: optionalString(inputs, 'version') ?? '0.1.0', tags: optionalStringArray(inputs, 'tags'), ...(files === undefined ? {} : { files }),
  }
  if ((request.action !== 'create' && request.action !== 'update') || options.skillStore instanceof SkillBundleStore) return options.skillStore.manage(request)
  assertValidSkillName(request.name)
  const findings = lintHarness([{ path: join(request.name, 'SKILL.md'), content: skillMarkdown(request), bundleFiles: Object.keys(files ?? {}) }])
  if (findings.some(f => f.severity === 'fail')) return rejectedSkillLint(findings)
  return skillLintSuccess(await options.skillStore.manage(request), findings)
}

function skillBundleFiles(value: unknown): Readonly<Record<string, string>> | undefined {
  if (value === undefined) return undefined
  if (!isRecord(value)) throw new ValidationError('files', 'must be an object of relative file paths to UTF-8 contents', value)
  const out: Record<string, string> = {}
  for (const [path, content] of Object.entries(value)) {
    if (typeof content !== 'string') throw new ValidationError('files', `file '${path}' must have string contents`, content)
    out[path] = content
  }
  return out
}

const rejectedSkillLint = (findings: readonly HarnessLintFinding[]): JsonObject => ({ ok: false, error: 'harness_lint_failed', report: renderLintReport(findings), findings: findings.map(f => ({ ...f })) })
const skillLintSuccess = (result: JsonObject, findings: readonly HarnessLintFinding[]): JsonObject =>
  result.ok !== true || !findings.length ? result : { ...result, warnings: findings.filter(f => f.severity === 'warn').map(f => ({ ...f })), report: renderLintReport(findings) }

function resolveSkillCatalog(options: AgentMetaToolsOptions): SkillCatalog | undefined {
  if (options.skillRegistry !== undefined) return skillCatalogFromRegistry(options.skillRegistry)
  if (options.skillStore !== undefined) return options.skillStore
  const registry = getSkillRegistry()
  return registry === undefined ? undefined : skillCatalogFromRegistry(registry)
}

function majorityAnswer(answers: Readonly<Record<string, string>>): string | undefined {
  const counts = new Map<string, number>()
  let voted: string | undefined, largest = 0
  for (const answer of Object.values(answers)) {
    const normalized = answer.split(/\s+/).join(' ').trim().toLocaleLowerCase()
    const count = (counts.get(normalized) ?? 0) + 1
    counts.set(normalized, count)
    if (count > largest) { voted = normalized; largest = count }
  }
  return voted
}

const skillMetadataRecord = (s: Skill, score?: number): JsonObject => ({ name: s.metadata.name, version: s.metadata.version, description: s.metadata.description, tags: [...s.metadata.tags], ...(score === undefined ? {} : { score: Math.round(score * 1000) / 1000 }) })
const normalizeText = (v: string): string => v.toLocaleLowerCase().trim().replace(/\s+/g, ' ')

function rankSkills(skills: readonly Skill[], query: string, limit: number): Array<{ readonly skill: Skill; readonly score: number }> {
  const normalizedQuery = normalizeText(query)
  if (!normalizedQuery) return []
  const terms = normalizedQuery.split(' ').filter(Boolean), denom = 4 * Math.max(1, terms.length)
  const scored: Array<{ skill: Skill; score: number }> = []
  for (const skill of skills) {
    const name = normalizeText(skill.metadata.name)
    let score = 0
    if (name === normalizedQuery) score = 1
    else {
      const description = normalizeText(skill.metadata.description), tags = skill.metadata.tags.map(normalizeText)
      let instructions: string | undefined, sum = 0
      for (const term of terms) {
        if (name.includes(term)) sum += 4
        else if (tags.some(t => t.includes(term))) sum += 2
        else if (description.includes(term) || (instructions ??= normalizeText(skill.instructions)).includes(term)) sum += 1
      }
      score = sum > 0 ? sum / denom : 0
    }
    if (score > 0) scored.push({ skill, score })
  }
  return scored.sort((a, b) => b.score - a.score || a.skill.metadata.name.localeCompare(b.skill.metadata.name)).slice(0, limit)
}

const skillMarkdown = (r: SkillManageRequest): string =>
  `---\nname: ${JSON.stringify(r.name)}\ndescription: ${JSON.stringify(r.description)}\nversion: ${JSON.stringify(r.version)}\ntags: ${JSON.stringify(r.tags)}\n---\n\n${r.instructions}`

async function skillMarkdownFiles(directory: string): Promise<string[]> {
  let entries
  try { entries = await readdir(directory, { encoding: 'utf8', withFileTypes: true }) }
  catch (error) { if (isMissingFileError(error)) return []; throw error }
  const dirs: Promise<string[]>[] = [], paths: string[] = []
  for (const entry of entries) {
    const path = join(directory, entry.name)
    if (entry.isDirectory()) dirs.push(skillMarkdownFiles(path))
    else if (entry.isFile() && entry.name === 'SKILL.md') paths.push(path)
  }
  for (const nested of await Promise.all(dirs)) paths.push(...nested)
  return paths
}

const isValidSkillName = (name: string): boolean => Boolean(name) && !name.includes('/') && !name.includes('\\') && !name.includes('..') && !name.startsWith('.')
const assertValidSkillName = (name: string): void => { if (!isValidSkillName(name)) throw new ValidationError('name', 'must be a non-empty skill name without path traversal', name) }

async function writeBundle(targets: readonly { readonly path: string; readonly content: string }[]): Promise<void> {
  const staged: Array<{ path: string; temporary: string }> = []
  try {
    for (const target of targets) {
      await mkdir(dirname(target.path), { recursive: true })
      const temporary = join(dirname(target.path), `.${crypto.randomUUID()}.tmp`)
      staged.push({ path: target.path, temporary })
      await Bun.write(temporary, target.content)
    }
    const swapped: Array<{ path: string; previous: Buffer | undefined }> = []
    try {
      for (const { path, temporary } of staged) {
        const previous = await readFile(path).catch(error => { if (isMissingFileError(error)) return undefined; throw error })
        await rename(temporary, path)
        swapped.push({ path, previous })
      }
    } catch (error) {
      for (const { path, previous } of swapped.reverse()) {
        if (previous === undefined) await rm(path, { force: true })
        else {
          const rollbackTmp = join(dirname(path), `.${crypto.randomUUID()}.tmp`)
          try { await Bun.write(rollbackTmp, previous); await rename(rollbackTmp, path) } finally { await rm(rollbackTmp, { force: true }) }
        }
      }
      throw error
    }
  } finally { for (const { temporary } of staged) await rm(temporary, { force: true }) }
}
