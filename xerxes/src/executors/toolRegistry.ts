// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isPluginToolName } from '../agents/toolPatterns.js'
import { FunctionExecutionError, ValidationError } from '../core/errors.js'
import { errorMessage } from '../core/parse.js'
import type { BoundCommandSandbox } from '../security/commandSandbox.js'
import { LENT_FILE_READERS, withHiddenFolders } from '../security/hiddenFolders.js'
import { isReadOnlyInvocation } from '../security/shellAnalysis.js'
import { validateToolArguments } from '../runtime/argumentValidation.js'
import type { ChatMessage } from '../types/messages.js'
import type { JsonObject, ToolCall, ToolDefinition } from '../types/toolCalls.js'

export { errorMessage }

export interface ToolExecutionContext {
  readonly agentId?: string; readonly metadata: Record<string, unknown>; readonly sessionId?: string
  readonly wakeSignal?: AbortSignal; readonly commandSandbox?: BoundCommandSandbox
  /** Private folders the calling agent may not see; its commands run without them and its searches pass them by. */
  readonly hiddenFolders?: readonly string[]
  /** Files in those folders that the person lets this agent read, for now. */
  readonly lentFiles?: readonly string[]
  /** Tool names already in this request; ToolSearchTool never ranks them. */
  readonly visibleToolNames?: readonly string[]
  /** Lean turns send a smaller core than deferred loading, so every tool outside visibleToolNames is loadable. */
  readonly loadHidden?: boolean
}

export interface ToolCapabilities {
  readonly concurrencySafe: boolean; readonly defer: boolean; readonly interruptBehavior: 'block' | 'cancel'
  readonly destructive: boolean; readonly maxResultBytes: number; readonly openWorld: boolean; readonly readOnly: boolean
}

export const DEFAULT_MAX_TOOL_RESULT_BYTES = 32_768
export const DEFAULT_TOOL_CAPABILITIES: ToolCapabilities = Object.freeze({
  concurrencySafe: false, defer: true, interruptBehavior: 'cancel', destructive: true,
  maxResultBytes: DEFAULT_MAX_TOOL_RESULT_BYTES, openWorld: true, readOnly: false,
})
/** The core sent on every turn under deferred loading; everything else loads through ToolSearchTool. */
export const ALWAYS_LOADED_TOOL_NAMES: ReadonlySet<string> = Object.freeze(new Set([
  'ApplyPatchTool', 'AskUserQuestionTool', 'FileEditTool', 'GlobTool', 'GrepTool', 'ListDir', 'ReadFile', 'TodoWriteTool', 'ToolSearchTool', 'WriteFile', 'check_command', 'exec_command',
]))
/**
 * Harness-control tools stay loaded, outside the core budget, when their host registration declares `defer: false`:
 * mode switches must work in the round they are needed (plan exit cannot wait on a search), and goal rounds must be
 * able to report progress. Every other tool's own `defer` declaration is ignored under deferred loading.
 */
export const HARNESS_CONTROL_TOOL_NAMES: ReadonlySet<string> = Object.freeze(new Set([
  'EnterPlanModeTool', 'ExitPlanModeTool', 'SetInteractionModeTool',
]))
/** Delegation is a core capability: when registered for the agent, these stay loaded so orchestration guidance applies. */
export const DELEGATION_CORE_TOOL_NAMES: ReadonlySet<string> = Object.freeze(new Set(['AgentTool', 'AwaitAgents', 'SkillTool', 'SpawnAgents']))
/** Loaded without a search while the session has a goal; create_goal stays deferred. */
export const ACTIVE_GOAL_TOOL_NAMES: readonly string[] = Object.freeze(['get_goal', 'update_goal'])
export const TOOL_SEARCH_LOADED_KEY = 'loaded_tool'

const TOOL_SEARCH_LOADED_PATTERN = new RegExp(`"${TOOL_SEARCH_LOADED_KEY}"\\s*:\\s*"([^"\\\\]{1,120})"`, 'g')
const MAX_DEFERRED_DESCRIPTION_CHARACTERS = 160
const SHELL_TOOL_NAMES: ReadonlySet<string> = new Set(['exec_command'])
const FOREIGN_TOOL_ALIASES: Readonly<Record<string, readonly string[]>> = Object.freeze({
  websearch: ['GoogleSearch', 'DuckDuckGoSearch'], searchweb: ['GoogleSearch', 'DuckDuckGoSearch'],
  webextract: ['WebScraper'], webfetch: ['WebScraper'], fetchurl: ['WebScraper'],
  searchfiles: ['GrepTool', 'GlobTool'], grep: ['GrepTool'], glob: ['GlobTool'], ls: ['ListDir'],
  multiedit: ['ApplyPatchTool'], read: ['ReadFile'], write: ['WriteFile'], edit: ['FileEditTool'],
  patch: ['ApplyPatchTool'], applypatch: ['ApplyPatchTool'], delegatetask: ['AgentTool'], task: ['AgentTool'],
  agent: ['AgentTool'], executecode: ['exec_command'], terminal: ['exec_command'], bash: ['exec_command'],
  shell: ['exec_command'], todo: ['TodoWriteTool'], todowrite: ['TodoWriteTool'], browsernavigate: ['web.open'],
})

export interface DeferredToolSummary { readonly description: string; readonly name: string }
export interface ToolGuidanceSegment { readonly name: string; readonly text: string }
export type ToolHandler = (inputs: JsonObject, context: ToolExecutionContext, signal?: AbortSignal) => Promise<unknown> | unknown
export interface ToolExecutor { execute(call: ToolCall, context: ToolExecutionContext, signal?: AbortSignal): Promise<string> }
export interface ToolRegistryOptions {
  readonly deferredToolLoading?: boolean
  /** Under deferred loading, exactly these tools (plus plugin tools) stay loaded, whatever each tool declares. Defaults to ALWAYS_LOADED_TOOL_NAMES plus DELEGATION_CORE_TOOL_NAMES. */
  readonly coreToolNames?: Iterable<string>
  readonly onDuplicateRegistration?: (name: string, agentId: string) => void
}

interface RegisteredTool {
  readonly agentId: string; readonly capabilities: ToolCapabilities; readonly declaredCapabilities: boolean
  readonly definition: ToolDefinition; readonly guidance?: string; readonly handler: ToolHandler
}

export function resolveToolCapabilities(name: string, declared?: Partial<ToolCapabilities>): ToolCapabilities {
  return Object.freeze({
    concurrencySafe: declared?.concurrencySafe ?? DEFAULT_TOOL_CAPABILITIES.concurrencySafe,
    interruptBehavior: declared?.interruptBehavior ?? DEFAULT_TOOL_CAPABILITIES.interruptBehavior,
    defer: declared?.defer ?? !ALWAYS_LOADED_TOOL_NAMES.has(name),
    destructive: declared?.destructive ?? DEFAULT_TOOL_CAPABILITIES.destructive,
    maxResultBytes: declared?.maxResultBytes ?? DEFAULT_TOOL_CAPABILITIES.maxResultBytes,
    openWorld: declared?.openWorld ?? DEFAULT_TOOL_CAPABILITIES.openWorld,
    readOnly: declared?.readOnly ?? DEFAULT_TOOL_CAPABILITIES.readOnly,
  })
}

export function toolSearchLoadedNames(content: string): string[] {
  const names: string[] = []
  for (const m of content.matchAll(TOOL_SEARCH_LOADED_PATTERN)) if (m[1]) names.push(m[1])
  return names
}

export function revealedToolNames(messages: readonly ChatMessage[]): ReadonlySet<string> {
  const names = new Set<string>()
  for (const msg of messages) {
    if (msg.role !== 'tool' || msg.is_error === true) continue
    if (msg.added_tool_names?.length) { for (const n of msg.added_tool_names) if (n) names.add(n); continue }
    if (msg.name !== undefined && msg.name !== 'ToolSearchTool') continue
    for (const m of msg.content.matchAll(TOOL_SEARCH_LOADED_PATTERN)) if (m[1]) names.add(m[1])
  }
  return names
}

export class ToolRegistry implements ToolExecutor {
  readonly deferredToolLoading: boolean
  private readonly entries = new Map<string, RegisteredTool[]>()
  private readonly onDuplicateRegistration: (name: string, agentId: string) => void
  private readonly coreToolNames: ReadonlySet<string> | undefined

  constructor(options: ToolRegistryOptions = {}) {
    this.deferredToolLoading = options.deferredToolLoading ?? false
    this.coreToolNames = this.deferredToolLoading ? new Set(options.coreToolNames ?? [...ALWAYS_LOADED_TOOL_NAMES, ...DELEGATION_CORE_TOOL_NAMES]) : undefined
    this.onDuplicateRegistration = options.onDuplicateRegistration ?? ((name, agentId) => {
      console.warn(`ToolRegistry: duplicate registration of "${name}" for agent "${agentId}" is shadowed by the first handler; use replace() for intentional overrides`)
    })
  }

  register(definition: ToolDefinition, handler: ToolHandler, agentId = 'default', capabilities?: Partial<ToolCapabilities>, guidance?: string): void {
    const name = definition.function.name
    if (!name) throw new ValidationError('tool.name', 'must not be empty')
    const tools = this.entries.get(name) ?? []
    if (tools.some(e => e.agentId === agentId)) this.onDuplicateRegistration(name, agentId)
    tools.push(makeRegistered(definition, handler, agentId, capabilities, guidance))
    this.entries.set(name, tools)
  }

  replace(definition: ToolDefinition, handler: ToolHandler, agentId = 'default', capabilities?: Partial<ToolCapabilities>, guidance?: string): void {
    const name = definition.function.name
    if (!name) throw new ValidationError('tool.name', 'must not be empty')
    const tools = [...(this.entries.get(name) ?? [])]
    const reg = makeRegistered(definition, handler, agentId, capabilities, guidance)
    const idx = tools.findIndex(e => e.agentId === agentId)
    if (idx >= 0) tools[idx] = reg
    else tools.push(reg)
    this.entries.set(name, tools)
  }

  unregister(name: string, agentId = 'default'): boolean {
    const entries = this.entries.get(name)
    if (entries === undefined) return false
    const remaining = entries.filter(e => e.agentId !== agentId)
    if (remaining.length === entries.length) return false
    if (remaining.length) this.entries.set(name, remaining)
    else this.entries.delete(name)
    return true
  }

  definitions(agentId?: string): ToolDefinition[] {
    const out: ToolDefinition[] = []
    for (const entries of this.entries.values()) { const p = this.pick(entries, agentId); if (p) out.push(p.definition) }
    return out
  }

  get(name: string, agentId?: string): ToolHandler | undefined { return this.pick(this.entries.get(name) ?? [], agentId)?.handler }

  capabilities(name: string, agentId?: string, args?: Readonly<Record<string, unknown>>): ToolCapabilities {
    const declared = this.pick(this.entries.get(name) ?? [], agentId)?.capabilities ?? resolveToolCapabilities(name)
    return args === undefined ? declared : refineCapabilities(name, declared, args)
  }

  hasDeclaredCapabilities(name: string, agentId?: string): boolean {
    return this.pick(this.entries.get(name) ?? [], agentId)?.declaredCapabilities ?? false
  }

  /** Whether this tool's schema waits for ToolSearchTool. Under deferred loading the core set decides; otherwise the declared capability. */
  isDeferred(name: string, agentId?: string): boolean {
    const p = this.pick(this.entries.get(name) ?? [], agentId)
    return p !== undefined && this.deferredEntry(p)
  }

  private deferredEntry(p: RegisteredTool): boolean {
    const name = p.definition.function.name
    return this.coreToolNames
      ? !this.coreToolNames.has(name) && !isPluginToolName(name) && !(HARNESS_CONTROL_TOOL_NAMES.has(name) && !p.capabilities.defer)
      : p.capabilities.defer
  }

  deferredCatalog(agentId?: string): readonly DeferredToolSummary[] {
    const out: DeferredToolSummary[] = []
    for (const entries of this.entries.values()) {
      const p = this.pick(entries, agentId)
      if (p && this.deferredEntry(p)) out.push(Object.freeze({ name: p.definition.function.name, description: oneLine(p.definition.function.description) }))
    }
    return out.sort((a, b) => a.name.localeCompare(b.name))
  }

  definitionsForTranscript(messages: readonly ChatMessage[], agentId?: string): ToolDefinition[] {
    if (!this.deferredToolLoading) return this.definitions(agentId)
    const core: ToolDefinition[] = []
    const deferred = new Map<string, ToolDefinition>()
    for (const entries of this.entries.values()) {
      const p = this.pick(entries, agentId)
      if (!p) continue
      if (this.deferredEntry(p)) deferred.set(p.definition.function.name, p.definition)
      else core.push(p.definition)
    }
    for (const name of revealedToolNames(messages)) { const d = deferred.get(name); if (d) core.push(d) }
    return core
  }

  guidanceForTools(names: readonly string[], agentId?: string): readonly ToolGuidanceSegment[] {
    const segments: ToolGuidanceSegment[] = []
    for (const name of names) {
      const text = this.pick(this.entries.get(name) ?? [], agentId)?.guidance?.trim()
      if (text) segments.push({ name, text })
    }
    return segments
  }

  async execute(call: ToolCall, context: ToolExecutionContext, signal?: AbortSignal): Promise<string> {
    if (signal?.aborted) throw new FunctionExecutionError(call.function.name, 'cancelled before execution')
    const registered = this.pick(this.entries.get(call.function.name) ?? [], context.agentId)
    if (!registered) {
      const visible = this.definitions(context.agentId).map(e => e.function.name)
      const suggestion = suggestRegisteredToolName(call.function.name, visible)
      const deferredNote = suggestion !== undefined && this.deferredToolLoading && this.isDeferred(suggestion, context.agentId)
        ? ' (load its schema first with ToolSearchTool)' : ''
      throw new FunctionExecutionError(call.function.name, `is not registered${suggestion === undefined ? '' : `; did you mean "${suggestion}"${deferredNote}?`}`)
    }
    const validation = validateToolArguments(call.function.name, call.function.arguments, registered.definition.function.parameters)
    if (!validation.ok) throw new FunctionExecutionError(call.function.name, validation.error)
    try { return serializeToolResult(await withHiddenFolders(context.hiddenFolders, () => registered.handler(validation.coerced ?? call.function.arguments, context, signal), LENT_FILE_READERS.has(call.function.name) ? context.lentFiles : undefined)) }
    catch (error) {
      if (error instanceof FunctionExecutionError) throw error
      throw new FunctionExecutionError(call.function.name, errorMessage(error), error)
    }
  }

  private pick(entries: readonly RegisteredTool[], agentId?: string): RegisteredTool | undefined {
    if (agentId) { const m = entries.find(e => e.agentId === agentId); if (m) return m }
    return entries.find(e => e.agentId === 'default')
  }
}

function makeRegistered(definition: ToolDefinition, handler: ToolHandler, agentId: string, capabilities?: Partial<ToolCapabilities>, guidance?: string): RegisteredTool {
  return {
    agentId, capabilities: resolveToolCapabilities(definition.function.name, capabilities),
    declaredCapabilities: capabilities !== undefined, definition, ...(guidance === undefined ? {} : { guidance }), handler,
  }
}

export function renderToolGuidance(segments: readonly ToolGuidanceSegment[]): string {
  const byText = new Map<string, string[]>()
  for (const s of segments) {
    const text = s.text.trim()
    let names = byText.get(text)
    if (!names) { names = []; byText.set(text, names) }
    names.push(s.name)
  }
  return [...byText].map(([text, names]) => `[Tool usage: ${names.join(', ')}]\n${text}`).join('\n\n')
}

function oneLine(description: string): string {
  const first = description.split('\n', 1)[0]?.trim() ?? ''
  return first.length > MAX_DEFERRED_DESCRIPTION_CHARACTERS ? `${first.slice(0, MAX_DEFERRED_DESCRIPTION_CHARACTERS - 1).trimEnd()}…` : first
}

export function serializeToolResult(value: unknown): string {
  if (typeof value === 'string') return value
  if (value === undefined) return ''
  try { return JSON.stringify(value) }
  catch (error) { throw new ValidationError('tool_result', 'must be JSON serializable', value, { cause: errorMessage(error) }) }
}

function refineCapabilities(name: string, declared: ToolCapabilities, args: Readonly<Record<string, unknown>>): ToolCapabilities {
  if (declared.concurrencySafe || !SHELL_TOOL_NAMES.has(name) || args.stdin !== undefined) return declared
  const command = typeof args.cmd === 'string' ? args.cmd : undefined
  if (!command) return declared
  let argv: readonly string[] = []
  if (args.args !== undefined) {
    if (!Array.isArray(args.args) || !args.args.every((v): v is string => typeof v === 'string')) return declared
    argv = args.args
  }
  return isReadOnlyInvocation(command, argv) ? Object.freeze({ ...declared, concurrencySafe: true }) : declared
}

const normalizeToolKey = (name: string): string => name.replace(/[_-]+/g, '').toLowerCase()

function suggestRegisteredToolName(requested: string, candidates: readonly string[]): string | undefined {
  const key = normalizeToolKey(requested.trim())
  if (!key) return undefined
  for (const c of candidates) if (normalizeToolKey(c) === key) return c
  const aliases = FOREIGN_TOOL_ALIASES[key]
  if (aliases !== undefined) { const v = aliases.find(a => candidates.includes(a)); if (v !== undefined) return v }
  if (key.length < 4) return undefined
  for (const c of candidates) {
    const ck = normalizeToolKey(c)
    if (`${key}tool` === ck || key === ck.replace(/tool$/, '')) return c
  }
  let best: string | undefined, bestDist = 3, tied = false
  for (const c of candidates) {
    const ck = normalizeToolKey(c)
    if (Math.abs(ck.length - key.length) > 2) continue
    const d = boundedEditDistance(key, ck, 2)
    if (d < bestDist) { best = c; bestDist = d; tied = false } else if (d === bestDist) tied = true
  }
  return !tied && bestDist <= 2 ? best : undefined
}

function boundedEditDistance(left: string, right: string, max: number): number {
  let prev = Array.from({ length: right.length + 1 }, (_, i) => i)
  for (let i = 1; i <= left.length; i += 1) {
    const cur = [i]; let rowMin = i
    for (let j = 1; j <= right.length; j += 1) {
      const v = Math.min((prev[j] ?? max + 1) + 1, (cur[j - 1] ?? max + 1) + 1, (prev[j - 1] ?? max + 1) + (left[i - 1] === right[j - 1] ? 0 : 1))
      cur.push(v); if (v < rowMin) rowMin = v
    }
    if (rowMin > max) return max + 1
    prev = cur
  }
  return prev[right.length] ?? max + 1
}
